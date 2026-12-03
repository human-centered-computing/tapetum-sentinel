"""Pluggable detection backends (Ultralytics YOLO + offline computer-vision fallback)."""

from __future__ import annotations

import uuid
from collections import deque
from pathlib import Path
from typing import Callable, Protocol

import httpx
import numpy as np
from PIL import Image

from services.common.contracts import BoundingBox, Detection, ModelEntry
from services.common.media import encode_image_base64


class DetectorBackend(Protocol):
    """Model-independent detector interface."""

    backend_name: str

    def predict(
        self,
        image: np.ndarray,
        model: ModelEntry,
        frame_index: int,
        timestamp_sec: float,
        confidence_threshold: float = 0.25,
    ) -> list[Detection]:
        ...


def compute_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 1e-6 else 0.0


def apply_nms(detections: list[Detection], iou_threshold: float = 0.45) -> list[Detection]:
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for candidate in ordered:
        if all(compute_iou(candidate.bbox, existing.bbox) < iou_threshold for existing in kept):
            kept.append(candidate)
    return kept


class UltralyticsYOLOBackend:
    """Loads and executes a verified Ultralytics YOLO checkpoint resolved by the registry."""

    backend_name = "ultralytics_yolo"

    def __init__(self, checkpoint_path: Path) -> None:
        from ultralytics import YOLO  # type: ignore[import-not-found]

        self.checkpoint_path = checkpoint_path
        self._model = YOLO(str(checkpoint_path))

    def predict(
        self,
        image: np.ndarray,
        model: ModelEntry,
        frame_index: int,
        timestamp_sec: float,
        confidence_threshold: float = 0.25,
    ) -> list[Detection]:
        results = self._model.predict(image, conf=confidence_threshold, verbose=False)
        detections: list[Detection] = []
        for res in results:
            names = getattr(res, "names", {}) or {}
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for idx in range(len(boxes)):
                xyxy = boxes.xyxy[idx].tolist()
                conf = float(boxes.conf[idx].item())
                cls_id = int(boxes.cls[idx].item())
                if cls_id in names:
                    cls_name = str(names[cls_id])
                elif 0 <= cls_id < len(model.classes):
                    cls_name = model.classes[cls_id]
                else:
                    cls_name = f"class_{cls_id}"
                detections.append(
                    Detection(
                        detection_id=f"det-{uuid.uuid4().hex[:12]}",
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=round(conf, 4),
                        bbox=BoundingBox(
                            x1=float(xyxy[0]),
                            y1=float(xyxy[1]),
                            x2=float(xyxy[2]),
                            y2=float(xyxy[3]),
                        ),
                        model_id=model.model_id,
                        attributes={"backend": self.backend_name},
                    )
                )
        return detections


class OfflineSaliencyDetectorBackend:
    """Deterministic offline CV detector using chromatic/luminance saliency & connected components.

    Enables full offline operation, testing, and field triage even before a task-specific
    YOLO checkpoint has been downloaded or trained.
    """

    backend_name = "offline_saliency_cv"

    def __init__(self, max_grid: int = 128, max_detections: int = 20) -> None:
        self.max_grid = max_grid
        self.max_detections = max_detections

    def predict(
        self,
        image: np.ndarray,
        model: ModelEntry,
        frame_index: int,
        timestamp_sec: float,
        confidence_threshold: float = 0.25,
    ) -> list[Detection]:
        h, w, _ = image.shape
        scale = min(1.0, self.max_grid / max(h, w))
        gw = max(16, int(round(w * scale)))
        gh = max(16, int(round(h * scale)))

        small = np.asarray(
            Image.fromarray(image.astype(np.uint8), mode="RGB").resize(
                (gw, gh), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )

        # Compute saliency against median background color to locate distinct aerial targets
        bg_color = np.median(small.reshape(-1, 3), axis=0)
        color_diff = np.linalg.norm(small - bg_color[None, None, :], axis=2)

        luma = 0.2126 * small[:, :, 0] + 0.7152 * small[:, :, 1] + 0.0722 * small[:, :, 2]
        bg_luma = float(np.median(luma))
        luma_diff = np.abs(luma - bg_luma)

        saliency = 0.65 * color_diff + 0.35 * luma_diff
        sal_std = float(np.std(saliency))
        sal_mean = float(np.mean(saliency))
        if sal_std < 4.5:
            return []

        threshold = max(24.0, sal_mean + 1.85 * sal_std)
        mask = saliency >= threshold

        visited = np.zeros((gh, gw), dtype=np.bool_)
        raw_detections: list[Detection] = []
        classes = model.classes or ["object"]

        for y in range(gh):
            for x in range(gw):
                if not mask[y, x] or visited[y, x]:
                    continue
                # BFS connected component
                queue: deque[tuple[int, int]] = deque([(y, x)])
                visited[y, x] = True
                min_x = max_x = x
                min_y = max_y = y
                pixel_count = 0
                sal_sum = 0.0
                rgb_sum = np.zeros(3, dtype=np.float64)

                while queue:
                    cy, cx = queue.popleft()
                    pixel_count += 1
                    sal_sum += float(saliency[cy, cx])
                    rgb_sum += small[cy, cx]
                    if cx < min_x:
                        min_x = cx
                    if cx > max_x:
                        max_x = cx
                    if cy < min_y:
                        min_y = cy
                    if cy > max_y:
                        max_y = cy

                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < gh and 0 <= nx < gw and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            queue.append((ny, nx))

                area_frac = pixel_count / float(gw * gh)
                if pixel_count < 4 or area_frac > 0.65:
                    continue

                mean_rgb = rgb_sum / float(pixel_count)
                mean_sal = sal_sum / float(pixel_count)
                conf = float(np.clip(0.32 + (mean_sal - threshold) / 140.0 + min(0.2, area_frac * 2.5), 0.25, 0.96))
                if conf < confidence_threshold:
                    continue

                # Map grid coords back to original frame pixel coordinates
                x1 = max(0.0, (min_x / gw) * w)
                y1 = max(0.0, (min_y / gh) * h)
                x2 = min(float(w), ((max_x + 1) / gw) * w)
                y2 = min(float(h), ((max_y + 1) / gh) * h)
                if x2 - x1 < 4.0 or y2 - y1 < 4.0:
                    continue

                cls_id, cls_name = self._classify_region(
                    mean_rgb=mean_rgb,
                    aspect_ratio=(x2 - x1) / max(1.0, y2 - y1),
                    area_frac=area_frac,
                    classes=classes,
                )

                raw_detections.append(
                    Detection(
                        detection_id=f"det-{uuid.uuid4().hex[:12]}",
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=round(conf, 4),
                        bbox=BoundingBox(
                            x1=round(x1, 2),
                            y1=round(y1, 2),
                            x2=round(x2, 2),
                            y2=round(y2, 2),
                        ),
                        model_id=model.model_id,
                        attributes={
                            "backend": self.backend_name,
                            "mean_rgb": [round(float(v), 1) for v in mean_rgb],
                            "area_fraction": round(area_frac, 4),
                        },
                    )
                )

        filtered = apply_nms(raw_detections, iou_threshold=0.45)
        return filtered[: self.max_detections]

    @staticmethod
    def _classify_region(
        mean_rgb: np.ndarray,
        aspect_ratio: float,
        area_frac: float,
        classes: list[str],
    ) -> tuple[int, str]:
        """Deterministic chromatic/geometric heuristic mapped onto the active task's class list."""
        r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
        if len(classes) == 1:
            return (0, classes[0])

        # Warm/high-red signal (e.g., fire_hotspot, stressed_crop, rescue_vehicle, anomaly)
        if r > g + 35 and r > b + 35:
            for preferred in ("fire_hotspot", "stressed_crop", "vehicle", "rescue_vehicle", "perimeter_breach"):
                if preferred in classes:
                    return (classes.index(preferred), preferred)
            return (min(3, len(classes) - 1), classes[min(3, len(classes) - 1)])

        # Strong blue/cyan signal (e.g., flooded_zone, water_craft, irrigation_leak)
        if b > r + 25 and b > g + 15:
            for preferred in ("flooded_zone", "irrigation_leak", "water_craft", "vehicle"):
                if preferred in classes:
                    return (classes.index(preferred), preferred)
            return (min(2, len(classes) - 1), classes[min(2, len(classes) - 1)])

        # Compact upright or small high-contrast signature (person / survivor / livestock)
        if area_frac < 0.03 and 0.4 <= aspect_ratio <= 1.4:
            for preferred in ("survivor", "person", "livestock"):
                if preferred in classes:
                    return (classes.index(preferred), preferred)
            return (0, classes[0])

        # Wide rectangular signature (vehicle / tractor / damaged_structure / building)
        if aspect_ratio > 1.35 or area_frac >= 0.04:
            for preferred in ("vehicle", "tractor", "damaged_structure", "building", "rescue_vehicle"):
                if preferred in classes:
                    return (classes.index(preferred), preferred)
            return (min(1, len(classes) - 1), classes[min(1, len(classes) - 1)])

        return (0, classes[0])


class HTTPDetectorBackend:
    """Universal HTTP adapter delegating detection to any external model server."""

    backend_name = "http_detector"

    def __init__(self, endpoint_url: str, timeout_seconds: float = 20.0) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def predict(
        self,
        image: np.ndarray,
        model: ModelEntry,
        frame_index: int,
        timestamp_sec: float,
        confidence_threshold: float = 0.25,
    ) -> list[Detection]:
        response = httpx.post(
            self.endpoint_url,
            json={
                "model_id": model.model_id,
                "task": model.task,
                "image_base64": encode_image_base64(image),
                "frame_index": frame_index,
                "timestamp_sec": timestamp_sec,
                "confidence_threshold": confidence_threshold,
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        raw_items = payload if isinstance(payload, list) else payload.get("detections", []) if isinstance(payload, dict) else []
        results: list[Detection] = []
        for item in raw_items:
            if isinstance(item, dict) and "bbox" in item and "detection_id" in item:
                results.append(Detection.model_validate(item))
            elif isinstance(item, dict):
                bbox_raw = item.get("bbox") or [
                    item["x1"],
                    item["y1"],
                    item["x2"],
                    item["y2"],
                ]
                if isinstance(bbox_raw, dict):
                    bbox = BoundingBox.model_validate(bbox_raw)
                else:
                    bbox = BoundingBox(
                        x1=float(bbox_raw[0]),
                        y1=float(bbox_raw[1]),
                        x2=float(bbox_raw[2]),
                        y2=float(bbox_raw[3]),
                    )
                cls_name = str(item.get("class_name", item.get("label", "object")))
                cls_id = int(
                    item.get(
                        "class_id",
                        model.classes.index(cls_name) if cls_name in model.classes else 0,
                    )
                )
                conf = float(item.get("confidence", item.get("score", 0.5)))
                if conf < confidence_threshold:
                    continue
                results.append(
                    Detection(
                        detection_id=f"det-{uuid.uuid4().hex[:12]}",
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=round(conf, 4),
                        bbox=bbox,
                        model_id=model.model_id,
                        attributes={"backend": self.backend_name},
                    )
                )
        return results


class CallableDetectorBackend:
    """Adapter wrapping any custom Python detection function for seamless plugin integration."""

    backend_name = "custom_callable"

    def __init__(
        self,
        fn: Callable[[np.ndarray, ModelEntry, int, float, float], list[Detection]],
    ) -> None:
        self._fn = fn

    def predict(
        self,
        image: np.ndarray,
        model: ModelEntry,
        frame_index: int,
        timestamp_sec: float,
        confidence_threshold: float = 0.25,
    ) -> list[Detection]:
        return self._fn(image, model, frame_index, timestamp_sec, confidence_threshold)

