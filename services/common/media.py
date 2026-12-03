"""Video/image ingestion, frame sampling, evidence overlay drawing, and image encoding."""

from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from services.common.contracts import Detection

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".ts"}

CLASS_PALETTE = [
    (56, 189, 248),   # sky
    (249, 115, 22),   # orange
    (34, 197, 94),    # green
    (244, 63, 94),    # rose
    (168, 85, 247),   # purple
    (250, 204, 21),   # amber
]


@dataclass
class ExtractedFrame:
    frame_index: int
    timestamp_sec: float
    image: np.ndarray  # RGB uint8 (H, W, 3)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_image_png_bytes(image: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image.astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def encode_image_base64(image: np.ndarray) -> str:
    return base64.b64encode(encode_image_png_bytes(image)).decode("ascii")


def decode_image_base64(payload: str) -> np.ndarray:
    raw = base64.b64decode(payload)
    return decode_image_bytes(raw)


def decode_image_bytes(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def save_rgb_image(image: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8), mode="RGB").save(path, format="PNG")
    return path


def extract_frames_from_media(
    source_path: Path,
    sample_fps: float = 1.0,
    max_frames: int = 120,
) -> tuple[str, float, list[ExtractedFrame]]:
    """Extract RGB frames from either a single image or a video file using Pillow / PyAV."""
    suffix = source_path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        with Image.open(source_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return ("image", 1.0, [ExtractedFrame(frame_index=0, timestamp_sec=0.0, image=rgb)])

    frames: list[ExtractedFrame] = []
    with av.open(str(source_path)) as container:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            raise ValueError(f"No video stream found in {source_path}")
        stream = video_streams[0]
        native_fps = float(stream.average_rate) if stream.average_rate else 25.0
        effective_fps = max(0.1, min(sample_fps, native_fps))
        min_interval = 1.0 / effective_fps
        next_target_ts = 0.0

        for idx, frame in enumerate(container.decode(video=0)):
            if frame.pts is not None and stream.time_base is not None:
                ts = float(frame.pts * stream.time_base)
            else:
                ts = idx / native_fps

            if ts + 1e-6 < next_target_ts and frames:
                continue

            rgb = frame.to_ndarray(format="rgb24")
            frames.append(
                ExtractedFrame(
                    frame_index=len(frames),
                    timestamp_sec=round(ts, 3),
                    image=rgb,
                )
            )
            next_target_ts = ts + min_interval
            if len(frames) >= max_frames:
                break

    if not frames:
        raise ValueError(f"Could not decode any frames from {source_path}")
    return ("video", round(effective_fps, 3), frames)


def render_annotated_evidence(
    image: np.ndarray,
    detections: list[Detection],
    header_text: str | None = None,
) -> np.ndarray:
    """Draw bounding boxes, track IDs, confidence scores, and mission HUD onto a copy of the frame."""
    pil_img = Image.fromarray(image.astype(np.uint8), mode="RGB").copy()
    draw = ImageDraw.Draw(pil_img)

    if header_text:
        draw.rectangle([(0, 0), (pil_img.width, 22)], fill=(12, 18, 28))
        draw.text((8, 5), header_text, fill=(226, 232, 240))

    for det in detections:
        color = CLASS_PALETTE[det.class_id % len(CLASS_PALETTE)]
        x1, y1, x2, y2 = det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=2)
        track_part = f"#{det.track_id} " if det.track_id is not None else ""
        label = f"{track_part}{det.class_name} {det.confidence:.2f}"
        label_y = max(24 if header_text else 2, y1 - 15)
        text_width = max(54, len(label) * 6 + 8)
        draw.rectangle([(x1, label_y), (min(pil_img.width, x1 + text_width), label_y + 14)], fill=color)
        draw.text((x1 + 4, label_y + 2), label, fill=(10, 14, 20))

    return np.asarray(pil_img, dtype=np.uint8)
