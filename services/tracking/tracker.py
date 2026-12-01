"""Multi-object tracker assigning persistent IDs across frames with motion prediction."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math

from services.common.contracts import BoundingBox, Detection, GeoMetadata, TrackSummary
from services.detection.backends import compute_iou


@dataclass
class _TrackState:
    track_id: int
    last_bbox: BoundingBox
    vx: float = 0.0
    vy: float = 0.0
    last_frame_index: int = 0
    first_frame_index: int = 0
    first_timestamp_sec: float = 0.0
    last_timestamp_sec: float = 0.0
    missed_frames: int = 0
    class_votes: Counter[str] = field(default_factory=Counter)
    confidences: list[float] = field(default_factory=list)
    first_geo: GeoMetadata = field(default_factory=GeoMetadata)
    last_geo: GeoMetadata = field(default_factory=GeoMetadata)

    def predict_bbox(self, steps: int = 1) -> BoundingBox:
        dx = self.vx * steps
        dy = self.vy * steps
        x1 = max(0.0, self.last_bbox.x1 + dx)
        y1 = max(0.0, self.last_bbox.y1 + dy)
        x2 = max(x1 + 1.0, self.last_bbox.x2 + dx)
        y2 = max(y1 + 1.0, self.last_bbox.y2 + dy)
        return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


class MultiObjectTracker:
    """Persistent multi-object tracker combining IoU and center-proximity affinity."""

    def __init__(
        self,
        iou_threshold: float = 0.2,
        max_center_distance_ratio: float = 1.6,
        max_age: int = 5,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_center_distance_ratio = max_center_distance_ratio
        self.max_age = max_age
        self._next_track_id = 1
        self._active: dict[int, _TrackState] = {}
        self._history: dict[int, _TrackState] = {}

    def update(self, frame_index: int, detections: list[Detection]) -> list[Detection]:
        """Assign persistent track_ids to detections in the current frame."""
        active_ids = list(self._active.keys())
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # Build candidate association pairs sorted by descending affinity score
        scored_pairs: list[tuple[float, int, int]] = []
        for tid in active_ids:
            state = self._active[tid]
            steps = max(1, frame_index - state.last_frame_index)
            predicted = state.predict_bbox(steps=steps)
            pred_cx, pred_cy = predicted.center
            pred_diag = max(12.0, math.hypot(predicted.width, predicted.height))

            for d_idx, det in enumerate(detections):
                iou = compute_iou(predicted, det.bbox)
                det_cx, det_cy = det.bbox.center
                dist = math.hypot(det_cx - pred_cx, det_cy - pred_cy)
                dist_ratio = dist / pred_diag

                if iou < self.iou_threshold and dist_ratio > self.max_center_distance_ratio:
                    continue

                class_bonus = 0.15 if state.class_votes.most_common(1)[0][0] == det.class_name else 0.0
                prox_score = max(0.0, 1.0 - dist_ratio / self.max_center_distance_ratio)
                score = 0.65 * iou + 0.35 * prox_score + class_bonus
                scored_pairs.append((score, tid, d_idx))

        scored_pairs.sort(key=lambda item: item[0], reverse=True)

        updated_detections = [det.model_copy(deep=True) for det in detections]

        for _, tid, d_idx in scored_pairs:
            if tid in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(d_idx)

            state = self._active[tid]
            det = updated_detections[d_idx]
            prev_cx, prev_cy = state.last_bbox.center
            new_cx, new_cy = det.bbox.center
            dt_frames = max(1, frame_index - state.last_frame_index)
            state.vx = 0.6 * state.vx + 0.4 * ((new_cx - prev_cx) / dt_frames)
            state.vy = 0.6 * state.vy + 0.4 * ((new_cy - prev_cy) / dt_frames)
            state.last_bbox = det.bbox
            state.last_frame_index = frame_index
            state.last_timestamp_sec = det.timestamp_sec
            state.missed_frames = 0
            state.class_votes[det.class_name] += 1
            state.confidences.append(det.confidence)
            if det.geo.latitude is not None and det.geo.longitude is not None:
                if state.first_geo.latitude is None:
                    state.first_geo = det.geo
                state.last_geo = det.geo
            det.track_id = tid

        # Age unmatched active tracks
        expired: list[int] = []
        for tid in active_ids:
            if tid not in matched_tracks:
                self._active[tid].missed_frames += 1
                if self._active[tid].missed_frames > self.max_age:
                    expired.append(tid)
        for tid in expired:
            del self._active[tid]

        # Spawn new tracks for unmatched detections
        for d_idx, det in enumerate(updated_detections):
            if d_idx in matched_dets:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            state = _TrackState(
                track_id=tid,
                last_bbox=det.bbox,
                first_frame_index=frame_index,
                last_frame_index=frame_index,
                first_timestamp_sec=det.timestamp_sec,
                last_timestamp_sec=det.timestamp_sec,
                class_votes=Counter({det.class_name: 1}),
                confidences=[det.confidence],
                first_geo=det.geo,
                last_geo=det.geo,
            )
            self._active[tid] = state
            self._history[tid] = state
            det.track_id = tid

        return updated_detections

    def summarize(self, mission_id: str) -> list[TrackSummary]:
        summaries: list[TrackSummary] = []
        for tid in sorted(self._history):
            state = self._history[tid]
            primary_class = state.class_votes.most_common(1)[0][0]
            avg_conf = sum(state.confidences) / max(1, len(state.confidences))
            summaries.append(
                TrackSummary(
                    track_uid=f"{mission_id}-trk-{tid}",
                    mission_id=mission_id,
                    track_id=tid,
                    primary_class=primary_class,
                    first_frame_index=state.first_frame_index,
                    last_frame_index=state.last_frame_index,
                    first_timestamp_sec=state.first_timestamp_sec,
                    last_timestamp_sec=state.last_timestamp_sec,
                    detection_count=len(state.confidences),
                    avg_confidence=round(avg_conf, 4),
                    max_confidence=round(max(state.confidences), 4),
                    first_geo=state.first_geo,
                    last_geo=state.last_geo,
                )
            )
        return summaries
