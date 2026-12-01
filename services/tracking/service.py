"""TrackingService orchestrating multi-object tracking and metadata fusion across a mission."""

from __future__ import annotations

from services.common.contracts import Detection, FrameMetadata, TrackSummary
from services.tracking.metadata_fusion import TelemetrySample, fuse_frame_metadata
from services.tracking.tracker import MultiObjectTracker


class TrackingService:
    """Runs frame-by-frame tracking and fuses mission telemetry metadata."""

    def track_sequence(
        self,
        mission_id: str,
        frames_meta: list[FrameMetadata],
        frame_detections: list[list[Detection]],
        telemetry: list[TelemetrySample] | None = None,
    ) -> tuple[list[FrameMetadata], list[list[Detection]], list[TrackSummary]]:
        tracker = MultiObjectTracker()
        fused_frames: list[FrameMetadata] = []
        tracked_detections: list[list[Detection]] = []
        samples = telemetry or []

        for meta, dets in zip(frames_meta, frame_detections):
            fused_meta, fused_dets = fuse_frame_metadata(meta, samples, dets)
            assigned = tracker.update(fused_meta.frame_index, fused_dets)
            fused_frames.append(fused_meta)
            tracked_detections.append(assigned)

        return (fused_frames, tracked_detections, tracker.summarize(mission_id))
