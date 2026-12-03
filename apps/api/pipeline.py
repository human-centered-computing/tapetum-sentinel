"""End-to-end Tapetum Sentinel video/image intelligence pipeline orchestrator."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from services.common.config import Settings
from services.common.contracts import (
    Detection,
    EnhancementConfig,
    EnhancementMetrics,
    FrameMetadata,
    MissionSummary,
)
from services.common.media import (
    extract_frames_from_media,
    render_annotated_evidence,
    save_rgb_image,
)
from services.common.registry import ModelRegistry, sha256_file
from services.detection.service import DetectionService
from services.enhancement.service import EnhancementService
from services.knowledge.store import KnowledgeStore
from services.tracking.metadata_fusion import TelemetrySample, parse_telemetry_sidecar
from services.tracking.service import TrackingService


class MissionPipeline:
    """Runs Enhancement -> Detection -> Tracking + Metadata Fusion -> Evidence Storage -> Knowledge Indexing."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: ModelRegistry,
        enhancement_service: EnhancementService,
        detection_service: DetectionService,
        tracking_service: TrackingService,
        knowledge_store: KnowledgeStore,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.enhancement_service = enhancement_service
        self.detection_service = detection_service
        self.tracking_service = tracking_service
        self.knowledge_store = knowledge_store

    def analyze_media(
        self,
        *,
        source_path: Path,
        name: str,
        task_id: str,
        sample_fps: float | None = None,
        max_frames: int = 60,
        confidence_threshold: float | None = None,
        enhancement_config: EnhancementConfig | None = None,
        telemetry_text: str | None = None,
        telemetry_filename: str = "telemetry.json",
        camera_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MissionSummary:
        # Resolve task -> model early to fail fast on invalid tasks
        resolved_model = self.registry.resolve_task(task_id)

        fps = sample_fps if sample_fps is not None else self.settings.default_sample_fps
        conf_thresh = (
            confidence_threshold
            if confidence_threshold is not None
            else self.settings.default_confidence_threshold
        )
        enh_cfg = enhancement_config or EnhancementConfig(enabled=True)

        source_type, effective_fps, extracted_frames = extract_frames_from_media(
            source_path, sample_fps=fps, max_frames=max_frames
        )
        source_sha = sha256_file(source_path)
        mission_id = f"msn-{uuid.uuid4().hex[:10]}"
        evidence_dir = self.settings.data_dir / "evidence" / mission_id
        evidence_dir.mkdir(parents=True, exist_ok=True)

        telemetry: list[TelemetrySample] = (
            parse_telemetry_sidecar(telemetry_text, telemetry_filename)
            if telemetry_text
            else []
        )

        frames_meta: list[FrameMetadata] = []
        enhancement_metrics: list[EnhancementMetrics] = []
        enhanced_images = []
        frame_paths: list[dict[str, str | None]] = []
        raw_detections_per_frame: list[list[Detection]] = []

        for ef in extracted_frames:
            h, w, _ = ef.image.shape
            orig_path = save_rgb_image(ef.image, evidence_dir / f"frame_{ef.frame_index:05d}_orig.png")

            enhanced_img, enh_m = self.enhancement_service.enhance(ef.image, enh_cfg)
            enh_path = save_rgb_image(enhanced_img, evidence_dir / f"frame_{ef.frame_index:05d}_enh.png")

            resolved_model, dets = self.detection_service.detect_frame(
                image=enhanced_img,
                task_id=task_id,
                frame_index=ef.frame_index,
                timestamp_sec=ef.timestamp_sec,
                confidence_threshold=conf_thresh,
            )

            frames_meta.append(
                FrameMetadata(
                    frame_index=ef.frame_index,
                    timestamp_sec=ef.timestamp_sec,
                    width=w,
                    height=h,
                    camera_id=camera_id,
                )
            )
            enhancement_metrics.append(enh_m)
            enhanced_images.append(enhanced_img)
            frame_paths.append(
                {
                    "original": str(orig_path),
                    "enhanced": str(enh_path),
                    "annotated": None,
                }
            )
            raw_detections_per_frame.append(dets)

        fused_frames, tracked_dets_per_frame, tracks = self.tracking_service.track_sequence(
            mission_id=mission_id,
            frames_meta=frames_meta,
            frame_detections=raw_detections_per_frame,
            telemetry=telemetry,
        )

        # Render annotated evidence frames with track IDs and telemetry HUD
        final_dets_per_frame: list[list[Detection]] = []
        for idx, (frame_meta, enh_img, dets) in enumerate(
            zip(fused_frames, enhanced_images, tracked_dets_per_frame)
        ):
            gps_label = (
                f"GPS {frame_meta.geo.latitude:.5f},{frame_meta.geo.longitude:.5f}"
                if frame_meta.geo.latitude is not None and frame_meta.geo.longitude is not None
                else "GPS N/A"
            )
            alt_label = f"ALT {frame_meta.geo.altitude_m:.1f}m" if frame_meta.geo.altitude_m is not None else ""
            hud = (
                f"TAPETUM | {task_id} ({resolved_model.model_id}) | "
                f"F#{frame_meta.frame_index} t={frame_meta.timestamp_sec:.2f}s | {gps_label} {alt_label}"
            ).strip()
            annotated_img = render_annotated_evidence(enh_img, dets, header_text=hud)
            ann_path = save_rgb_image(
                annotated_img,
                evidence_dir / f"frame_{frame_meta.frame_index:05d}_annotated.png",
            )
            frame_paths[idx]["annotated"] = str(ann_path)
            final_dets_per_frame.append(
                [det.model_copy(update={"evidence_path": str(ann_path)}) for det in dets]
            )

        return self.knowledge_store.save_mission_analysis(
            mission_id=mission_id,
            name=name,
            task=task_id,
            model_id=resolved_model.model_id,
            model_revision=resolved_model.revision,
            source_path=str(source_path),
            source_type=source_type,
            source_sha256=source_sha,
            camera_id=camera_id,
            fps=effective_fps,
            enhanced_enabled=enh_cfg.enabled,
            frames=fused_frames,
            enhancement_metrics=enhancement_metrics,
            frame_image_paths=frame_paths,
            detections_per_frame=final_dets_per_frame,
            tracks=tracks,
            metadata=metadata,
        )
