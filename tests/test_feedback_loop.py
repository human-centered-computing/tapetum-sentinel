from pathlib import Path

import numpy as np
import pytest

from feedback.annotation.collector import FeedbackCollector
from feedback.dataset_export import DatasetExporter, DatasetExportError
from feedback.validation.validator import FeedbackValidationError, HumanReviewService
from services.common.config import REPO_ROOT
from services.common.contracts import (
    BoundingBox,
    DatasetExportRequest,
    Detection,
    EnhancementMetrics,
    FeedbackReviewRequest,
    FeedbackSubmission,
    FrameMetadata,
)
from services.common.media import save_rgb_image
from services.common.registry import ModelRegistry
from services.knowledge.store import KnowledgeStore
from training.datasets.validator import validate_dataset_version


def _create_mission_in_store(
    store: KnowledgeStore,
    img_dir: Path,
    mission_id: str,
    seed: int,
) -> str:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    img_path = save_rgb_image(img, img_dir / f"{mission_id}_f0.png")
    det_id = f"det-{mission_id}-0"
    det = Detection(
        detection_id=det_id,
        frame_index=0,
        timestamp_sec=0.0,
        class_id=1,
        class_name="vehicle",
        confidence=0.77,
        bbox=BoundingBox(x1=20, y1=20, x2=70, y2=60),
        track_id=1,
        model_id="general-drone-v1",
        evidence_path=str(img_path),
    )
    store.save_mission_analysis(
        mission_id=mission_id,
        name=f"Flight {mission_id}",
        task="general_drone",
        model_id="general-drone-v1",
        model_revision="main",
        source_path=str(img_path),
        source_type="image",
        source_sha256=f"sha-{mission_id}",
        camera_id="cam-a",
        fps=1.0,
        enhanced_enabled=True,
        frames=[FrameMetadata(frame_index=0, timestamp_sec=0.0, width=160, height=120)],
        enhancement_metrics=[
            EnhancementMetrics(
                applied=True,
                mean_luminance_before=0.2,
                mean_luminance_after=0.5,
                contrast_before=0.1,
                contrast_after=0.2,
                processing_ms=5.0,
            )
        ],
        frame_image_paths=[{"original": str(img_path), "enhanced": str(img_path), "annotated": str(img_path)}],
        detections_per_frame=[[det]],
        tracks=[],
    )
    return det_id


def test_validated_feedback_loop_and_leakage_free_export(tmp_path: Path) -> None:
    db_path = tmp_path / "tapetum.db"
    registry = ModelRegistry(REPO_ROOT / "model-registry", tmp_path / "models")
    store = KnowledgeStore(db_path)
    collector = FeedbackCollector(db_path, store=store, registry=registry)
    reviewer = HumanReviewService(db_path)
    exporter = DatasetExporter(db_path, export_root=tmp_path / "exports", registry=registry)

    det_m1 = _create_mission_in_store(store, tmp_path / "imgs", "msn-1", seed=1)
    det_m2 = _create_mission_in_store(store, tmp_path / "imgs", "msn-2", seed=2)
    det_m3 = _create_mission_in_store(store, tmp_path / "imgs", "msn-3", seed=3)

    # 1. Invalid feedback (unknown class + out of bounds bbox) fails automated validation
    bad = collector.submit(
        FeedbackSubmission(
            mission_id="msn-1",
            frame_index=0,
            feedback_type="missed_detection",
            proposed_class="nonexistent_label",
            bbox=BoundingBox(x1=10, y1=10, x2=999, y2=80),
        )
    )
    assert bad.status == "validation_failed"
    assert len(bad.validation_errors) >= 2

    # Validation-failed items cannot be approved
    with pytest.raises(FeedbackValidationError):
        reviewer.review(bad.feedback_id, FeedbackReviewRequest(reviewer_id="rev-1", decision="approved"))

    # 2. Valid feedback across 3 missions
    fb1 = collector.submit(
        FeedbackSubmission(
            mission_id="msn-1",
            frame_index=0,
            feedback_type="missed_detection",
            proposed_class="person",
            bbox=BoundingBox(x1=90, y1=40, x2=120, y2=95),
        )
    )
    assert fb1.status == "validated"

    # Duplicate submission must be flagged by automated validation
    dup = collector.submit(
        FeedbackSubmission(
            mission_id="msn-1",
            frame_index=0,
            feedback_type="missed_detection",
            proposed_class="person",
            bbox=BoundingBox(x1=90, y1=40, x2=120, y2=95),
        )
    )
    assert dup.status == "validation_failed"

    # Raw/unreviewed feedback NEVER enters export
    with pytest.raises(DatasetExportError, match="No human-approved"):
        exporter.export(DatasetExportRequest(task="general_drone"))

    # Privacy/license verification required for approval
    with pytest.raises(FeedbackValidationError, match="privacy_verified"):
        reviewer.review(
            fb1.feedback_id,
            FeedbackReviewRequest(reviewer_id="rev-1", decision="approved", privacy_verified=False),
        )

    fb2 = collector.submit(
        FeedbackSubmission(
            mission_id="msn-2",
            frame_index=0,
            detection_id=det_m2,
            feedback_type="wrong_class",
            proposed_class="building",
        )
    )
    fb3 = collector.submit(
        FeedbackSubmission(
            mission_id="msn-3",
            frame_index=0,
            detection_id=det_m3,
            feedback_type="false_positive",
        )
    )
    fb4 = collector.submit(
        FeedbackSubmission(
            mission_id="msn-1",
            frame_index=0,
            detection_id=det_m1,
            feedback_type="poor_bbox",
            bbox=BoundingBox(x1=22, y1=22, x2=68, y2=58),
        )
    )

    for fb in (fb1, fb2, fb3, fb4):
        approved = reviewer.review(
            fb.feedback_id,
            FeedbackReviewRequest(
                reviewer_id="human-qa",
                decision="approved",
                privacy_verified=True,
                license_verified=True,
            ),
        )
        assert approved.status == "approved"

    summary = exporter.export(
        DatasetExportRequest(task="general_drone", dataset_version="general-v1-test")
    )
    assert summary.total_samples == 3
    assert summary.train_count + summary.val_count + summary.test_count == 3
    assert summary.train_count == 1
    assert summary.val_count == 1
    assert summary.test_count == 1

    # Validate immutable dataset version (checksums, YOLO format, zero mission leakage)
    report = validate_dataset_version(summary.output_dir)
    assert report.valid is True, report.errors
    assert report.dataset_version == "general-v1-test"


def test_feedback_rejects_detection_from_another_frame(tmp_path: Path) -> None:
    db = tmp_path / "tapetum.db"
    store = KnowledgeStore(db)
    registry = ModelRegistry(REPO_ROOT / "model-registry", tmp_path / "models")
    collector = FeedbackCollector(db, store=store, registry=registry)
    det_id = _create_mission_in_store(store, tmp_path / "imgs", "msn-frame", seed=7)
    import sqlite3
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO frames (mission_id, frame_index, timestamp_sec, width, height) VALUES (?, 1, 1.0, 160, 120)",
            ("msn-frame",),
        )
    with pytest.raises(FeedbackValidationError, match="does not belong to frame"):
        collector.submit(FeedbackSubmission(
            mission_id="msn-frame", frame_index=1, detection_id=det_id,
            feedback_type="false_positive",
        ))
