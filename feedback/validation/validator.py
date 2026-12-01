"""Automated validation rules and human review state machine for operational feedback."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path

from database.migrator import apply_migrations, connect_sqlite
from services.common.contracts import (
    BoundingBox,
    FeedbackRecord,
    FeedbackReviewRequest,
    FeedbackSubmission,
    utc_now_iso,
)
from services.common.registry import ModelRegistry

APPROVED_LICENSES = {
    "AGPL-3.0",
    "CC-BY-4.0",
    "CC0-1.0",
    "MIT",
    "Apache-2.0",
    "INTERNAL-APPROVED",
}


class FeedbackValidationError(ValueError):
    """Raised when feedback review or workflow invariants are violated."""


class AutomatedFeedbackValidator:
    """Validates raw user corrections before they can enter human review."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def validate(
        self,
        *,
        submission: FeedbackSubmission,
        task: str,
        frame_width: int,
        frame_height: int,
        original_class: str | None,
        duplicate_exists: bool,
    ) -> list[str]:
        errors: list[str] = []

        if duplicate_exists:
            errors.append("Duplicate feedback entry already exists for this frame and correction.")

        if submission.license not in APPROVED_LICENSES:
            errors.append(
                f"Unsupported license '{submission.license}'. Allowed: {sorted(APPROVED_LICENSES)}"
            )

        model = self.registry.resolve_task(task)
        allowed_classes = set(model.classes)

        ftype = submission.feedback_type
        if ftype == "missed_detection":
            if not submission.proposed_class:
                errors.append("missed_detection requires proposed_class.")
            if submission.bbox is None:
                errors.append("missed_detection requires a bounding box.")
        elif ftype == "false_positive":
            if not submission.detection_id:
                errors.append("false_positive requires detection_id.")
        elif ftype == "wrong_class":
            if not submission.detection_id:
                errors.append("wrong_class requires detection_id.")
            if not submission.proposed_class:
                errors.append("wrong_class requires proposed_class.")
            elif original_class and submission.proposed_class == original_class:
                errors.append("wrong_class proposed_class must differ from original_class.")
        elif ftype == "poor_bbox":
            if not submission.detection_id:
                errors.append("poor_bbox requires detection_id.")
            if submission.bbox is None:
                errors.append("poor_bbox requires a corrected bounding box.")

        if submission.proposed_class and allowed_classes and submission.proposed_class not in allowed_classes:
            errors.append(
                f"Class '{submission.proposed_class}' is not valid for task '{task}'. "
                f"Valid classes: {sorted(allowed_classes)}"
            )

        if submission.bbox is not None:
            b = submission.bbox
            if b.x1 < 0 or b.y1 < 0 or b.x2 > frame_width or b.y2 > frame_height:
                errors.append(
                    f"Bounding box ({b.x1}, {b.y1}, {b.x2}, {b.y2}) exceeds frame bounds "
                    f"({frame_width}x{frame_height})."
                )
            if b.width < 4.0 or b.height < 4.0:
                errors.append("Bounding box must be at least 4x4 pixels.")

        return errors


class HumanReviewService:
    """Enforces human review before feedback enters the approved annotation pool."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        apply_migrations(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def review(self, feedback_id: str, request: FeedbackReviewRequest) -> FeedbackRecord:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM feedback_items WHERE feedback_id = ?", (feedback_id,)
            ).fetchone()
            if row is None:
                raise FeedbackValidationError(f"Feedback '{feedback_id}' not found.")

            current_status = row["status"]
            if current_status != "validated":
                raise FeedbackValidationError(
                    f"Only 'validated' feedback can be reviewed (current status: '{current_status}')."
                )

            if request.decision == "approved":
                if not request.privacy_verified:
                    raise FeedbackValidationError(
                        "Cannot approve feedback without privacy_verified=True."
                    )
                if not request.license_verified:
                    raise FeedbackValidationError(
                        "Cannot approve feedback without license_verified=True."
                    )

            now = utc_now_iso()
            review_id = f"rev-{uuid.uuid4().hex[:10]}"
            with conn:
                conn.execute(
                    """
                    INSERT INTO feedback_reviews (
                        review_id, feedback_id, reviewer_id, decision,
                        privacy_verified, license_verified, notes, reviewed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        review_id,
                        feedback_id,
                        request.reviewer_id,
                        request.decision,
                        1 if request.privacy_verified else 0,
                        1 if request.license_verified else 0,
                        request.notes,
                        now,
                    ),
                )
                conn.execute(
                    """
                    UPDATE feedback_items
                    SET status = ?, privacy_cleared = ?, updated_at = ?
                    WHERE feedback_id = ?
                    """,
                    (
                        request.decision,
                        1 if (request.decision == "approved" and request.privacy_verified) else row["privacy_cleared"],
                        now,
                        feedback_id,
                    ),
                )
            updated = conn.execute(
                "SELECT * FROM feedback_items WHERE feedback_id = ?", (feedback_id,)
            ).fetchone()
            assert updated is not None
            return row_to_feedback_record(updated)
        finally:
            conn.close()


def row_to_feedback_record(row: sqlite3.Row) -> FeedbackRecord:
    bbox = None
    if row["bbox_x1"] is not None and row["bbox_x2"] is not None:
        bbox = BoundingBox(
            x1=float(row["bbox_x1"]),
            y1=float(row["bbox_y1"]),
            x2=float(row["bbox_x2"]),
            y2=float(row["bbox_y2"]),
        )
    return FeedbackRecord(
        feedback_id=row["feedback_id"],
        mission_id=row["mission_id"],
        frame_index=int(row["frame_index"]),
        detection_id=row["detection_id"],
        task=row["task"],
        feedback_type=row["feedback_type"],
        proposed_class=row["proposed_class"],
        original_class=row["original_class"],
        bbox=bbox,
        frame_width=int(row["frame_width"]),
        frame_height=int(row["frame_height"]),
        frame_sha256=row["frame_sha256"],
        image_path=row["image_path"],
        contributor_id=row["contributor_id"],
        license=row["license"],
        privacy_cleared=bool(row["privacy_cleared"]),
        notes=row["notes"],
        status=row["status"],
        validation_errors=json.loads(row["validation_errors_json"] or "[]"),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )
