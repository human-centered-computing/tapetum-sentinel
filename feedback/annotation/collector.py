"""Operational feedback collector persisting user corrections and running automated validation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from pathlib import Path

from database.migrator import apply_migrations, connect_sqlite
from feedback.validation.validator import (
    AutomatedFeedbackValidator,
    FeedbackValidationError,
    row_to_feedback_record,
)
from services.common.contracts import FeedbackRecord, FeedbackSubmission, utc_now_iso
from services.common.registry import ModelRegistry, sha256_file
from services.knowledge.store import KnowledgeStore


class FeedbackCollector:
    """Collects raw operational corrections, deduplicates, and runs automated validation."""

    def __init__(
        self,
        db_path: str | Path,
        store: KnowledgeStore,
        registry: ModelRegistry,
    ) -> None:
        self.db_path = Path(db_path)
        apply_migrations(self.db_path)
        self.store = store
        self.validator = AutomatedFeedbackValidator(registry)

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def submit(self, submission: FeedbackSubmission) -> FeedbackRecord:
        mission = self.store.get_mission(submission.mission_id)
        if mission is None:
            raise FeedbackValidationError(f"Mission '{submission.mission_id}' not found.")

        frame = self.store.get_frame(submission.mission_id, submission.frame_index)
        if frame is None:
            raise FeedbackValidationError(
                f"Frame {submission.frame_index} not found for mission '{submission.mission_id}'."
            )

        original_class: str | None = None
        if submission.detection_id:
            det = self.store.get_detection(submission.detection_id)
            if det is None or det["mission_id"] != submission.mission_id:
                raise FeedbackValidationError(
                    f"Detection '{submission.detection_id}' not found in mission '{submission.mission_id}'."
                )
            if int(det["frame_index"]) != submission.frame_index:
                raise FeedbackValidationError(
                    f"Detection '{submission.detection_id}' does not belong to frame {submission.frame_index}."
                )
            original_class = str(det["class_name"])

        image_path_str = frame.get("enhanced_image_path") or frame.get("original_image_path")
        if image_path_str and Path(image_path_str).exists():
            frame_sha = sha256_file(Path(image_path_str))
        else:
            frame_sha = hashlib.sha256(
                f"{submission.mission_id}:{submission.frame_index}".encode("utf-8")
            ).hexdigest()

        dedup_sig = self._compute_dedup_signature(frame_sha, submission)

        conn = self._connect()
        try:
            existing = conn.execute(
                """
                SELECT 1 FROM feedback_items
                WHERE dedup_signature = ? AND status != 'rejected'
                LIMIT 1
                """,
                (dedup_sig,),
            ).fetchone()
            duplicate_exists = existing is not None

            errors = self.validator.validate(
                submission=submission,
                task=mission.task,
                frame_width=int(frame["width"]),
                frame_height=int(frame["height"]),
                original_class=original_class,
                duplicate_exists=duplicate_exists,
            )
            status = "validation_failed" if errors else "validated"
            now = utc_now_iso()
            feedback_id = f"fb-{uuid.uuid4().hex[:12]}"

            with conn:
                conn.execute(
                    """
                    INSERT INTO feedback_items (
                        feedback_id, mission_id, frame_index, detection_id, task,
                        feedback_type, proposed_class, original_class,
                        bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        frame_width, frame_height, frame_sha256, image_path,
                        contributor_id, license, privacy_cleared, notes,
                        status, validation_errors_json, dedup_signature,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        feedback_id,
                        submission.mission_id,
                        submission.frame_index,
                        submission.detection_id,
                        mission.task,
                        submission.feedback_type,
                        submission.proposed_class,
                        original_class,
                        submission.bbox.x1 if submission.bbox else None,
                        submission.bbox.y1 if submission.bbox else None,
                        submission.bbox.x2 if submission.bbox else None,
                        submission.bbox.y2 if submission.bbox else None,
                        int(frame["width"]),
                        int(frame["height"]),
                        frame_sha,
                        image_path_str,
                        submission.contributor_id,
                        submission.license,
                        1 if submission.privacy_cleared else 0,
                        submission.notes,
                        status,
                        json.dumps(errors),
                        dedup_sig,
                        now,
                        now,
                    ),
                )

            row = conn.execute(
                "SELECT * FROM feedback_items WHERE feedback_id = ?", (feedback_id,)
            ).fetchone()
            assert row is not None
            return row_to_feedback_record(row)
        finally:
            conn.close()

    def list_feedback(
        self,
        *,
        mission_id: str | None = None,
        task: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[FeedbackRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if mission_id:
            clauses.append("mission_id = ?")
            params.append(mission_id)
        if task:
            clauses.append("task = ?")
            params.append(task)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM feedback_items {where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        conn = self._connect()
        try:
            rows = conn.execute(sql, params).fetchall()
            return [row_to_feedback_record(r) for r in rows]
        finally:
            conn.close()

    @staticmethod
    def _compute_dedup_signature(frame_sha: str, submission: FeedbackSubmission) -> str:
        bbox_key = (
            f"{round(submission.bbox.x1 / 4) * 4}:{round(submission.bbox.y1 / 4) * 4}:"
            f"{round(submission.bbox.x2 / 4) * 4}:{round(submission.bbox.y2 / 4) * 4}"
            if submission.bbox
            else "none"
        )
        raw = (
            f"{frame_sha}|{submission.feedback_type}|{submission.detection_id or 'none'}|"
            f"{submission.proposed_class or 'none'}|{bbox_key}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
