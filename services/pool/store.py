"""Thread-safe SQLite Result Pool store decoupling Enhancement producers and Detection consumers."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from database.migrator import apply_migrations, connect_sqlite
from services.common.contracts import Detection, FrameMetadata, utc_now_iso


class ResultPoolStore:
    """Shared persistent artifact & result pool backed by SQLite WAL."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        apply_migrations(self.db_path)
        self._write_lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    # --- Stage 1: Raw Mission Frame Pool ---

    def register_mission_shell(
        self,
        *,
        mission_id: str,
        name: str,
        task: str,
        model_id: str,
        model_revision: str,
        source_path: str,
        source_type: str,
        source_sha256: str,
        camera_id: str | None,
        fps: float,
        total_frames: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._write_lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO missions (
                            mission_id, name, task, model_id, model_revision,
                            source_path, source_type, source_sha256, camera_id,
                            fps, total_frames, enhanced_enabled, status, metadata_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'processing', ?, ?)
                        """,
                        (
                            mission_id,
                            name,
                            task,
                            model_id,
                            model_revision,
                            source_path,
                            source_type,
                            source_sha256,
                            camera_id,
                            fps,
                            total_frames,
                            json.dumps(metadata or {}),
                            utc_now_iso(),
                        ),
                    )
            finally:
                conn.close()

    def update_mission_status(self, mission_id: str, status: str) -> None:
        with self._write_lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        "UPDATE missions SET status = ? WHERE mission_id = ?",
                        (status, mission_id),
                    )
            finally:
                conn.close()

    def add_pool_frame(
        self,
        *,
        mission_id: str,
        meta: FrameMetadata,
        raw_image_path: str,
        frame_sha256: str,
    ) -> str:
        pool_frame_id = f"pf-{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self._write_lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO pool_frames (
                            pool_frame_id, mission_id, frame_index, timestamp_sec,
                            width, height, latitude, longitude, altitude_m,
                            heading_deg, gimbal_pitch_deg, camera_id,
                            raw_image_path, frame_sha256, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pool_frame_id,
                            mission_id,
                            meta.frame_index,
                            meta.timestamp_sec,
                            meta.width,
                            meta.height,
                            meta.geo.latitude,
                            meta.geo.longitude,
                            meta.geo.altitude_m,
                            meta.geo.heading_deg,
                            meta.geo.gimbal_pitch_deg,
                            meta.camera_id,
                            raw_image_path,
                            frame_sha256,
                            now,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO pool_events (mission_id, stage, run_id, event_type, payload_json, created_at)
                        VALUES (?, 'ingest', NULL, 'frame_ingested', ?, ?)
                        """,
                        (
                            mission_id,
                            json.dumps({"frame_index": meta.frame_index, "timestamp_sec": meta.timestamp_sec}),
                            now,
                        ),
                    )
            finally:
                conn.close()
        return pool_frame_id

    def get_pool_frames(self, mission_id: str) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM pool_frames WHERE mission_id = ? ORDER BY frame_index ASC",
                (mission_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # --- Stage 2: Enhancement Producer Runs & Result Pool ---

    def create_enhancement_run(
        self,
        *,
        mission_id: str,
        enhancer_id: str,
        enhancer_name: str,
        enhancer_provider: str,
        params: dict[str, Any],
        total_frames: int,
    ) -> dict[str, Any]:
        run_id = f"er-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._write_lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO enhancement_runs (
                            enhancement_run_id, mission_id, enhancer_id, enhancer_name,
                            enhancer_provider, params_json, status, total_frames,
                            processed_frames, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, 0, ?)
                        """,
                        (
                            run_id,
                            mission_id,
                            enhancer_id,
                            enhancer_name,
                            enhancer_provider,
                            json.dumps(params),
                            total_frames,
                            now,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO pool_events (mission_id, stage, run_id, event_type, payload_json, created_at)
                        VALUES (?, 'enhancement', ?, 'run_queued', ?, ?)
                        """,
                        (mission_id, run_id, json.dumps({"enhancer_id": enhancer_id}), now),
                    )
                row = conn.execute(
                    "SELECT * FROM enhancement_runs WHERE enhancement_run_id = ?", (run_id,)
                ).fetchone()
                assert row is not None
                return dict(row)
            finally:
                conn.close()

    def set_enhancement_run_status(
        self,
        run_id: str,
        status: str,
        *,
        error_message: str | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._write_lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT mission_id, enhancer_id FROM enhancement_runs WHERE enhancement_run_id = ?",
                    (run_id,),
                ).fetchone()
                if row is None:
                    return
                with conn:
                    if status == "running":
                        conn.execute(
                            "UPDATE enhancement_runs SET status = ?, started_at = ? WHERE enhancement_run_id = ?",
                            (status, now, run_id),
                        )
                    elif status in {"completed", "failed"}:
                        conn.execute(
                            """
                            UPDATE enhancement_runs
                            SET status = ?, error_message = ?, completed_at = ?
                            WHERE enhancement_run_id = ?
                            """,
                            (status, error_message, now, run_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE enhancement_runs SET status = ? WHERE enhancement_run_id = ?",
                            (status, run_id),
                        )
                    conn.execute(
                        """
                        INSERT INTO pool_events (mission_id, stage, run_id, event_type, payload_json, created_at)
                        VALUES (?, 'enhancement', ?, ?, ?, ?)
                        """,
                        (
                            row["mission_id"],
                            run_id,
                            f"run_{status}",
                            json.dumps({"enhancer_id": row["enhancer_id"], "error": error_message}),
                            now,
                        ),
                    )
            finally:
                conn.close()

    def publish_enhanced_item(
        self,
        *,
        enhancement_run_id: str,
        mission_id: str,
        frame_index: int,
        timestamp_sec: float,
        enhancer_id: str,
        image_path: str,
        applied: bool,
        mean_luminance_before: float,
        mean_luminance_after: float,
        contrast_before: float,
        contrast_after: float,
        sharpness_before: float,
        sharpness_after: float,
        processing_ms: float,
    ) -> str:
        item_id = f"ei-{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self._write_lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO enhanced_pool_items (
                            item_id, enhancement_run_id, mission_id, frame_index, timestamp_sec,
                            enhancer_id, image_path, applied,
                            mean_luminance_before, mean_luminance_after,
                            contrast_before, contrast_after,
                            sharpness_before, sharpness_after,
                            processing_ms, status, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ready', ?)
                        """,
                        (
                            item_id,
                            enhancement_run_id,
                            mission_id,
                            frame_index,
                            timestamp_sec,
                            enhancer_id,
                            image_path,
                            1 if applied else 0,
                            mean_luminance_before,
                            mean_luminance_after,
                            contrast_before,
                            contrast_after,
                            sharpness_before,
                            sharpness_after,
                            processing_ms,
                            now,
                        ),
                    )
                    conn.execute(
                        """
                        UPDATE enhancement_runs
                        SET processed_frames = processed_frames + 1
                        WHERE enhancement_run_id = ?
                        """,
                        (enhancement_run_id,),
                    )
                    conn.execute(
                        """
                        INSERT INTO pool_events (mission_id, stage, run_id, event_type, payload_json, created_at)
                        VALUES (?, 'enhancement', ?, 'frame_enhanced', ?, ?)
                        """,
                        (
                            mission_id,
                            enhancement_run_id,
                            json.dumps(
                                {
                                    "item_id": item_id,
                                    "enhancer_id": enhancer_id,
                                    "frame_index": frame_index,
                                    "luminance_after": mean_luminance_after,
                                }
                            ),
                            now,
                        ),
                    )
            finally:
                conn.close()
        return item_id

    def get_enhancement_run(self, run_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM enhancement_runs WHERE enhancement_run_id = ?", (run_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_enhancement_runs(self, mission_id: str) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM enhancement_runs WHERE mission_id = ? ORDER BY created_at ASC",
                (mission_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_enhanced_item(self, item_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM enhanced_pool_items WHERE item_id = ?", (item_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_unconsumed_enhanced_items(
        self,
        enhancement_run_id: str,
        detection_run_id: str,
    ) -> list[dict[str, Any]]:
        """Return enhanced frames published to the pool not yet processed by this detection run."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT e.*, pf.width, pf.height, pf.latitude, pf.longitude,
                       pf.altitude_m, pf.heading_deg, pf.gimbal_pitch_deg, pf.camera_id
                FROM enhanced_pool_items e
                JOIN pool_frames pf
                  ON pf.mission_id = e.mission_id AND pf.frame_index = e.frame_index
                WHERE e.enhancement_run_id = ?
                  AND e.status = 'ready'
                  AND NOT EXISTS (
                      SELECT 1 FROM detection_pool_frames df
                      WHERE df.detection_run_id = ? AND df.frame_index = e.frame_index
                  )
                ORDER BY e.frame_index ASC
                """,
                (enhancement_run_id, detection_run_id),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # --- Stage 3: Detection Consumer Runs & Result Pool ---

    def create_detection_run(
        self,
        *,
        mission_id: str,
        enhancement_run_id: str,
        enhancer_id: str,
        task: str,
        detector_id: str,
        detector_backend: str,
        confidence_threshold: float,
        total_frames: int,
    ) -> dict[str, Any]:
        run_id = f"dr-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._write_lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO detection_runs (
                            detection_run_id, mission_id, enhancement_run_id, enhancer_id,
                            task, detector_id, detector_backend, confidence_threshold,
                            status, total_frames, processed_frames, total_detections,
                            total_tracks, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, 0, 0, 0, ?)
                        """,
                        (
                            run_id,
                            mission_id,
                            enhancement_run_id,
                            enhancer_id,
                            task,
                            detector_id,
                            detector_backend,
                            confidence_threshold,
                            total_frames,
                            now,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO pool_events (mission_id, stage, run_id, event_type, payload_json, created_at)
                        VALUES (?, 'detection', ?, 'run_queued', ?, ?)
                        """,
                        (
                            mission_id,
                            run_id,
                            json.dumps(
                                {
                                    "enhancement_run_id": enhancement_run_id,
                                    "enhancer_id": enhancer_id,
                                    "detector_id": detector_id,
                                }
                            ),
                            now,
                        ),
                    )
                row = conn.execute(
                    "SELECT * FROM detection_runs WHERE detection_run_id = ?", (run_id,)
                ).fetchone()
                assert row is not None
                return dict(row)
            finally:
                conn.close()

    def set_detection_run_status(
        self,
        run_id: str,
        status: str,
        *,
        total_tracks: int | None = None,
        error_message: str | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._write_lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT mission_id, enhancer_id, detector_id FROM detection_runs WHERE detection_run_id = ?",
                    (run_id,),
                ).fetchone()
                if row is None:
                    return
                with conn:
                    if status == "running":
                        conn.execute(
                            "UPDATE detection_runs SET status = ?, started_at = ? WHERE detection_run_id = ?",
                            (status, now, run_id),
                        )
                    elif status in {"completed", "failed"}:
                        if total_tracks is not None:
                            conn.execute(
                                """
                                UPDATE detection_runs
                                SET status = ?, total_tracks = ?, error_message = ?, completed_at = ?
                                WHERE detection_run_id = ?
                                """,
                                (status, total_tracks, error_message, now, run_id),
                            )
                        else:
                            conn.execute(
                                """
                                UPDATE detection_runs
                                SET status = ?, error_message = ?, completed_at = ?
                                WHERE detection_run_id = ?
                                """,
                                (status, error_message, now, run_id),
                            )
                    conn.execute(
                        """
                        INSERT INTO pool_events (mission_id, stage, run_id, event_type, payload_json, created_at)
                        VALUES (?, 'detection', ?, ?, ?, ?)
                        """,
                        (
                            row["mission_id"],
                            run_id,
                            f"run_{status}",
                            json.dumps(
                                {
                                    "enhancer_id": row["enhancer_id"],
                                    "detector_id": row["detector_id"],
                                    "error": error_message,
                                }
                            ),
                            now,
                        ),
                    )
            finally:
                conn.close()

    def publish_detection_frame_result(
        self,
        *,
        detection_run_id: str,
        enhancement_run_id: str,
        mission_id: str,
        frame_index: int,
        timestamp_sec: float,
        enhancer_id: str,
        detector_id: str,
        detections: list[Detection],
        annotated_image_path: str,
        processing_ms: float,
    ) -> None:
        now = utc_now_iso()
        avg_conf = (
            sum(d.confidence for d in detections) / len(detections) if detections else 0.0
        )
        det_frame_id = f"df-{uuid.uuid4().hex[:12]}"
        with self._write_lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO detection_pool_frames (
                            det_frame_id, detection_run_id, enhancement_run_id, mission_id,
                            frame_index, timestamp_sec, detection_count, avg_confidence,
                            annotated_image_path, processing_ms, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            det_frame_id,
                            detection_run_id,
                            enhancement_run_id,
                            mission_id,
                            frame_index,
                            timestamp_sec,
                            len(detections),
                            round(avg_conf, 4),
                            annotated_image_path,
                            round(processing_ms, 2),
                            now,
                        ),
                    )
                    for det in detections:
                        conn.execute(
                            """
                            INSERT INTO detection_pool_items (
                                pool_detection_id, detection_run_id, enhancement_run_id,
                                mission_id, frame_index, timestamp_sec, enhancer_id,
                                detector_id, track_id, class_id, class_name, confidence,
                                x1, y1, x2, y2, latitude, longitude, altitude_m,
                                annotated_image_path, attributes_json, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                f"pdet-{uuid.uuid4().hex[:12]}",
                                detection_run_id,
                                enhancement_run_id,
                                mission_id,
                                frame_index,
                                timestamp_sec,
                                enhancer_id,
                                detector_id,
                                det.track_id,
                                det.class_id,
                                det.class_name,
                                det.confidence,
                                det.bbox.x1,
                                det.bbox.y1,
                                det.bbox.x2,
                                det.bbox.y2,
                                det.geo.latitude,
                                det.geo.longitude,
                                det.geo.altitude_m,
                                annotated_image_path,
                                json.dumps(det.attributes),
                                now,
                            ),
                        )
                    conn.execute(
                        """
                        UPDATE detection_runs
                        SET processed_frames = processed_frames + 1,
                            total_detections = total_detections + ?
                        WHERE detection_run_id = ?
                        """,
                        (len(detections), detection_run_id),
                    )
                    conn.execute(
                        """
                        INSERT INTO pool_events (mission_id, stage, run_id, event_type, payload_json, created_at)
                        VALUES (?, 'detection', ?, 'frame_detected', ?, ?)
                        """,
                        (
                            mission_id,
                            detection_run_id,
                            json.dumps(
                                {
                                    "enhancer_id": enhancer_id,
                                    "detector_id": detector_id,
                                    "frame_index": frame_index,
                                    "detections": len(detections),
                                }
                            ),
                            now,
                        ),
                    )
            finally:
                conn.close()

    def get_detection_run(self, run_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM detection_runs WHERE detection_run_id = ?", (run_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_detection_runs(self, mission_id: str) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM detection_runs WHERE mission_id = ? ORDER BY created_at ASC",
                (mission_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_detection_frame_image_path(
        self, detection_run_id: str, frame_index: int
    ) -> str | None:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT annotated_image_path FROM detection_pool_frames
                WHERE detection_run_id = ? AND frame_index = ?
                """,
                (detection_run_id, frame_index),
            ).fetchone()
            return row["annotated_image_path"] if row else None
        finally:
            conn.close()

    def get_pool_status(self, mission_id: str, event_limit: int = 40) -> dict[str, Any]:
        conn = self._connect()
        try:
            frame_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM pool_frames WHERE mission_id = ?",
                    (mission_id,),
                ).fetchone()["cnt"]
            )
            enh_runs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM enhancement_runs WHERE mission_id = ? ORDER BY created_at ASC",
                    (mission_id,),
                ).fetchall()
            ]
            det_runs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM detection_runs WHERE mission_id = ? ORDER BY created_at ASC",
                    (mission_id,),
                ).fetchall()
            ]
            events = [
                {
                    "event_id": r["event_id"],
                    "stage": r["stage"],
                    "run_id": r["run_id"],
                    "event_type": r["event_type"],
                    "payload": json.loads(r["payload_json"] or "{}"),
                    "created_at": r["created_at"],
                }
                for r in conn.execute(
                    """
                    SELECT * FROM pool_events
                    WHERE mission_id = ?
                    ORDER BY event_id DESC
                    LIMIT ?
                    """,
                    (mission_id, event_limit),
                ).fetchall()
            ]
            events.reverse()
            return {
                "mission_id": mission_id,
                "raw_frame_count": frame_count,
                "enhancement_runs": enh_runs,
                "detection_runs": det_runs,
                "events": events,
            }
        finally:
            conn.close()

    def build_comparison(self, mission_id: str, frame_index: int = 0) -> dict[str, Any]:
        """Build a rich side-by-side comparison payload across all enhancement & detection runs."""
        conn = self._connect()
        try:
            pf = conn.execute(
                "SELECT * FROM pool_frames WHERE mission_id = ? AND frame_index = ?",
                (mission_id, frame_index),
            ).fetchone()
            enh_runs = conn.execute(
                "SELECT * FROM enhancement_runs WHERE mission_id = ? ORDER BY created_at ASC",
                (mission_id,),
            ).fetchall()

            entries: list[dict[str, Any]] = []
            for er in enh_runs:
                er_id = er["enhancement_run_id"]
                item = conn.execute(
                    """
                    SELECT * FROM enhanced_pool_items
                    WHERE enhancement_run_id = ? AND frame_index = ?
                    """,
                    (er_id, frame_index),
                ).fetchone()

                agg = conn.execute(
                    """
                    SELECT
                        AVG(mean_luminance_before) AS avg_luma_before,
                        AVG(mean_luminance_after) AS avg_luma_after,
                        AVG(contrast_before) AS avg_contrast_before,
                        AVG(contrast_after) AS avg_contrast_after,
                        AVG(sharpness_before) AS avg_sharp_before,
                        AVG(sharpness_after) AS avg_sharp_after,
                        AVG(processing_ms) AS avg_ms
                    FROM enhanced_pool_items
                    WHERE enhancement_run_id = ?
                    """,
                    (er_id,),
                ).fetchone()

                det_runs = conn.execute(
                    "SELECT * FROM detection_runs WHERE enhancement_run_id = ? ORDER BY created_at ASC",
                    (er_id,),
                ).fetchall()

                det_comparisons: list[dict[str, Any]] = []
                for dr in det_runs:
                    dr_id = dr["detection_run_id"]
                    df = conn.execute(
                        """
                        SELECT * FROM detection_pool_frames
                        WHERE detection_run_id = ? AND frame_index = ?
                        """,
                        (dr_id, frame_index),
                    ).fetchone()
                    class_rows = conn.execute(
                        """
                        SELECT class_name, COUNT(*) AS cnt, AVG(confidence) AS avg_conf
                        FROM detection_pool_items
                        WHERE detection_run_id = ?
                        GROUP BY class_name
                        """,
                        (dr_id,),
                    ).fetchall()
                    frame_dets = [
                        {
                            "class_name": d["class_name"],
                            "confidence": d["confidence"],
                            "track_id": d["track_id"],
                            "bbox": {
                                "x1": d["x1"],
                                "y1": d["y1"],
                                "x2": d["x2"],
                                "y2": d["y2"],
                            },
                        }
                        for d in conn.execute(
                            """
                            SELECT class_name, confidence, track_id, x1, y1, x2, y2
                            FROM detection_pool_items
                            WHERE detection_run_id = ? AND frame_index = ?
                            ORDER BY confidence DESC
                            """,
                            (dr_id, frame_index),
                        ).fetchall()
                    ]
                    det_comparisons.append(
                        {
                            "detection_run_id": dr_id,
                            "task": dr["task"],
                            "detector_id": dr["detector_id"],
                            "detector_backend": dr["detector_backend"],
                            "status": dr["status"],
                            "total_detections": int(dr["total_detections"]),
                            "total_tracks": int(dr["total_tracks"]),
                            "frame_detection_count": int(df["detection_count"]) if df else 0,
                            "frame_avg_confidence": float(df["avg_confidence"]) if df else 0.0,
                            "frame_processing_ms": float(df["processing_ms"]) if df else 0.0,
                            "annotated_image_url": (
                                f"/api/v1/pool/detections/{dr_id}/frames/{frame_index}/image"
                                if df and df["annotated_image_path"]
                                else None
                            ),
                            "class_breakdown": {
                                r["class_name"]: {
                                    "count": int(r["cnt"]),
                                    "avg_confidence": round(float(r["avg_conf"]), 4),
                                }
                                for r in class_rows
                            },
                            "frame_detections": frame_dets,
                        }
                    )

                entries.append(
                    {
                        "enhancement_run_id": er_id,
                        "enhancer_id": er["enhancer_id"],
                        "enhancer_name": er["enhancer_name"],
                        "enhancer_provider": er["enhancer_provider"],
                        "status": er["status"],
                        "processed_frames": int(er["processed_frames"]),
                        "total_frames": int(er["total_frames"]),
                        "params": json.loads(er["params_json"] or "{}"),
                        "enhanced_item_id": item["item_id"] if item else None,
                        "enhanced_image_url": (
                            f"/api/v1/pool/items/{item['item_id']}/image" if item else None
                        ),
                        "frame_metrics": (
                            {
                                "applied": bool(item["applied"]),
                                "luminance_before": float(item["mean_luminance_before"]),
                                "luminance_after": float(item["mean_luminance_after"]),
                                "contrast_before": float(item["contrast_before"]),
                                "contrast_after": float(item["contrast_after"]),
                                "sharpness_before": float(item["sharpness_before"]),
                                "sharpness_after": float(item["sharpness_after"]),
                                "processing_ms": float(item["processing_ms"]),
                            }
                            if item
                            else None
                        ),
                        "mission_avg_metrics": {
                            "luminance_before": round(float(agg["avg_luma_before"] or 0.0), 4),
                            "luminance_after": round(float(agg["avg_luma_after"] or 0.0), 4),
                            "contrast_before": round(float(agg["avg_contrast_before"] or 0.0), 4),
                            "contrast_after": round(float(agg["avg_contrast_after"] or 0.0), 4),
                            "sharpness_before": round(float(agg["avg_sharp_before"] or 0.0), 4),
                            "sharpness_after": round(float(agg["avg_sharp_after"] or 0.0), 4),
                            "avg_processing_ms": round(float(agg["avg_ms"] or 0.0), 2),
                        },
                        "detection_runs": det_comparisons,
                    }
                )

            return {
                "mission_id": mission_id,
                "frame_index": frame_index,
                "raw_frame": (
                    {
                        "timestamp_sec": float(pf["timestamp_sec"]),
                        "width": int(pf["width"]),
                        "height": int(pf["height"]),
                        "latitude": pf["latitude"],
                        "longitude": pf["longitude"],
                        "altitude_m": pf["altitude_m"],
                        "raw_image_url": f"/api/v1/pool/missions/{mission_id}/frames/{frame_index}/raw",
                    }
                    if pf
                    else None
                ),
                "enhancements": entries,
            }
        finally:
            conn.close()
