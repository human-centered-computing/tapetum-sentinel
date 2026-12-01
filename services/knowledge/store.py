"""SQLite + FTS5 local-first knowledge base and evidence index for Tapetum Sentinel."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from database.migrator import apply_migrations, connect_sqlite
from services.common.contracts import (
    BoundingBox,
    Detection,
    EnhancementMetrics,
    EvidenceCitation,
    FrameMetadata,
    GeoMetadata,
    MissionSummary,
    TrackSummary,
    utc_now_iso,
)


class KnowledgeStore:
    """Persists missions, frames, detections, tracks, and evidence indexes in local SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        apply_migrations(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def save_mission_analysis(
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
        enhanced_enabled: bool,
        frames: list[FrameMetadata],
        enhancement_metrics: list[EnhancementMetrics],
        frame_image_paths: list[dict[str, str | None]],
        detections_per_frame: list[list[Detection]],
        tracks: list[TrackSummary],
        metadata: dict[str, Any] | None = None,
    ) -> MissionSummary:
        created_at = utc_now_iso()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO missions (
                        mission_id, name, task, model_id, model_revision,
                        source_path, source_type, source_sha256, camera_id,
                        fps, total_frames, enhanced_enabled, status, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?)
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
                        len(frames),
                        1 if enhanced_enabled else 0,
                        json.dumps(metadata or {}),
                        created_at,
                    ),
                )

                for meta, em, paths in zip(frames, enhancement_metrics, frame_image_paths):
                    conn.execute(
                        """
                        INSERT INTO frames (
                            mission_id, frame_index, timestamp_sec, width, height,
                            mean_luminance_before, mean_luminance_after, enhancement_applied,
                            latitude, longitude, altitude_m, heading_deg, gimbal_pitch_deg,
                            original_image_path, enhanced_image_path, annotated_image_path,
                            metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            mission_id,
                            meta.frame_index,
                            meta.timestamp_sec,
                            meta.width,
                            meta.height,
                            em.mean_luminance_before,
                            em.mean_luminance_after,
                            1 if em.applied else 0,
                            meta.geo.latitude,
                            meta.geo.longitude,
                            meta.geo.altitude_m,
                            meta.geo.heading_deg,
                            meta.geo.gimbal_pitch_deg,
                            paths.get("original"),
                            paths.get("enhanced"),
                            paths.get("annotated"),
                            json.dumps(meta.extra),
                        ),
                    )

                for trk in tracks:
                    conn.execute(
                        """
                        INSERT INTO tracks (
                            track_uid, mission_id, track_id, primary_class,
                            first_frame_index, last_frame_index,
                            first_timestamp_sec, last_timestamp_sec,
                            detection_count, avg_confidence, max_confidence,
                            first_latitude, first_longitude, last_latitude, last_longitude
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trk.track_uid,
                            mission_id,
                            trk.track_id,
                            trk.primary_class,
                            trk.first_frame_index,
                            trk.last_frame_index,
                            trk.first_timestamp_sec,
                            trk.last_timestamp_sec,
                            trk.detection_count,
                            trk.avg_confidence,
                            trk.max_confidence,
                            trk.first_geo.latitude,
                            trk.first_geo.longitude,
                            trk.last_geo.latitude,
                            trk.last_geo.longitude,
                        ),
                    )

                for frame_dets in detections_per_frame:
                    for det in frame_dets:
                        conn.execute(
                            """
                            INSERT INTO detections (
                                detection_id, mission_id, frame_index, timestamp_sec,
                                track_id, class_id, class_name, confidence,
                                x1, y1, x2, y2, latitude, longitude, altitude_m,
                                model_id, evidence_path, attributes_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                det.detection_id,
                                mission_id,
                                det.frame_index,
                                det.timestamp_sec,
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
                                det.model_id,
                                det.evidence_path,
                                json.dumps(det.attributes),
                            ),
                        )
                        searchable = (
                            f"mission {name} task {task} class {det.class_name} "
                            f"track {det.track_id} frame {det.frame_index} "
                            f"time {det.timestamp_sec}s model {det.model_id}"
                        )
                        if det.geo.latitude is not None and det.geo.longitude is not None:
                            searchable += (
                                f" gps {det.geo.latitude:.5f} {det.geo.longitude:.5f}"
                            )
                        conn.execute(
                            "INSERT INTO evidence_fts (detection_id, mission_id, searchable_text) VALUES (?, ?, ?)",
                            (det.detection_id, mission_id, searchable),
                        )
        finally:
            conn.close()

        summary = self.get_mission(mission_id)
        assert summary is not None
        return summary

    def list_missions(self, limit: int = 50) -> list[MissionSummary]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM missions ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_mission_summary(conn, row) for row in rows]
        finally:
            conn.close()

    def get_mission(self, mission_id: str) -> MissionSummary | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM missions WHERE mission_id = ?", (mission_id,)
            ).fetchone()
            if row is None:
                return None
            return self._row_to_mission_summary(conn, row)
        finally:
            conn.close()

    def _row_to_mission_summary(
        self, conn: sqlite3.Connection, row: sqlite3.Row
    ) -> MissionSummary:
        mid = row["mission_id"]
        det_rows = conn.execute(
            "SELECT class_name, COUNT(*) AS cnt FROM detections WHERE mission_id = ? GROUP BY class_name",
            (mid,),
        ).fetchall()
        class_counts = {r["class_name"]: int(r["cnt"]) for r in det_rows}
        total_detections = sum(class_counts.values())
        track_count = int(
            conn.execute(
                "SELECT COUNT(*) AS cnt FROM tracks WHERE mission_id = ?", (mid,)
            ).fetchone()["cnt"]
        )
        return MissionSummary(
            mission_id=mid,
            name=row["name"],
            task=row["task"],
            model_id=row["model_id"],
            model_revision=row["model_revision"],
            source_type=row["source_type"],
            camera_id=row["camera_id"],
            fps=float(row["fps"]),
            total_frames=int(row["total_frames"]),
            total_detections=total_detections,
            total_tracks=track_count,
            enhanced_enabled=bool(row["enhanced_enabled"]),
            class_counts=class_counts,
            status=row["status"],
            created_at=row["created_at"],
        )

    def get_mission_frames(self, mission_id: str) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM frames WHERE mission_id = ? ORDER BY frame_index ASC",
                (mission_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_frame(self, mission_id: str, frame_index: int) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM frames WHERE mission_id = ? AND frame_index = ?",
                (mission_id, frame_index),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_detection(self, detection_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM detections WHERE detection_id = ?", (detection_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def query_detections(
        self,
        *,
        mission_id: str | None = None,
        class_name: str | None = None,
        track_id: int | None = None,
        min_confidence: float | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 100,
    ) -> list[EvidenceCitation]:
        clauses: list[str] = []
        params: list[Any] = []
        if mission_id is not None:
            clauses.append("mission_id = ?")
            params.append(mission_id)
        if class_name is not None:
            clauses.append("LOWER(class_name) = LOWER(?)")
            params.append(class_name)
        if track_id is not None:
            clauses.append("track_id = ?")
            params.append(track_id)
        if min_confidence is not None:
            clauses.append("confidence >= ?")
            params.append(min_confidence)
        if start_time is not None:
            clauses.append("timestamp_sec >= ?")
            params.append(start_time)
        if end_time is not None:
            clauses.append("timestamp_sec <= ?")
            params.append(end_time)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM detections
            {where}
            ORDER BY confidence DESC, frame_index ASC
            LIMIT ?
        """
        params.append(limit)

        conn = self._connect()
        try:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_citation(r) for r in rows]
        finally:
            conn.close()

    def get_tracks(
        self, mission_id: str, primary_class: str | None = None
    ) -> list[TrackSummary]:
        conn = self._connect()
        try:
            if primary_class:
                rows = conn.execute(
                    """
                    SELECT * FROM tracks
                    WHERE mission_id = ? AND LOWER(primary_class) = LOWER(?)
                    ORDER BY track_id ASC
                    """,
                    (mission_id, primary_class),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tracks WHERE mission_id = ? ORDER BY track_id ASC",
                    (mission_id,),
                ).fetchall()
            return [
                TrackSummary(
                    track_uid=r["track_uid"],
                    mission_id=r["mission_id"],
                    track_id=int(r["track_id"]),
                    primary_class=r["primary_class"],
                    first_frame_index=int(r["first_frame_index"]),
                    last_frame_index=int(r["last_frame_index"]),
                    first_timestamp_sec=float(r["first_timestamp_sec"]),
                    last_timestamp_sec=float(r["last_timestamp_sec"]),
                    detection_count=int(r["detection_count"]),
                    avg_confidence=float(r["avg_confidence"]),
                    max_confidence=float(r["max_confidence"]),
                    first_geo=GeoMetadata(
                        latitude=r["first_latitude"], longitude=r["first_longitude"]
                    ),
                    last_geo=GeoMetadata(
                        latitude=r["last_latitude"], longitude=r["last_longitude"]
                    ),
                )
                for r in rows
            ]
        finally:
            conn.close()

    def search_evidence(
        self,
        query_text: str,
        mission_id: str | None = None,
        limit: int = 12,
    ) -> list[EvidenceCitation]:
        tokens = [t for t in re.findall(r"[a-zA-Z0-9_]+", query_text.lower()) if len(t) >= 2]
        if not tokens:
            return self.query_detections(mission_id=mission_id, limit=limit)

        fts_expr = " OR ".join(f'"{t}"*' for t in tokens[:8])
        conn = self._connect()
        try:
            if mission_id:
                rows = conn.execute(
                    """
                    SELECT d.* FROM evidence_fts f
                    JOIN detections d ON d.detection_id = f.detection_id
                    WHERE f.mission_id = ? AND f.searchable_text MATCH ?
                    ORDER BY bm25(evidence_fts), d.confidence DESC
                    LIMIT ?
                    """,
                    (mission_id, fts_expr, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT d.* FROM evidence_fts f
                    JOIN detections d ON d.detection_id = f.detection_id
                    WHERE f.searchable_text MATCH ?
                    ORDER BY bm25(evidence_fts), d.confidence DESC
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                ).fetchall()
            return [self._row_to_citation(r) for r in rows]
        except sqlite3.OperationalError:
            return self.query_detections(mission_id=mission_id, limit=limit)
        finally:
            conn.close()

    def get_mission_analytics(self, mission_id: str) -> dict[str, Any]:
        summary = self.get_mission(mission_id)
        if summary is None:
            return {}

        conn = self._connect()
        try:
            track_by_class = {
                r["primary_class"]: int(r["cnt"])
                for r in conn.execute(
                    "SELECT primary_class, COUNT(*) AS cnt FROM tracks WHERE mission_id = ? GROUP BY primary_class",
                    (mission_id,),
                ).fetchall()
            }
            time_row = conn.execute(
                """
                SELECT
                    MIN(timestamp_sec) AS min_t,
                    MAX(timestamp_sec) AS max_t,
                    AVG(mean_luminance_before) AS avg_luma_before,
                    AVG(mean_luminance_after) AS avg_luma_after,
                    SUM(enhancement_applied) AS enhanced_frames,
                    MIN(latitude) AS min_lat,
                    MAX(latitude) AS max_lat,
                    MIN(longitude) AS min_lon,
                    MAX(longitude) AS max_lon,
                    AVG(altitude_m) AS avg_alt
                FROM frames
                WHERE mission_id = ?
                """,
                (mission_id,),
            ).fetchone()
            return {
                "mission": summary.model_dump(),
                "unique_tracks_by_class": track_by_class,
                "time_span_sec": [
                    float(time_row["min_t"]) if time_row["min_t"] is not None else 0.0,
                    float(time_row["max_t"]) if time_row["max_t"] is not None else 0.0,
                ],
                "enhancement_summary": {
                    "enhanced_frames": int(time_row["enhanced_frames"] or 0),
                    "avg_luminance_before": round(float(time_row["avg_luma_before"] or 0.0), 4),
                    "avg_luminance_after": round(float(time_row["avg_luma_after"] or 0.0), 4),
                },
                "geo_bounds": {
                    "min_lat": time_row["min_lat"],
                    "max_lat": time_row["max_lat"],
                    "min_lon": time_row["min_lon"],
                    "max_lon": time_row["max_lon"],
                    "avg_altitude_m": round(float(time_row["avg_alt"]), 2)
                    if time_row["avg_alt"] is not None
                    else None,
                },
            }
        finally:
            conn.close()

    def record_model_promotion(
        self,
        *,
        task: str,
        previous_model_id: str | None,
        new_model_id: str,
        action: str,
        approved_by: str,
        metrics: dict[str, Any] | None = None,
        notes: str = "",
    ) -> str:
        promotion_id = f"prom-{uuid.uuid4().hex[:10]}"
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO model_promotions (
                        promotion_id, task, previous_model_id, new_model_id,
                        action, approved_by, metrics_json, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        promotion_id,
                        task,
                        previous_model_id,
                        new_model_id,
                        action,
                        approved_by,
                        json.dumps(metrics or {}),
                        notes,
                        utc_now_iso(),
                    ),
                )
        finally:
            conn.close()
        return promotion_id

    @staticmethod
    def _row_to_citation(row: sqlite3.Row) -> EvidenceCitation:
        mid = row["mission_id"]
        fidx = int(row["frame_index"])
        return EvidenceCitation(
            detection_id=row["detection_id"],
            mission_id=mid,
            frame_index=fidx,
            timestamp_sec=float(row["timestamp_sec"]),
            track_id=int(row["track_id"]) if row["track_id"] is not None else None,
            class_name=row["class_name"],
            confidence=float(row["confidence"]),
            bbox=BoundingBox(
                x1=float(row["x1"]),
                y1=float(row["y1"]),
                x2=float(row["x2"]),
                y2=float(row["y2"]),
            ),
            geo=GeoMetadata(
                latitude=row["latitude"],
                longitude=row["longitude"],
                altitude_m=row["altitude_m"],
            ),
            evidence_path=row["evidence_path"],
            evidence_url=f"/api/v1/missions/{mid}/frames/{fidx}/image?variant=annotated",
        )
