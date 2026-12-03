"""Independent Producer-Consumer Coordinator executing any Enhancer & Detector over the Result Pool.

Architecture:
    Stage 1 (Ingest)    -> publishes raw frames to `pool_frames`
    Stage 2 (Producer)  -> independent Enhancement worker(s) stream frames from `pool_frames`,
                           run ANY EnhancerPlugin, and publish frame-by-frame into `enhanced_pool_items`
    Stage 3 (Consumer)  -> independent Detection worker(s) watch `enhanced_pool_items` as items
                           arrive, run ANY DetectorBackend + MultiObjectTracker, and publish results
                           into `detection_pool_items` (and optionally sync primary run into KnowledgeStore)
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from services.common.config import Settings
from services.common.contracts import (
    Detection,
    EnhancementMetrics,
    FrameMetadata,
    GeoMetadata,
)
from services.common.media import (
    decode_image_bytes,
    extract_frames_from_media,
    render_annotated_evidence,
    save_rgb_image,
)
from services.common.registry import ModelRegistry, sha256_file
from services.detection.service import DetectionService
from services.enhancement.registry import EnhancerRegistry
from services.knowledge.store import KnowledgeStore
from services.pool.store import ResultPoolStore
from services.tracking.metadata_fusion import (
    TelemetrySample,
    fuse_frame_metadata,
    parse_telemetry_sidecar,
)
from services.tracking.tracker import MultiObjectTracker


class PoolCoordinator:
    """Runs decoupled, asynchronous Enhancement producers and Detection consumers over ResultPoolStore."""

    def __init__(
        self,
        *,
        settings: Settings,
        pool_store: ResultPoolStore,
        knowledge_store: KnowledgeStore,
        enhancer_registry: EnhancerRegistry,
        model_registry: ModelRegistry,
        detection_service: DetectionService,
        max_workers: int = 6,
    ) -> None:
        self.settings = settings
        self.pool_store = pool_store
        self.knowledge_store = knowledge_store
        self.enhancer_registry = enhancer_registry
        self.model_registry = model_registry
        self.detection_service = detection_service
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="tapetum-pool"
        )
        self._futures: dict[str, Future[Any]] = {}
        self._conditions: dict[str, threading.Condition] = {}
        self._cond_lock = threading.Lock()
        self._knowledge_synced_missions: set[str] = set()
        self._sync_lock = threading.Lock()

    def _get_condition(self, enhancement_run_id: str) -> threading.Condition:
        with self._cond_lock:
            cond = self._conditions.get(enhancement_run_id)
            if cond is None:
                cond = threading.Condition()
                self._conditions[enhancement_run_id] = cond
            return cond

    def _notify_enhancement_progress(self, enhancement_run_id: str) -> None:
        cond = self._get_condition(enhancement_run_id)
        with cond:
            cond.notify_all()

    # --- Stage 1: Ingest Media into Raw Frame Pool ---

    def ingest_mission(
        self,
        *,
        source_path: Path,
        name: str,
        task_id: str,
        sample_fps: float | None = None,
        max_frames: int = 60,
        telemetry_text: str | None = None,
        telemetry_filename: str = "telemetry.json",
        camera_id: str | None = None,
        detector_model_id: str | None = None,
    ) -> dict[str, Any]:
        """Decode media and telemetry into the Stage 1 raw frame pool (`pool_frames`)."""
        model = self.detection_service.resolve_model(task_id, model_id=detector_model_id)
        fps = sample_fps if sample_fps is not None else self.settings.default_sample_fps
        source_type, effective_fps, extracted = extract_frames_from_media(
            source_path, sample_fps=fps, max_frames=max_frames
        )
        telemetry: list[TelemetrySample] = (
            parse_telemetry_sidecar(telemetry_text, telemetry_filename)
            if telemetry_text
            else []
        )

        mission_id = f"msn-{uuid.uuid4().hex[:10]}"
        raw_dir = self.settings.data_dir / "pool" / mission_id / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        self.pool_store.register_mission_shell(
            mission_id=mission_id,
            name=name,
            task=task_id,
            model_id=model.model_id,
            model_revision=model.revision,
            source_path=str(source_path),
            source_type=source_type,
            source_sha256=sha256_file(source_path),
            camera_id=camera_id,
            fps=effective_fps,
            total_frames=len(extracted),
            metadata={"mode": "decoupled_result_pool"},
        )

        for ef in extracted:
            h, w, _ = ef.image.shape
            raw_path = save_rgb_image(ef.image, raw_dir / f"frame_{ef.frame_index:05d}.png")
            base_meta = FrameMetadata(
                frame_index=ef.frame_index,
                timestamp_sec=ef.timestamp_sec,
                width=w,
                height=h,
                camera_id=camera_id,
            )
            fused_meta, _ = fuse_frame_metadata(base_meta, telemetry, [])
            self.pool_store.add_pool_frame(
                mission_id=mission_id,
                meta=fused_meta,
                raw_image_path=str(raw_path),
                frame_sha256=sha256_file(raw_path),
            )

        return {
            "mission_id": mission_id,
            "name": name,
            "task": task_id,
            "source_type": source_type,
            "fps": effective_fps,
            "total_frames": len(extracted),
        }

    # --- Stage 2: Independent Enhancement Producer Worker ---

    def start_enhancement_run(
        self,
        *,
        mission_id: str,
        enhancer_id: str,
        params: dict[str, Any] | None = None,
        per_frame_delay_sec: float = 0.0,
    ) -> dict[str, Any]:
        """Launch an independent enhancement producer writing frame-by-frame to `enhanced_pool_items`."""
        entry = self.enhancer_registry.get_entry(enhancer_id)
        plugin = self.enhancer_registry.get_plugin(enhancer_id)
        pool_frames = self.pool_store.get_pool_frames(mission_id)
        if not pool_frames:
            raise ValueError(f"Mission '{mission_id}' has no frames in the raw frame pool.")

        merged_params = {**entry.default_params, **(params or {})}
        run = self.pool_store.create_enhancement_run(
            mission_id=mission_id,
            enhancer_id=entry.enhancer_id,
            enhancer_name=entry.display_name,
            enhancer_provider=entry.provider,
            params=merged_params,
            total_frames=len(pool_frames),
        )
        run_id = run["enhancement_run_id"]

        def _worker() -> None:
            self.pool_store.set_enhancement_run_status(run_id, "running")
            out_dir = self.settings.data_dir / "pool" / mission_id / "enhanced" / run_id
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                for pf in pool_frames:
                    raw_img = decode_image_bytes(Path(pf["raw_image_path"]).read_bytes())
                    res = plugin.enhance(raw_img, merged_params)
                    enh_path = save_rgb_image(
                        res.image,
                        out_dir / f"frame_{int(pf['frame_index']):05d}.png",
                    )
                    self.pool_store.publish_enhanced_item(
                        enhancement_run_id=run_id,
                        mission_id=mission_id,
                        frame_index=int(pf["frame_index"]),
                        timestamp_sec=float(pf["timestamp_sec"]),
                        enhancer_id=entry.enhancer_id,
                        image_path=str(enh_path),
                        applied=res.applied,
                        mean_luminance_before=res.mean_luminance_before,
                        mean_luminance_after=res.mean_luminance_after,
                        contrast_before=res.contrast_before,
                        contrast_after=res.contrast_after,
                        sharpness_before=res.sharpness_before,
                        sharpness_after=res.sharpness_after,
                        processing_ms=res.processing_ms,
                    )
                    self._notify_enhancement_progress(run_id)
                    if per_frame_delay_sec > 0:
                        time.sleep(per_frame_delay_sec)
                self.pool_store.set_enhancement_run_status(run_id, "completed")
            except Exception as exc:
                self.pool_store.set_enhancement_run_status(
                    run_id, "failed", error_message=str(exc)
                )
            finally:
                self._notify_enhancement_progress(run_id)

        self._futures[run_id] = self._executor.submit(_worker)
        return run

    # --- Stage 3: Independent Detection Consumer Worker ---

    def start_detection_run(
        self,
        *,
        mission_id: str,
        enhancement_run_id: str,
        task_id: str,
        detector_model_id: str | None = None,
        confidence_threshold: float | None = None,
        sync_to_knowledge: bool = False,
        poll_interval_sec: float = 0.05,
    ) -> dict[str, Any]:
        """Launch an independent detection consumer processing enhanced items as they enter the pool."""
        enh_run = self.pool_store.get_enhancement_run(enhancement_run_id)
        if enh_run is None or enh_run["mission_id"] != mission_id:
            raise ValueError(
                f"Enhancement run '{enhancement_run_id}' not found for mission '{mission_id}'."
            )

        model = self.detection_service.resolve_model(task_id, model_id=detector_model_id)
        backend_name = self.detection_service.get_backend_name(model)
        conf_thresh = (
            confidence_threshold
            if confidence_threshold is not None
            else self.settings.default_confidence_threshold
        )

        det_run = self.pool_store.create_detection_run(
            mission_id=mission_id,
            enhancement_run_id=enhancement_run_id,
            enhancer_id=enh_run["enhancer_id"],
            task=task_id,
            detector_id=model.model_id,
            detector_backend=backend_name,
            confidence_threshold=conf_thresh,
            total_frames=int(enh_run["total_frames"]),
        )
        det_run_id = det_run["detection_run_id"]
        enhancer_id = enh_run["enhancer_id"]

        def _consumer_worker() -> None:
            self.pool_store.set_detection_run_status(det_run_id, "running")
            out_dir = self.settings.data_dir / "pool" / mission_id / "detected" / det_run_id
            out_dir.mkdir(parents=True, exist_ok=True)
            tracker = MultiObjectTracker()
            cond = self._get_condition(enhancement_run_id)

            # Accumulate frames/detections if this run should also populate KnowledgeStore for Q&A/feedback
            synced_frames: list[FrameMetadata] = []
            synced_enh_metrics: list[EnhancementMetrics] = []
            synced_paths: list[dict[str, str | None]] = []
            synced_dets: list[list[Detection]] = []
            pool_frames_by_idx = {
                int(pf["frame_index"]): pf for pf in self.pool_store.get_pool_frames(mission_id)
            }

            try:
                while True:
                    pending = self.pool_store.get_unconsumed_enhanced_items(
                        enhancement_run_id, det_run_id
                    )
                    if pending:
                        for item in pending:
                            t0 = time.perf_counter()
                            fidx = int(item["frame_index"])
                            ts = float(item["timestamp_sec"])
                            img = decode_image_bytes(Path(item["image_path"]).read_bytes())

                            resolved_model, raw_dets = self.detection_service.detect_frame(
                                image=img,
                                task_id=task_id,
                                frame_index=fidx,
                                timestamp_sec=ts,
                                confidence_threshold=conf_thresh,
                                model_id=model.model_id,
                            )

                            geo = GeoMetadata(
                                latitude=item["latitude"],
                                longitude=item["longitude"],
                                altitude_m=item["altitude_m"],
                                heading_deg=item["heading_deg"],
                                gimbal_pitch_deg=item["gimbal_pitch_deg"],
                            )
                            geo_dets = [d.model_copy(update={"geo": geo}) for d in raw_dets]
                            tracked_dets = tracker.update(fidx, geo_dets)

                            hud = (
                                f"TAPETUM | {enhancer_id} -> {resolved_model.model_id} | "
                                f"F#{fidx} t={ts:.2f}s"
                            )
                            ann_img = render_annotated_evidence(img, tracked_dets, header_text=hud)
                            ann_path = save_rgb_image(ann_img, out_dir / f"frame_{fidx:05d}.png")
                            final_dets = [
                                d.model_copy(update={"evidence_path": str(ann_path)})
                                for d in tracked_dets
                            ]
                            elapsed_ms = (time.perf_counter() - t0) * 1000.0

                            self.pool_store.publish_detection_frame_result(
                                detection_run_id=det_run_id,
                                enhancement_run_id=enhancement_run_id,
                                mission_id=mission_id,
                                frame_index=fidx,
                                timestamp_sec=ts,
                                enhancer_id=enhancer_id,
                                detector_id=resolved_model.model_id,
                                detections=final_dets,
                                annotated_image_path=str(ann_path),
                                processing_ms=elapsed_ms,
                            )

                            if sync_to_knowledge:
                                pf = pool_frames_by_idx.get(fidx, {})
                                synced_frames.append(
                                    FrameMetadata(
                                        frame_index=fidx,
                                        timestamp_sec=ts,
                                        width=int(item["width"]),
                                        height=int(item["height"]),
                                        geo=geo,
                                        camera_id=item["camera_id"],
                                    )
                                )
                                synced_enh_metrics.append(
                                    EnhancementMetrics(
                                        applied=bool(item["applied"]),
                                        mean_luminance_before=float(item["mean_luminance_before"]),
                                        mean_luminance_after=float(item["mean_luminance_after"]),
                                        contrast_before=float(item["contrast_before"]),
                                        contrast_after=float(item["contrast_after"]),
                                        processing_ms=float(item["processing_ms"]),
                                    )
                                )
                                synced_paths.append(
                                    {
                                        "original": pf.get("raw_image_path"),
                                        "enhanced": item["image_path"],
                                        "annotated": str(ann_path),
                                    }
                                )
                                synced_dets.append(final_dets)
                        continue

                    # No unconsumed items right now: check whether producer is done
                    current_enh = self.pool_store.get_enhancement_run(enhancement_run_id)
                    if current_enh is None or current_enh["status"] in {"completed", "failed"}:
                        # Final drain check before terminating
                        if not self.pool_store.get_unconsumed_enhanced_items(
                            enhancement_run_id, det_run_id
                        ):
                            if current_enh is None or current_enh["status"] == "failed":
                                reason = current_enh.get("error_message") if current_enh else "missing enhancement run"
                                raise RuntimeError(f"Enhancement run {enhancement_run_id} failed: {reason}")
                            break

                    with cond:
                        cond.wait(timeout=poll_interval_sec)

                tracks = tracker.summarize(mission_id)
                if sync_to_knowledge:
                    self._sync_primary_run_to_knowledge(
                        mission_id=mission_id,
                        frames=synced_frames,
                        enhancement_metrics=synced_enh_metrics,
                        frame_paths=synced_paths,
                        detections_per_frame=synced_dets,
                        tracks=tracks,
                    )
                    self.pool_store.update_mission_status(mission_id, "completed")
                self.pool_store.set_detection_run_status(
                    det_run_id, "completed", total_tracks=len(tracks)
                )
            except Exception as exc:
                self.pool_store.set_detection_run_status(
                    det_run_id, "failed", error_message=str(exc)
                )
                if sync_to_knowledge:
                    self.pool_store.update_mission_status(mission_id, "failed")

        self._futures[det_run_id] = self._executor.submit(_consumer_worker)
        return det_run

    def _sync_primary_run_to_knowledge(
        self,
        *,
        mission_id: str,
        frames: list[FrameMetadata],
        enhancement_metrics: list[EnhancementMetrics],
        frame_paths: list[dict[str, str | None]],
        detections_per_frame: list[list[Detection]],
        tracks: list[Any],
    ) -> None:
        """Populate canonical `frames`, `tracks`, `detections`, and `evidence_fts` for Q&A & Feedback."""
        with self._sync_lock:
            if mission_id in self._knowledge_synced_missions:
                return
            self._knowledge_synced_missions.add(mission_id)

        conn = self.knowledge_store._connect()
        try:
            mission_row = conn.execute(
                "SELECT name, task, model_id FROM missions WHERE mission_id = ?",
                (mission_id,),
            ).fetchone()
            if mission_row is None:
                return
            with conn:
                for meta, em, paths in zip(frames, enhancement_metrics, frame_paths):
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO frames (
                            mission_id, frame_index, timestamp_sec, width, height,
                            mean_luminance_before, mean_luminance_after, enhancement_applied,
                            latitude, longitude, altitude_m, heading_deg, gimbal_pitch_deg,
                            original_image_path, enhanced_image_path, annotated_image_path,
                            metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}')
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
                        ),
                    )
                for trk in tracks:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO tracks (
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
                            INSERT OR REPLACE INTO detections (
                                detection_id, mission_id, frame_index, timestamp_sec,
                                track_id, class_id, class_name, confidence,
                                x1, y1, x2, y2, latitude, longitude, altitude_m,
                                model_id, evidence_path, attributes_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}')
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
                            ),
                        )
                        searchable = (
                            f"mission {mission_row['name']} task {mission_row['task']} "
                            f"class {det.class_name} track {det.track_id} "
                            f"frame {det.frame_index} time {det.timestamp_sec}s model {det.model_id}"
                        )
                        conn.execute(
                            "INSERT INTO evidence_fts (detection_id, mission_id, searchable_text) VALUES (?, ?, ?)",
                            (det.detection_id, mission_id, searchable),
                        )
        finally:
            conn.close()

    # --- Matrix Runner (Multi-Enhancer × Multi-Detector concurrently!) ---

    def run_pipeline_matrix(
        self,
        *,
        source_path: Path,
        name: str,
        task_id: str,
        enhancer_ids: list[str],
        detector_model_ids: list[str | None] | None = None,
        sample_fps: float | None = None,
        max_frames: int = 30,
        confidence_threshold: float | None = None,
        telemetry_text: str | None = None,
        telemetry_filename: str = "telemetry.json",
        camera_id: str | None = None,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Ingest once, then launch independent enhancement producers & detection consumers concurrently."""
        selected_enhancers = enhancer_ids or ["passthrough", "retinex_tapetum"]
        # Validate enhancers and detectors up front before ingesting
        for eid in selected_enhancers:
            self.enhancer_registry.get_entry(eid)
        detectors: list[str | None] = detector_model_ids or [None]
        for mid in detectors:
            self.detection_service.resolve_model(task_id, model_id=mid)

        ingested = self.ingest_mission(
            source_path=source_path,
            name=name,
            task_id=task_id,
            sample_fps=sample_fps,
            max_frames=max_frames,
            telemetry_text=telemetry_text,
            telemetry_filename=telemetry_filename,
            camera_id=camera_id,
            detector_model_id=detectors[0],
        )
        mission_id = ingested["mission_id"]

        # Choose the primary enhanced run for KnowledgeStore sync (prefer non-passthrough if available)
        primary_enhancer = next(
            (e for e in selected_enhancers if e != "passthrough"),
            selected_enhancers[0],
        )

        enhancement_runs: list[dict[str, Any]] = []
        detection_runs: list[dict[str, Any]] = []
        all_run_ids: list[str] = []

        for eid in selected_enhancers:
            er = self.start_enhancement_run(mission_id=mission_id, enhancer_id=eid)
            enhancement_runs.append(er)
            all_run_ids.append(er["enhancement_run_id"])

            for d_idx, mid in enumerate(detectors):
                should_sync = (eid == primary_enhancer) and (d_idx == 0)
                dr = self.start_detection_run(
                    mission_id=mission_id,
                    enhancement_run_id=er["enhancement_run_id"],
                    task_id=task_id,
                    detector_model_id=mid,
                    confidence_threshold=confidence_threshold,
                    sync_to_knowledge=should_sync,
                )
                detection_runs.append(dr)
                all_run_ids.append(dr["detection_run_id"])

        if wait:
            self.wait_for_runs(all_run_ids)
            enhancement_runs = self.pool_store.list_enhancement_runs(mission_id)
            detection_runs = self.pool_store.list_detection_runs(mission_id)

        return {
            **ingested,
            "enhancement_runs": enhancement_runs,
            "detection_runs": detection_runs,
        }

    def wait_for_runs(self, run_ids: list[str], timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        for rid in run_ids:
            fut = self._futures.get(rid)
            if fut is not None:
                remaining = max(0.1, deadline - time.monotonic())
                fut.result(timeout=remaining)

    def wait_for_mission(self, mission_id: str, timeout: float = 60.0) -> None:
        status = self.pool_store.get_pool_status(mission_id)
        run_ids = [r["enhancement_run_id"] for r in status["enhancement_runs"]] + [
            r["detection_run_id"] for r in status["detection_runs"]
        ]
        self.wait_for_runs(run_ids, timeout=timeout)
