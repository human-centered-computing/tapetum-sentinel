"""Tapetum Sentinel FastAPI application wiring pluggable enhancers, detectors, Result Pool, QA & feedback."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from apps.api.pipeline import MissionPipeline
from feedback.annotation.collector import FeedbackCollector
from feedback.dataset_export import DatasetExporter, DatasetExportError
from feedback.validation.validator import FeedbackValidationError, HumanReviewService
from services.common.config import REPO_ROOT, Settings
from services.common.contracts import (
    AnswerResponse,
    DatasetExportRequest,
    DatasetExportSummary,
    EnhancementConfig,
    EvidenceCitation,
    FeedbackRecord,
    FeedbackReviewRequest,
    FeedbackSubmission,
    MissionSummary,
    ModelEntry,
    QuestionRequest,
    TaskEntry,
    TrackSummary,
)
from services.common.registry import ModelRegistry, ModelRegistryError
from services.detection.service import DetectionService
from services.enhancement.registry import EnhancerEntry, EnhancerRegistry, EnhancerRegistryError
from services.enhancement.service import EnhancementService
from services.knowledge.store import KnowledgeStore
from services.local_llm import LocalLLMRAGService, OllamaClient
from services.pool.coordinator import PoolCoordinator
from services.pool.store import ResultPoolStore
from services.tracking.service import TrackingService


class ActivateModelRequest(BaseModel):
    model_id: str
    approved_by: str = "local-operator"
    notes: str = ""


class RollbackModelRequest(BaseModel):
    approved_by: str = "local-operator"


class TriggerEnhancementRequest(BaseModel):
    enhancer_id: str
    params: dict[str, Any] = Field(default_factory=dict)
    auto_detect_task: str | None = None
    detector_model_id: str | None = None
    confidence_threshold: float | None = None
    wait: bool = False


class TriggerDetectionRequest(BaseModel):
    enhancement_run_id: str
    task: str
    detector_model_id: str | None = None
    confidence_threshold: float | None = None
    wait: bool = False


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    cfg.ensure_directories()

    registry = ModelRegistry(cfg.registry_dir, cfg.model_cache_dir)
    enhancer_registry = EnhancerRegistry(cfg.registry_dir)
    store = KnowledgeStore(cfg.db_path)
    pool_store = ResultPoolStore(cfg.db_path)
    enhancement_service = EnhancementService(remote_url=cfg.enhancement_service_url)
    detection_service = DetectionService(
        registry=registry,
        remote_url=cfg.detection_service_url,
        allow_download=not cfg.offline_mode,
    )
    tracking_service = TrackingService()
    ollama = OllamaClient(
        base_url=cfg.ollama_base_url,
        model=cfg.ollama_model,
        timeout_seconds=cfg.ollama_timeout_seconds,
    )
    rag_service = LocalLLMRAGService(store=store, ollama_client=ollama)
    pipeline = MissionPipeline(
        settings=cfg,
        registry=registry,
        enhancement_service=enhancement_service,
        detection_service=detection_service,
        tracking_service=tracking_service,
        knowledge_store=store,
    )
    pool_coordinator = PoolCoordinator(
        settings=cfg,
        pool_store=pool_store,
        knowledge_store=store,
        enhancer_registry=enhancer_registry,
        model_registry=registry,
        detection_service=detection_service,
    )
    feedback_collector = FeedbackCollector(cfg.db_path, store=store, registry=registry)
    human_review = HumanReviewService(cfg.db_path)
    dataset_exporter = DatasetExporter(
        db_path=cfg.db_path,
        export_root=cfg.data_dir / "exports",
        registry=registry,
    )

    application = FastAPI(
        title="Tapetum Sentinel API",
        version="0.3.0",
        description=(
            "Local-first, offline-capable, model-agnostic video intelligence API with decoupled "
            "Producer-Consumer Enhancement & Detection Result Pools."
        ),
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose initialized components on app.state for inspection and testing
    application.state.settings = cfg
    application.state.registry = registry
    application.state.enhancer_registry = enhancer_registry
    application.state.store = store
    application.state.pool_store = pool_store
    application.state.pool_coordinator = pool_coordinator
    application.state.detection_service = detection_service
    application.state.pipeline = pipeline
    application.state.rag = rag_service
    application.state.feedback_collector = feedback_collector
    application.state.human_review = human_review
    application.state.dataset_exporter = dataset_exporter

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/api/v1/system/status")
    def system_status() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.3.0",
            "offline_mode": cfg.offline_mode,
            "tasks_available": len(registry.list_tasks()),
            "models_registered": len(registry.list_models()),
            "enhancers_registered": len(enhancer_registry.list_enhancers()),
            "missions_stored": len(store.list_missions(limit=1000)),
            "ollama_base_url": cfg.ollama_base_url,
            "ollama_reachable": ollama.is_available(),
        }

    # --- Pluggable Enhancer & Model Registry Endpoints ---

    @application.get("/api/v1/enhancers", response_model=list[EnhancerEntry])
    def list_enhancers() -> list[EnhancerEntry]:
        return enhancer_registry.list_enhancers()

    @application.post("/api/v1/enhancers/register", response_model=EnhancerEntry)
    def register_enhancer(entry: EnhancerEntry) -> EnhancerEntry:
        try:
            return enhancer_registry.register_entry(entry)
        except EnhancerRegistryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/api/v1/tasks", response_model=list[TaskEntry])
    def list_tasks() -> list[TaskEntry]:
        return registry.list_tasks()

    @application.get("/api/v1/models", response_model=list[ModelEntry])
    def list_models(task: str | None = None) -> list[ModelEntry]:
        return registry.list_models(task_id=task)

    @application.post("/api/v1/models/register", response_model=ModelEntry)
    def register_model(model: ModelEntry) -> ModelEntry:
        return registry.register_local_candidate(model)

    @application.post("/api/v1/models/{task_id}/activate", response_model=TaskEntry)
    def activate_model(task_id: str, request: ActivateModelRequest) -> TaskEntry:
        try:
            current = registry.get_task(task_id)
            previous = current.active_model
            updated = registry.activate_model(
                task_id=task_id,
                model_id=request.model_id,
                approved_by=request.approved_by,
                notes=request.notes,
            )
            store.record_model_promotion(
                task=task_id,
                previous_model_id=previous,
                new_model_id=request.model_id,
                action="activate",
                approved_by=request.approved_by,
                notes=request.notes,
            )
            return updated
        except ModelRegistryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/v1/models/{task_id}/rollback", response_model=TaskEntry)
    def rollback_model(task_id: str, request: RollbackModelRequest) -> TaskEntry:
        try:
            current = registry.get_task(task_id)
            previous = current.active_model
            updated = registry.rollback_task(task_id=task_id, approved_by=request.approved_by)
            store.record_model_promotion(
                task=task_id,
                previous_model_id=previous,
                new_model_id=updated.active_model,
                action="rollback",
                approved_by=request.approved_by,
                notes="Operator rollback",
            )
            return updated
        except ModelRegistryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Decoupled Producer-Consumer Result Pool Endpoints ---

    @application.post("/api/v1/pool/missions")
    async def create_pool_mission(
        media: UploadFile = File(...),
        task: str = Form("general_drone"),
        name: str = Form(""),
        enhancer_ids: str = Form("passthrough,retinex_tapetum,clahe_local_contrast,zero_dce_curve"),
        detector_model_ids: str = Form(""),
        sample_fps: float = Form(1.0),
        max_frames: int = Form(30),
        confidence_threshold: float = Form(0.25),
        camera_id: str | None = Form(None),
        wait: bool = Form(False),
        telemetry: UploadFile | None = File(None),
    ) -> dict[str, Any]:
        """Ingest media into Stage 1 Frame Pool and launch independent Enhancer & Detector workers."""
        filename = Path(media.filename or "upload.png").name
        safe_name = f"{uuid.uuid4().hex[:8]}_{filename}"
        upload_path = cfg.data_dir / "uploads" / safe_name
        raw_bytes = await media.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded media file is empty.")
        upload_path.write_bytes(raw_bytes)

        telemetry_text: str | None = None
        telemetry_filename = "telemetry.json"
        if telemetry is not None:
            t_bytes = await telemetry.read()
            if t_bytes:
                telemetry_text = t_bytes.decode("utf-8", errors="replace")
                telemetry_filename = telemetry.filename or "telemetry.json"

        parsed_enhancers = [e.strip() for e in enhancer_ids.split(",") if e.strip()]
        parsed_detectors: list[str | None] | None = (
            [d.strip() for d in detector_model_ids.split(",") if d.strip()]
            if detector_model_ids.strip()
            else None
        )
        mission_name = name.strip() or Path(filename).stem

        try:
            return pool_coordinator.run_pipeline_matrix(
                source_path=upload_path,
                name=mission_name,
                task_id=task,
                enhancer_ids=parsed_enhancers,
                detector_model_ids=parsed_detectors,
                sample_fps=sample_fps,
                max_frames=max_frames,
                confidence_threshold=confidence_threshold,
                telemetry_text=telemetry_text,
                telemetry_filename=telemetry_filename,
                camera_id=camera_id,
                wait=wait,
            )
        except (EnhancerRegistryError, ModelRegistryError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/v1/pool/missions/{mission_id}/enhancements")
    def trigger_pool_enhancement(
        mission_id: str, request: TriggerEnhancementRequest
    ) -> dict[str, Any]:
        """Independently run ANY enhancement model on an existing mission's Frame Pool."""
        try:
            enh_run = pool_coordinator.start_enhancement_run(
                mission_id=mission_id,
                enhancer_id=request.enhancer_id,
                params=request.params,
            )
            run_ids = [enh_run["enhancement_run_id"]]
            det_run = None
            if request.auto_detect_task:
                det_run = pool_coordinator.start_detection_run(
                    mission_id=mission_id,
                    enhancement_run_id=enh_run["enhancement_run_id"],
                    task_id=request.auto_detect_task,
                    detector_model_id=request.detector_model_id,
                    confidence_threshold=request.confidence_threshold,
                )
                run_ids.append(det_run["detection_run_id"])
            if request.wait:
                pool_coordinator.wait_for_runs(run_ids)
                enh_run = pool_store.get_enhancement_run(enh_run["enhancement_run_id"]) or enh_run
                if det_run is not None:
                    det_run = pool_store.get_detection_run(det_run["detection_run_id"]) or det_run
            return {"enhancement_run": enh_run, "detection_run": det_run}
        except (EnhancerRegistryError, ModelRegistryError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/v1/pool/missions/{mission_id}/detections")
    def trigger_pool_detection(
        mission_id: str, request: TriggerDetectionRequest
    ) -> dict[str, Any]:
        """Independently run ANY detection model consuming from an existing enhancement result pool."""
        try:
            det_run = pool_coordinator.start_detection_run(
                mission_id=mission_id,
                enhancement_run_id=request.enhancement_run_id,
                task_id=request.task,
                detector_model_id=request.detector_model_id,
                confidence_threshold=request.confidence_threshold,
            )
            if request.wait:
                pool_coordinator.wait_for_runs([det_run["detection_run_id"]])
                det_run = pool_store.get_detection_run(det_run["detection_run_id"]) or det_run
            return det_run
        except (ModelRegistryError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/api/v1/pool/missions/{mission_id}/status")
    def get_pool_status(
        mission_id: str, event_limit: int = Query(40, ge=1, le=200)
    ) -> dict[str, Any]:
        if store.get_mission(mission_id) is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")
        return pool_store.get_pool_status(mission_id, event_limit=event_limit)

    @application.get("/api/v1/pool/missions/{mission_id}/compare")
    def compare_pool_enhancements(
        mission_id: str, frame_index: int = Query(0, ge=0)
    ) -> dict[str, Any]:
        if store.get_mission(mission_id) is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")
        return pool_store.build_comparison(mission_id, frame_index=frame_index)

    @application.get("/api/v1/pool/missions/{mission_id}/frames/{frame_index}/raw")
    def get_pool_raw_frame(mission_id: str, frame_index: int) -> FileResponse:
        frames = pool_store.get_pool_frames(mission_id)
        match = next((f for f in frames if int(f["frame_index"]) == frame_index), None)
        if match is None or not Path(match["raw_image_path"]).exists():
            raise HTTPException(status_code=404, detail="Raw pool frame not found.")
        return FileResponse(match["raw_image_path"], media_type="image/png")

    @application.get("/api/v1/pool/items/{item_id}/image")
    def get_pool_enhanced_image(item_id: str) -> FileResponse:
        item = pool_store.get_enhanced_item(item_id)
        if item is None or not Path(item["image_path"]).exists():
            raise HTTPException(status_code=404, detail="Enhanced pool item image not found.")
        return FileResponse(item["image_path"], media_type="image/png")

    @application.get("/api/v1/pool/detections/{detection_run_id}/frames/{frame_index}/image")
    def get_pool_detection_image(detection_run_id: str, frame_index: int) -> FileResponse:
        img_path = pool_store.get_detection_frame_image_path(detection_run_id, frame_index)
        if not img_path or not Path(img_path).exists():
            raise HTTPException(status_code=404, detail="Annotated detection image not found.")
        return FileResponse(img_path, media_type="image/png")

    # --- Mission Analysis & Evidence Endpoints (Synchronous Single-Pass API) ---

    @application.post("/api/v1/missions", response_model=MissionSummary)
    async def create_mission(
        media: UploadFile = File(...),
        task: str = Form("general_drone"),
        name: str = Form(""),
        sample_fps: float = Form(1.0),
        max_frames: int = Form(30),
        confidence_threshold: float = Form(0.25),
        enhance: bool = Form(True),
        force_enhance: bool = Form(False),
        camera_id: str | None = Form(None),
        telemetry: UploadFile | None = File(None),
    ) -> MissionSummary:
        filename = Path(media.filename or "upload.png").name
        safe_name = f"{uuid.uuid4().hex[:8]}_{filename}"
        upload_path = cfg.data_dir / "uploads" / safe_name
        raw_bytes = await media.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded media file is empty.")
        upload_path.write_bytes(raw_bytes)

        telemetry_text: str | None = None
        telemetry_filename = "telemetry.json"
        if telemetry is not None:
            t_bytes = await telemetry.read()
            if t_bytes:
                telemetry_text = t_bytes.decode("utf-8", errors="replace")
                telemetry_filename = telemetry.filename or "telemetry.json"

        mission_name = name.strip() or Path(filename).stem
        try:
            return pipeline.analyze_media(
                source_path=upload_path,
                name=mission_name,
                task_id=task,
                sample_fps=sample_fps,
                max_frames=max_frames,
                confidence_threshold=confidence_threshold,
                enhancement_config=EnhancementConfig(enabled=enhance, force=force_enhance),
                telemetry_text=telemetry_text,
                telemetry_filename=telemetry_filename,
                camera_id=camera_id,
            )
        except ModelRegistryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.get("/api/v1/missions", response_model=list[MissionSummary])
    def list_missions(limit: int = Query(50, ge=1, le=200)) -> list[MissionSummary]:
        return store.list_missions(limit=limit)

    @application.get("/api/v1/missions/{mission_id}")
    def get_mission_detail(mission_id: str) -> dict[str, Any]:
        analytics = store.get_mission_analytics(mission_id)
        if not analytics:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")
        return analytics

    @application.get("/api/v1/missions/{mission_id}/frames")
    def get_mission_frames(mission_id: str) -> list[dict[str, Any]]:
        if store.get_mission(mission_id) is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")
        return store.get_mission_frames(mission_id)

    @application.get("/api/v1/missions/{mission_id}/frames/{frame_index}/image")
    def get_frame_image(
        mission_id: str,
        frame_index: int,
        variant: str = Query("annotated", pattern="^(original|enhanced|annotated)$"),
    ) -> FileResponse:
        frame = store.get_frame(mission_id, frame_index)
        if frame is None:
            raise HTTPException(status_code=404, detail="Frame not found.")
        key = f"{variant}_image_path"
        img_path = frame.get(key)
        if not img_path or not Path(img_path).exists():
            raise HTTPException(status_code=404, detail=f"Image variant '{variant}' unavailable.")
        return FileResponse(img_path, media_type="image/png")

    @application.get("/api/v1/missions/{mission_id}/detections", response_model=list[EvidenceCitation])
    def get_mission_detections(
        mission_id: str,
        class_name: str | None = None,
        track_id: int | None = None,
        min_confidence: float | None = None,
        limit: int = Query(200, ge=1, le=1000),
    ) -> list[EvidenceCitation]:
        return store.query_detections(
            mission_id=mission_id,
            class_name=class_name,
            track_id=track_id,
            min_confidence=min_confidence,
            limit=limit,
        )

    @application.get("/api/v1/missions/{mission_id}/tracks", response_model=list[TrackSummary])
    def get_mission_tracks(
        mission_id: str, primary_class: str | None = None
    ) -> list[TrackSummary]:
        return store.get_tracks(mission_id, primary_class=primary_class)

    # --- Local LLM / RAG Question Answering ---

    @application.post("/api/v1/qa/ask", response_model=AnswerResponse)
    def ask_question(request: QuestionRequest) -> AnswerResponse:
        return rag_service.answer(request)

    # --- Validated Feedback Loop ---

    @application.post("/api/v1/feedback", response_model=FeedbackRecord)
    def submit_feedback(submission: FeedbackSubmission) -> FeedbackRecord:
        try:
            return feedback_collector.submit(submission)
        except FeedbackValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/api/v1/feedback", response_model=list[FeedbackRecord])
    def list_feedback(
        mission_id: str | None = None,
        task: str | None = None,
        status: str | None = None,
        limit: int = Query(100, ge=1, le=500),
    ) -> list[FeedbackRecord]:
        return feedback_collector.list_feedback(
            mission_id=mission_id, task=task, status=status, limit=limit
        )

    @application.post("/api/v1/feedback/{feedback_id}/review", response_model=FeedbackRecord)
    def review_feedback(feedback_id: str, request: FeedbackReviewRequest) -> FeedbackRecord:
        try:
            return human_review.review(feedback_id, request)
        except FeedbackValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/v1/feedback/export", response_model=DatasetExportSummary)
    def export_feedback_dataset(request: DatasetExportRequest) -> DatasetExportSummary:
        try:
            return dataset_exporter.export(request)
        except (DatasetExportError, ModelRegistryError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Local Desktop / Operator Workbench UI ---

    desktop_dir = REPO_ROOT / "apps" / "desktop"
    if (desktop_dir / "index.html").exists():
        application.mount("/ui", StaticFiles(directory=str(desktop_dir), html=True), name="desktop-ui")

        @application.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False)
        def serve_workbench() -> HTMLResponse:
            return HTMLResponse((desktop_dir / "index.html").read_text(encoding="utf-8"))

    return application


app = create_app()
