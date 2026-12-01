"""Standalone FastAPI microservice for Task-Specific Object Detection."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from services.common.config import Settings
from services.common.contracts import Detection, ModelEntry
from services.common.media import decode_image_base64
from services.common.registry import ModelRegistry, ModelRegistryError
from services.detection.service import DetectionService

settings = Settings.from_env()
settings.ensure_directories()
registry = ModelRegistry(settings.registry_dir, settings.model_cache_dir)
detection_service = DetectionService(registry=registry, allow_download=not settings.offline_mode)

app = FastAPI(title="Tapetum Sentinel Detection Service", version="0.2.0")


class DetectRequest(BaseModel):
    image_base64: str
    task_id: str
    model_id: str | None = None
    frame_index: int = 0
    timestamp_sec: float = 0.0
    confidence_threshold: float = 0.25


class DetectResponse(BaseModel):
    model: ModelEntry
    detections: list[Detection]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "detection"}


@app.get("/models", response_model=list[ModelEntry])
def list_models() -> list[ModelEntry]:
    return registry.list_models()


@app.post("/detect", response_model=DetectResponse)
def detect_endpoint(request: DetectRequest) -> DetectResponse:
    try:
        image = decode_image_base64(request.image_base64)
        model, detections = detection_service.detect_frame(
            image=image,
            task_id=request.task_id,
            model_id=request.model_id,
            frame_index=request.frame_index,
            timestamp_sec=request.timestamp_sec,
            confidence_threshold=request.confidence_threshold,
        )
        return DetectResponse(model=model, detections=detections)
    except ModelRegistryError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
