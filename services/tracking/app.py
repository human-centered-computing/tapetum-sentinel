"""Standalone FastAPI microservice for Multi-Object Tracking and Metadata Fusion."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from services.common.contracts import Detection, FrameMetadata, TrackSummary
from services.tracking.metadata_fusion import parse_telemetry_sidecar
from services.tracking.service import TrackingService

app = FastAPI(title="Tapetum Sentinel Tracking Service", version="0.2.0")
tracking_service = TrackingService()


class TrackSequenceRequest(BaseModel):
    mission_id: str
    frames: list[FrameMetadata]
    detections_per_frame: list[list[Detection]]
    telemetry_text: str | None = None
    telemetry_filename: str = "telemetry.json"


class TrackSequenceResponse(BaseModel):
    frames: list[FrameMetadata]
    detections_per_frame: list[list[Detection]]
    tracks: list[TrackSummary]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "tracking"}


@app.post("/track", response_model=TrackSequenceResponse)
def track_endpoint(request: TrackSequenceRequest) -> TrackSequenceResponse:
    telemetry = (
        parse_telemetry_sidecar(request.telemetry_text, request.telemetry_filename)
        if request.telemetry_text
        else []
    )
    frames, dets, tracks = tracking_service.track_sequence(
        mission_id=request.mission_id,
        frames_meta=request.frames,
        frame_detections=request.detections_per_frame,
        telemetry=telemetry,
    )
    return TrackSequenceResponse(frames=frames, detections_per_frame=dets, tracks=tracks)
