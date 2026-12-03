"""Standalone FastAPI microservice for Knowledge & Evidence Querying."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from services.common.config import Settings
from services.common.contracts import EvidenceCitation, MissionSummary, TrackSummary
from services.knowledge.store import KnowledgeStore

settings = Settings.from_env()
settings.ensure_directories()
store = KnowledgeStore(settings.db_path)

app = FastAPI(title="Tapetum Sentinel Knowledge Service", version="0.2.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "knowledge"}


@app.get("/missions", response_model=list[MissionSummary])
def list_missions() -> list[MissionSummary]:
    return store.list_missions()


@app.get("/missions/{mission_id}/analytics")
def mission_analytics(mission_id: str) -> dict[str, Any]:
    analytics = store.get_mission_analytics(mission_id)
    if not analytics:
        raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found")
    return analytics


@app.get("/missions/{mission_id}/tracks", response_model=list[TrackSummary])
def mission_tracks(mission_id: str, primary_class: str | None = None) -> list[TrackSummary]:
    return store.get_tracks(mission_id, primary_class=primary_class)


@app.get("/evidence/search", response_model=list[EvidenceCitation])
def search_evidence(
    q: str,
    mission_id: str | None = None,
    limit: int = 12,
) -> list[EvidenceCitation]:
    return store.search_evidence(q, mission_id=mission_id, limit=limit)
