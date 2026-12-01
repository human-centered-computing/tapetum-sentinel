"""Standalone FastAPI microservice for Model-Agnostic Image Enhancement."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.common.config import Settings
from services.common.contracts import EnhancementConfig, EnhancementMetrics
from services.common.media import decode_image_base64, encode_image_base64
from services.enhancement.registry import EnhancerEntry, EnhancerRegistry, EnhancerRegistryError
from services.enhancement.retinex import enhance_retinex_tapetum

settings = Settings.from_env()
enhancer_registry = EnhancerRegistry(settings.registry_dir)

app = FastAPI(title="Tapetum Sentinel Enhancement Service", version="0.3.0")


class EnhanceRequest(BaseModel):
    image_base64: str
    enhancer_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    config: EnhancementConfig = EnhancementConfig()


class EnhanceResponse(BaseModel):
    enhancer_id: str
    image_base64: str
    metrics: EnhancementMetrics


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "enhancement",
        "enhancers_registered": len(enhancer_registry.list_enhancers()),
    }


@app.get("/enhancers", response_model=list[EnhancerEntry])
def list_enhancers() -> list[EnhancerEntry]:
    return enhancer_registry.list_enhancers()


@app.post("/enhance", response_model=EnhanceResponse)
def enhance_endpoint(request: EnhanceRequest) -> EnhanceResponse:
    image = decode_image_base64(request.image_base64)
    if request.enhancer_id:
        try:
            plugin = enhancer_registry.get_plugin(request.enhancer_id)
        except EnhancerRegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        result = plugin.enhance(image, request.params)
        return EnhanceResponse(
            enhancer_id=request.enhancer_id,
            image_base64=encode_image_base64(result.image),
            metrics=EnhancementMetrics(
                applied=result.applied,
                mean_luminance_before=result.mean_luminance_before,
                mean_luminance_after=result.mean_luminance_after,
                contrast_before=result.contrast_before,
                contrast_after=result.contrast_after,
                processing_ms=result.processing_ms,
            ),
        )

    enhanced, metrics = enhance_retinex_tapetum(image, request.config)
    return EnhanceResponse(
        enhancer_id="retinex_tapetum",
        image_base64=encode_image_base64(enhanced),
        metrics=metrics,
    )
