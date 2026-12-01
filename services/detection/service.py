"""Model-independent DetectionService supporting task resolution OR explicit model selection."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import httpx
import numpy as np

from services.common.contracts import Detection, ModelEntry
from services.common.media import decode_image_base64, encode_image_base64
from services.common.registry import ModelRegistry
from services.detection.backends import (
    CallableDetectorBackend,
    DetectorBackend,
    HTTPDetectorBackend,
    OfflineSaliencyDetectorBackend,
    UltralyticsYOLOBackend,
)


class DetectionService:
    """Resolves ANY registered detection model (by task or explicit model_id) and runs inference."""

    def __init__(
        self,
        registry: ModelRegistry,
        remote_url: str | None = None,
        allow_download: bool = False,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.registry = registry
        self.remote_url = remote_url.rstrip("/") if remote_url else None
        self.allow_download = allow_download
        self.timeout_seconds = timeout_seconds
        self._backend_cache: dict[str, DetectorBackend] = {}
        self._custom_backends: dict[str, DetectorBackend] = {}
        self._fallback_backend = OfflineSaliencyDetectorBackend()

    def register_custom_backend(self, model_id: str, backend: DetectorBackend) -> None:
        """Bind any custom DetectorBackend implementation directly to a registered model_id."""
        self._custom_backends[model_id] = backend

    def register_callable_detector(
        self,
        model: ModelEntry,
        fn: Callable[[np.ndarray, ModelEntry, int, float, float], list[Detection]],
    ) -> ModelEntry:
        """Register a custom Python detector model and function at runtime."""
        self.registry.register_local_candidate(model)
        self._custom_backends[model.model_id] = CallableDetectorBackend(fn)
        return model

    def get_backend_name(self, model: ModelEntry) -> str:
        return self._get_backend(model).backend_name

    def _get_backend(self, model: ModelEntry) -> DetectorBackend:
        if model.model_id in self._custom_backends:
            return self._custom_backends[model.model_id]

        cache_key = f"{model.model_id}@{model.revision}"
        if cache_key in self._backend_cache:
            return self._backend_cache[cache_key]

        if model.provider == "http" or model.endpoint_url:
            if model.endpoint_url:
                backend: DetectorBackend = HTTPDetectorBackend(
                    model.endpoint_url, timeout_seconds=self.timeout_seconds
                )
                self._backend_cache[cache_key] = backend
                return backend

        checkpoint_path: Path | None = None
        if model.local_checkpoint_path:
            candidate = Path(model.local_checkpoint_path)
            if candidate.exists():
                checkpoint_path = candidate
        if checkpoint_path is None:
            checkpoint_path = self.registry.resolve_local_checkpoint(
                model,
                allow_download=self.allow_download,
            )

        if checkpoint_path is not None and model.framework == "ultralytics":
            try:
                backend = UltralyticsYOLOBackend(checkpoint_path)
                self._backend_cache[cache_key] = backend
                return backend
            except Exception:
                pass

        return self._fallback_backend

    def resolve_model(self, task_id: str, model_id: str | None = None) -> ModelEntry:
        if model_id:
            return self.registry.get_model(model_id)
        return self.registry.resolve_task(task_id)

    def detect_frame(
        self,
        image: np.ndarray,
        task_id: str,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        confidence_threshold: float = 0.25,
        model_id: str | None = None,
    ) -> tuple[ModelEntry, list[Detection]]:
        model = self.resolve_model(task_id, model_id=model_id)

        if self.remote_url and model.model_id not in self._custom_backends:
            try:
                response = httpx.post(
                    f"{self.remote_url}/detect",
                    json={
                        "image_base64": encode_image_base64(image),
                        "task_id": task_id,
                        "model_id": model_id,
                        "frame_index": frame_index,
                        "timestamp_sec": timestamp_sec,
                        "confidence_threshold": confidence_threshold,
                    },
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                resolved_model = ModelEntry.model_validate(payload["model"])
                detections = [Detection.model_validate(item) for item in payload["detections"]]
                return (resolved_model, detections)
            except Exception:
                pass

        backend = self._get_backend(model)
        detections = backend.predict(
            image=image,
            model=model,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            confidence_threshold=confidence_threshold,
        )
        return (model, detections)
