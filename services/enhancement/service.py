"""EnhancementService supporting both in-process execution and remote microservice delegation."""

from __future__ import annotations

import httpx
import numpy as np

from services.common.contracts import EnhancementConfig, EnhancementMetrics
from services.common.media import decode_image_base64, encode_image_base64
from services.enhancement.retinex import enhance_retinex_tapetum


class EnhancementService:
    """Executes Retinex Tapetum enhancement locally or over HTTP when configured."""

    def __init__(self, remote_url: str | None = None, timeout_seconds: float = 15.0) -> None:
        self.remote_url = remote_url.rstrip("/") if remote_url else None
        self.timeout_seconds = timeout_seconds

    def enhance(
        self,
        image: np.ndarray,
        config: EnhancementConfig | None = None,
    ) -> tuple[np.ndarray, EnhancementMetrics]:
        cfg = config or EnhancementConfig()
        if self.remote_url:
            try:
                response = httpx.post(
                    f"{self.remote_url}/enhance",
                    json={
                        "image_base64": encode_image_base64(image),
                        "config": cfg.model_dump(),
                    },
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                return (
                    decode_image_base64(payload["image_base64"]),
                    EnhancementMetrics.model_validate(payload["metrics"]),
                )
            except Exception:
                # Local-first resilience: fall back to local execution if remote service is unreachable
                pass

        return enhance_retinex_tapetum(image, cfg)
