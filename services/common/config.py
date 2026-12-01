"""Runtime configuration for Tapetum Sentinel services and API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    env: str
    data_dir: Path
    model_cache_dir: Path
    registry_dir: Path
    db_path: Path
    enhancement_service_url: str | None
    detection_service_url: str | None
    tracking_service_url: str | None
    knowledge_service_url: str | None
    local_llm_service_url: str | None
    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: float
    default_sample_fps: float
    default_confidence_threshold: float
    offline_mode: bool

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(os.getenv("TAPETUM_DATA_DIR", str(REPO_ROOT / "data"))).resolve()
        model_cache_dir = Path(
            os.getenv("TAPETUM_MODEL_CACHE_DIR", str(REPO_ROOT / "models"))
        ).resolve()
        registry_dir = Path(
            os.getenv("TAPETUM_REGISTRY_DIR", str(REPO_ROOT / "model-registry"))
        ).resolve()
        db_path = Path(
            os.getenv("TAPETUM_DB_PATH", str(data_dir / "tapetum.db"))
        ).resolve()

        def _opt_url(name: str) -> str | None:
            value = os.getenv(name, "").strip()
            return value.rstrip("/") if value else None

        return cls(
            env=os.getenv("TAPETUM_ENV", "development"),
            data_dir=data_dir,
            model_cache_dir=model_cache_dir,
            registry_dir=registry_dir,
            db_path=db_path,
            enhancement_service_url=_opt_url("ENHANCEMENT_SERVICE_URL"),
            detection_service_url=_opt_url("DETECTION_SERVICE_URL"),
            tracking_service_url=_opt_url("TRACKING_SERVICE_URL"),
            knowledge_service_url=_opt_url("KNOWLEDGE_SERVICE_URL"),
            local_llm_service_url=_opt_url("LOCAL_LLM_SERVICE_URL"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            ollama_timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "15")),
            default_sample_fps=float(os.getenv("DEFAULT_SAMPLE_FPS", "1.0")),
            default_confidence_threshold=float(os.getenv("DEFAULT_CONFIDENCE_THRESHOLD", "0.25")),
            offline_mode=os.getenv("OFFLINE_MODE", "true").lower() in {"1", "true", "yes"},
        )

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "evidence").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "uploads").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "exports").mkdir(parents=True, exist_ok=True)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
