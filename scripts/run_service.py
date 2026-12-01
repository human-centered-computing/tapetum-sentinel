"""Entrypoint launching any Tapetum Sentinel microservice selected by SERVICE_NAME."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SERVICE_MAP: dict[str, tuple[str, int]] = {
    "enhancement": ("services.enhancement.app:app", 8001),
    "detection": ("services.detection.app:app", 8002),
    "tracking": ("services.tracking.app:app", 8003),
    "knowledge": ("services.knowledge.app:app", 8004),
    "local-llm": ("services/local-llm/app.py", 8005),
}


def load_service_app(service_name: str):
    if service_name not in SERVICE_MAP:
        raise ValueError(
            f"Unknown SERVICE_NAME '{service_name}'. Expected one of: {sorted(SERVICE_MAP)}"
        )
    target, default_port = SERVICE_MAP[service_name]
    port = int(os.getenv("SERVICE_PORT", str(default_port)))
    if target.endswith(".py"):
        file_path = REPO_ROOT / target
        spec = importlib.util.spec_from_file_location("tapetum_local_llm_app", str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load {file_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return (mod.app, port)
    return (target, port)


def main() -> None:
    service_name = os.getenv("SERVICE_NAME", "enhancement").strip()
    host = os.getenv("SERVICE_HOST", "0.0.0.0")
    app_target, port = load_service_app(service_name)
    print(f"Starting Tapetum Sentinel service '{service_name}' on {host}:{port}", flush=True)
    uvicorn.run(app_target, host=host, port=port)


if __name__ == "__main__":
    main()
