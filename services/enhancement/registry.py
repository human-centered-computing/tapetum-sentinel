"""Declarative & runtime-extensible EnhancerRegistry resolving ANY image enhancement model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml
from pydantic import BaseModel, Field

from services.enhancement.plugins import (
    AdaptiveCLAHEEnhancer,
    CallableEnhancerPlugin,
    EnhancerPlugin,
    HTTPEnhancerPlugin,
    MultiExposureHDRFusionEnhancer,
    ONNXEnhancerPlugin,
    PassthroughEnhancer,
    RetinexTapetumEnhancer,
    ZeroDCECurveEnhancer,
)


class EnhancerEntry(BaseModel):
    enhancer_id: str
    display_name: str
    description: str = ""
    provider: str = "builtin"  # builtin | http | onnx | custom
    algorithm: str | None = None
    endpoint_url: str | None = None
    checkpoint_path: str | None = None
    status: str = "active"
    default_params: dict[str, Any] = Field(default_factory=dict)


class EnhancerRegistryError(ValueError):
    """Raised when an enhancement model cannot be resolved or instantiated."""


class EnhancerRegistry:
    """Loads enhancement models from `model-registry/enhancers.yaml` and supports dynamic registration."""

    def __init__(self, registry_dir: Path) -> None:
        self.registry_dir = Path(registry_dir)
        self._entries: dict[str, EnhancerEntry] = {}
        self._plugins: dict[str, EnhancerPlugin] = {}
        self.reload()

    def reload(self) -> None:
        self._entries = {}
        self._plugins = {}
        yaml_path = self.registry_dir / "enhancers.yaml"
        if yaml_path.exists():
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            for enh_id, spec in (raw.get("enhancers") or {}).items():
                entry = EnhancerEntry(
                    enhancer_id=enh_id,
                    display_name=spec.get("display_name", enh_id),
                    description=spec.get("description", ""),
                    provider=spec.get("provider", "builtin"),
                    algorithm=spec.get("algorithm"),
                    endpoint_url=spec.get("endpoint_url"),
                    checkpoint_path=spec.get("checkpoint_path"),
                    status=spec.get("status", "active"),
                    default_params=dict(spec.get("default_params") or {}),
                )
                self.register_entry(entry)
        else:
            # Sensible built-in defaults even if enhancers.yaml is absent
            for entry in (
                EnhancerEntry(enhancer_id="passthrough", display_name="Original (No Enhancement)", algorithm="passthrough"),
                EnhancerEntry(enhancer_id="retinex_tapetum", display_name="Retinex Tapetum", algorithm="retinex_tapetum"),
            ):
                self.register_entry(entry)

    def register_entry(self, entry: EnhancerEntry) -> EnhancerEntry:
        """Register an enhancement model from metadata (builtin, http, or onnx)."""
        plugin = self._build_plugin(entry)
        self._entries[entry.enhancer_id] = entry
        self._plugins[entry.enhancer_id] = plugin
        return entry

    def register_callable(
        self,
        *,
        enhancer_id: str,
        display_name: str,
        fn: Callable[[np.ndarray, dict[str, Any]], np.ndarray],
        description: str = "",
        default_params: dict[str, Any] | None = None,
    ) -> EnhancerEntry:
        """Register any custom Python image enhancement function at runtime."""
        entry = EnhancerEntry(
            enhancer_id=enhancer_id,
            display_name=display_name,
            description=description,
            provider="custom",
            default_params=dict(default_params or {}),
        )
        self._entries[enhancer_id] = entry
        self._plugins[enhancer_id] = CallableEnhancerPlugin(
            enhancer_id=enhancer_id,
            display_name=display_name,
            fn=fn,
            default_params=default_params,
        )
        return entry

    def list_enhancers(self) -> list[EnhancerEntry]:
        return list(self._entries.values())

    def get_entry(self, enhancer_id: str) -> EnhancerEntry:
        if enhancer_id not in self._entries:
            raise EnhancerRegistryError(
                f"Unknown enhancer '{enhancer_id}'. Available: {sorted(self._entries)}"
            )
        return self._entries[enhancer_id]

    def get_plugin(self, enhancer_id: str) -> EnhancerPlugin:
        if enhancer_id not in self._plugins:
            raise EnhancerRegistryError(
                f"Unknown enhancer '{enhancer_id}'. Available: {sorted(self._plugins)}"
            )
        return self._plugins[enhancer_id]

    @staticmethod
    def _build_plugin(entry: EnhancerEntry) -> EnhancerPlugin:
        if entry.provider == "builtin":
            algo = entry.algorithm or entry.enhancer_id
            if algo == "passthrough":
                return PassthroughEnhancer(entry.enhancer_id, entry.display_name)
            if algo == "retinex_tapetum":
                return RetinexTapetumEnhancer(
                    entry.enhancer_id, entry.display_name, entry.default_params
                )
            if algo == "clahe_local_contrast":
                return AdaptiveCLAHEEnhancer(
                    entry.enhancer_id, entry.display_name, entry.default_params
                )
            if algo == "zero_dce_curve":
                return ZeroDCECurveEnhancer(
                    entry.enhancer_id, entry.display_name, entry.default_params
                )
            if algo == "gamma_hdr_fusion":
                return MultiExposureHDRFusionEnhancer(
                    entry.enhancer_id, entry.display_name, entry.default_params
                )
            raise EnhancerRegistryError(f"Unsupported built-in enhancement algorithm '{algo}'")

        if entry.provider == "http":
            if not entry.endpoint_url:
                raise EnhancerRegistryError(
                    f"HTTP enhancer '{entry.enhancer_id}' requires 'endpoint_url'."
                )
            return HTTPEnhancerPlugin(
                enhancer_id=entry.enhancer_id,
                display_name=entry.display_name,
                endpoint_url=entry.endpoint_url,
                default_params=entry.default_params,
            )

        if entry.provider == "onnx":
            if not entry.checkpoint_path:
                raise EnhancerRegistryError(
                    f"ONNX enhancer '{entry.enhancer_id}' requires 'checkpoint_path'."
                )
            return ONNXEnhancerPlugin(
                enhancer_id=entry.enhancer_id,
                display_name=entry.display_name,
                checkpoint_path=entry.checkpoint_path,
                default_params=entry.default_params,
            )

        raise EnhancerRegistryError(f"Unsupported enhancer provider '{entry.provider}'")
