"""Model registry resolution, local cache verification, manual update approval, and rollback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from services.common.contracts import ModelEntry, TaskEntry, utc_now_iso

DEFAULT_TASK_CLASSES: dict[str, list[str]] = {
    "general_drone": ["person", "vehicle", "building", "water_craft", "anomaly"],
    "disaster": ["survivor", "damaged_structure", "flooded_zone", "fire_hotspot", "rescue_vehicle"],
    "agriculture": ["stressed_crop", "irrigation_leak", "livestock", "tractor", "bare_patch"],
    "security": ["person", "vehicle", "perimeter_breach", "unattended_object", "light_source"],
}


class ModelRegistryError(ValueError):
    """Raised when a task or model cannot be resolved safely."""


class ModelRegistry:
    """Resolves user-facing tasks to versioned models with rollback support and offline caching."""

    def __init__(
        self,
        registry_dir: Path,
        model_cache_dir: Path,
        state_file: Path | None = None,
    ) -> None:
        self.registry_dir = Path(registry_dir)
        self.model_cache_dir = Path(model_cache_dir)
        self.state_file = state_file or (self.model_cache_dir / "registry_state.json")
        self._tasks: dict[str, TaskEntry] = {}
        self._models: dict[str, ModelEntry] = {}
        self._state: dict[str, Any] = {"overrides": {}, "history": {}}
        self.reload()

    def reload(self) -> None:
        tasks_path = self.registry_dir / "tasks.yaml"
        models_path = self.registry_dir / "models.yaml"
        if not tasks_path.exists() or not models_path.exists():
            raise ModelRegistryError(
                f"Registry YAML files missing in {self.registry_dir} "
                "(expected tasks.yaml and models.yaml)"
            )

        raw_tasks = yaml.safe_load(tasks_path.read_text(encoding="utf-8")) or {}
        raw_models = yaml.safe_load(models_path.read_text(encoding="utf-8")) or {}

        self._models = {}
        for model_id, entry in (raw_models.get("models") or {}).items():
            task_id = entry["task"]
            classes = entry.get("classes") or DEFAULT_TASK_CLASSES.get(task_id, ["object"])
            self._models[model_id] = ModelEntry(
                model_id=model_id,
                task=task_id,
                provider=entry.get("provider", "huggingface"),
                repository=entry["repository"],
                revision=str(entry.get("revision", "main")),
                artifact=entry.get("artifact", "best.pt"),
                framework=entry.get("framework", "ultralytics"),
                status=entry.get("status", "planned"),
                classes=list(classes),
                sha256=entry.get("sha256"),
                release_notes=entry.get("release_notes", ""),
                metrics={k: float(v) for k, v in (entry.get("metrics") or {}).items()},
            )

        self._load_state()
        for model_id, entry in self._state.get("registered_models", {}).items():
            self._models[model_id] = ModelEntry.model_validate(entry)

        self._tasks = {}
        for task_id, entry in (raw_tasks.get("tasks") or {}).items():
            active_model_id = self._state.get("overrides", {}).get(task_id, entry["active_model"])
            history = self._state.get("history", {}).get(task_id, [])
            previous_model = history[-1]["previous_model"] if history else None
            resolved_model = self._models.get(active_model_id)
            self._tasks[task_id] = TaskEntry(
                task_id=task_id,
                display_name=entry["display_name"],
                description=entry.get("description", ""),
                active_model=active_model_id,
                previous_model=previous_model,
                model=resolved_model,
            )

    def _load_state(self) -> None:
        if self.state_file.exists():
            try:
                self._state = json.loads(self.state_file.read_text(encoding="utf-8"))
                self._state.setdefault("overrides", {})
                self._state.setdefault("history", {})
                self._state.setdefault("registered_models", {})
                return
            except json.JSONDecodeError:
                pass
        self._state = {"overrides": {}, "history": {}}

    def _save_state(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(
            json.dumps(self._state, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def list_tasks(self) -> list[TaskEntry]:
        return list(self._tasks.values())

    def list_models(self, task_id: str | None = None) -> list[ModelEntry]:
        models = list(self._models.values())
        if task_id is not None:
            models = [m for m in models if m.task == task_id]
        return models

    def get_task(self, task_id: str) -> TaskEntry:
        if task_id not in self._tasks:
            raise ModelRegistryError(f"Unknown task '{task_id}'. Available: {sorted(self._tasks)}")
        return self._tasks[task_id]

    def get_model(self, model_id: str) -> ModelEntry:
        if model_id not in self._models:
            raise ModelRegistryError(f"Unknown model '{model_id}'")
        return self._models[model_id]

    def resolve_task(self, task_id: str) -> ModelEntry:
        task = self.get_task(task_id)
        if task.active_model not in self._models:
            raise ModelRegistryError(
                f"Task '{task_id}' references unknown model '{task.active_model}'"
            )
        return self._models[task.active_model]

    def register_local_candidate(self, model: ModelEntry) -> ModelEntry:
        """Register a candidate model and persist its definition for restart/rollback."""
        self._state.setdefault("registered_models", {})[model.model_id] = model.model_dump(mode="json")
        self._save_state()
        self._models[model.model_id] = model
        return model

    def activate_model(
        self,
        task_id: str,
        model_id: str,
        approved_by: str = "local-operator",
        notes: str = "",
    ) -> TaskEntry:
        """Manually approve and activate a versioned model for a task, preserving rollback history."""
        task = self.get_task(task_id)
        model = self.get_model(model_id)
        if model.task != task_id:
            raise ModelRegistryError(
                f"Model '{model_id}' is built for task '{model.task}', not '{task_id}'"
            )

        previous_model_id = task.active_model
        if previous_model_id == model_id:
            return task

        self._state["overrides"][task_id] = model_id
        self._state["history"].setdefault(task_id, []).append(
            {
                "action": "activate",
                "previous_model": previous_model_id,
                "new_model": model_id,
                "approved_by": approved_by,
                "notes": notes,
                "timestamp": utc_now_iso(),
            }
        )
        self._save_state()
        self._tasks[task_id] = TaskEntry(
            task_id=task.task_id,
            display_name=task.display_name,
            description=task.description,
            active_model=model_id,
            previous_model=previous_model_id,
            model=model,
        )
        return self._tasks[task_id]

    def rollback_task(self, task_id: str, approved_by: str = "local-operator") -> TaskEntry:
        """Roll back a task to its immediately preceding approved model version."""
        task = self.get_task(task_id)
        history = self._state.get("history", {}).get(task_id, [])
        if not history:
            raise ModelRegistryError(f"No previous model available to roll back task '{task_id}'")

        last_entry = history.pop()
        previous_model_id = last_entry["previous_model"]
        self._state["overrides"][task_id] = previous_model_id
        self._save_state()

        prev_previous = history[-1]["previous_model"] if history else None
        resolved = self._models.get(previous_model_id)
        self._tasks[task_id] = TaskEntry(
            task_id=task.task_id,
            display_name=task.display_name,
            description=task.description,
            active_model=previous_model_id,
            previous_model=prev_previous,
            model=resolved,
        )
        return self._tasks[task_id]

    def local_artifact_path(self, model: ModelEntry) -> Path:
        return self.model_cache_dir / model.model_id / model.revision / model.artifact

    def resolve_local_checkpoint(
        self,
        model: ModelEntry,
        allow_download: bool = False,
    ) -> Path | None:
        """Return a verified local checkpoint path if cached (or optionally download from Hugging Face)."""
        artifact_path = self.local_artifact_path(model)
        if artifact_path.exists():
            if model.sha256:
                actual = sha256_file(artifact_path)
                if actual != model.sha256:
                    raise ModelRegistryError(
                        f"Checksum mismatch for {artifact_path}: expected {model.sha256}, got {actual}"
                    )
            return artifact_path

        if not allow_download or model.provider != "huggingface":
            return None
        if model.repository.startswith("REPLACE_WITH_ORG/"):
            return None

        try:
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        except ImportError:
            return None

        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        downloaded = Path(
            hf_hub_download(
                repo_id=model.repository,
                filename=model.artifact,
                revision=model.revision,
                local_dir=str(artifact_path.parent),
            )
        )
        if model.sha256:
            actual = sha256_file(downloaded)
            if actual != model.sha256:
                downloaded.unlink(missing_ok=True)
                raise ModelRegistryError(
                    f"Downloaded checkpoint failed SHA-256 verification for {model.model_id}"
                )
        return downloaded


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
