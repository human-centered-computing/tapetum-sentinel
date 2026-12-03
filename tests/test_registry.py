from pathlib import Path

import pytest

from services.common.config import REPO_ROOT
from services.common.contracts import ModelEntry
from services.common.registry import ModelRegistry, ModelRegistryError, sha256_file


def test_registry_loads_tasks_and_models(tmp_path: Path) -> None:
    registry = ModelRegistry(REPO_ROOT / "model-registry", tmp_path / "models")
    tasks = registry.list_tasks()
    task_ids = {t.task_id for t in tasks}
    assert {"general_drone", "disaster", "agriculture", "security"}.issubset(task_ids)

    disaster_model = registry.resolve_task("disaster")
    assert disaster_model.model_id == "disaster-v1"
    assert "survivor" in disaster_model.classes
    assert "fire_hotspot" in disaster_model.classes


def test_registry_manual_activation_and_rollback(tmp_path: Path) -> None:
    registry = ModelRegistry(REPO_ROOT / "model-registry", tmp_path / "models")
    candidate = ModelEntry(
        model_id="disaster-v2",
        task="disaster",
        repository="human-centered-computing/tapetum-disaster",
        revision="v2.0.0",
        artifact="best.pt",
        framework="ultralytics",
        status="active",
        classes=["survivor", "damaged_structure", "flooded_zone", "fire_hotspot", "rescue_vehicle"],
    )
    registry.register_local_candidate(candidate)

    activated = registry.activate_model("disaster", "disaster-v2", approved_by="lead-reviewer")
    assert activated.active_model == "disaster-v2"
    assert activated.previous_model == "disaster-v1"
    assert registry.resolve_task("disaster").model_id == "disaster-v2"

    registry = ModelRegistry(REPO_ROOT / "model-registry", tmp_path / "models")
    assert registry.resolve_task("disaster") == candidate
    rolled_back = registry.rollback_task("disaster", approved_by="lead-reviewer")
    assert rolled_back.active_model == "disaster-v1"
    assert rolled_back.previous_model is None


def test_registry_checkpoint_sha256_verification(tmp_path: Path) -> None:
    registry = ModelRegistry(REPO_ROOT / "model-registry", tmp_path / "models")
    ckpt_dir = tmp_path / "models" / "disaster-v1" / "main"
    ckpt_dir.mkdir(parents=True)
    ckpt_file = ckpt_dir / "best.pt"
    ckpt_file.write_bytes(b"simulated-yolo-weights")
    good_sha = sha256_file(ckpt_file)

    model = registry.resolve_task("disaster").model_copy(update={"sha256": good_sha})
    assert registry.resolve_local_checkpoint(model) == ckpt_file

    tampered_model = model.model_copy(update={"sha256": "0" * 64})
    with pytest.raises(ModelRegistryError, match="Checksum mismatch"):
        registry.resolve_local_checkpoint(tampered_model)
