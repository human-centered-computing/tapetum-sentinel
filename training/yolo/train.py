"""Versioned YOLO training entrypoint supporting 'new' and 'improve' modes (Colab & local CLI)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from services.common.config import Settings
from services.common.contracts import utc_now_iso
from services.common.registry import ModelRegistry
from training.datasets.validator import validate_dataset_version


@dataclass
class TrainingConfig:
    mode: str  # "new" or "improve"
    task: str
    dataset_dir: str
    output_dir: str
    base_model: str = "yolov8n.pt"
    epochs: int = 50
    imgsz: int = 640
    batch: int = 16
    lr0: float = 0.01
    seed: int = 42
    device: str = "cpu"
    dry_run: bool = False


def run_training(config: TrainingConfig, registry: ModelRegistry | None = None) -> dict[str, Any]:
    """Execute staged training after verifying dataset immutability and zero split leakage."""
    if config.mode not in {"new", "improve"}:
        raise ValueError(f"Unsupported training mode '{config.mode}'. Use 'new' or 'improve'.")

    report = validate_dataset_version(config.dataset_dir)
    if not report.valid:
        raise ValueError(
            f"Dataset validation failed for {config.dataset_dir}: {'; '.join(report.errors)}"
        )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    starting_weights = config.base_model
    if config.mode == "improve":
        if registry is None:
            settings = Settings.from_env()
            registry = ModelRegistry(settings.registry_dir, settings.model_cache_dir)
        active_model = registry.resolve_task(config.task)
        local_ckpt = registry.resolve_local_checkpoint(active_model, allow_download=False)
        if local_ckpt is not None:
            starting_weights = str(local_ckpt)

    run_metadata: dict[str, Any] = {
        "schema_version": 1,
        "started_at": utc_now_iso(),
        "config": asdict(config),
        "dataset_version": report.dataset_version,
        "dataset_split_counts": report.split_counts,
        "classes": report.classes,
        "starting_weights": starting_weights,
        "status": "dry_run_validated" if config.dry_run else "pending",
    }

    (out_dir / "training_config.yaml").write_text(
        yaml.safe_dump(asdict(config), sort_keys=False),
        encoding="utf-8",
    )

    if config.dry_run:
        run_metadata["finished_at"] = utc_now_iso()
        (out_dir / "run_manifest.json").write_text(
            json.dumps(run_metadata, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return run_metadata

    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Install optional ML dependencies (`pip install '.[ml]'`) "
            "or run with `--dry-run` to validate dataset and training configuration."
        ) from exc

    model = YOLO(starting_weights)
    results = model.train(
        data=str(Path(config.dataset_dir) / "data.yaml"),
        epochs=config.epochs,
        imgsz=config.imgsz,
        batch=config.batch,
        lr0=config.lr0,
        seed=config.seed,
        device=config.device,
        project=str(out_dir),
        name=f"{config.task}_{config.mode}",
        exist_ok=True,
    )
    run_metadata["status"] = "completed"
    run_metadata["finished_at"] = utc_now_iso()
    run_metadata["save_dir"] = str(getattr(results, "save_dir", out_dir))
    (out_dir / "run_manifest.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return run_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Tapetum Sentinel YOLO Training Pipeline")
    parser.add_argument("--mode", choices=["new", "improve"], required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = TrainingConfig(
        mode=args.mode,
        task=args.task,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        dry_run=args.dry_run,
    )
    summary = run_training(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
