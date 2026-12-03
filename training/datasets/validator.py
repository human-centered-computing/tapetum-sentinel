"""Dataset version resolution, label validation, checksum verification, and leakage auditing."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from services.common.registry import sha256_file


@dataclass
class DatasetValidationReport:
    valid: bool
    dataset_version: str
    task: str
    classes: list[str]
    split_counts: dict[str, int]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_dataset_version(dataset_dir: str | Path) -> DatasetValidationReport:
    """Validate an immutable YOLO dataset version for checksum integrity, label syntax, and zero leakage."""
    root = Path(dataset_dir)
    errors: list[str] = []
    warnings: list[str] = []

    manifest_path = root / "manifest.json"
    data_yaml_path = root / "data.yaml"
    if not manifest_path.exists():
        return DatasetValidationReport(
            valid=False,
            dataset_version="unknown",
            task="unknown",
            classes=[],
            split_counts={},
            errors=[f"Missing manifest.json in {root}"],
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = str(manifest.get("dataset_version", root.name))
    task = str(manifest.get("task", "unknown"))
    classes = list(manifest.get("classes") or [])
    split_counts = dict(manifest.get("split_counts") or {})

    if not data_yaml_path.exists():
        errors.append("Missing data.yaml")
    else:
        data_cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
        if int(data_cfg.get("nc", -1)) != len(classes):
            errors.append(
                f"Class count mismatch between data.yaml (nc={data_cfg.get('nc')}) and manifest ({len(classes)})"
            )

    # Check zero mission leakage and duplicate image hashes across splits
    mission_to_splits: dict[str, set[str]] = {}
    image_hash_to_splits: dict[str, set[str]] = {}

    for sample in manifest.get("samples", []):
        split = sample["split"]
        mission_id = sample["mission_id"]
        mission_to_splits.setdefault(mission_id, set()).add(split)

        img_path = root / sample["image_relpath"]
        lbl_path = root / sample["label_relpath"]
        if not img_path.exists():
            errors.append(f"Missing image file: {sample['image_relpath']}")
        else:
            actual_img_sha = sha256_file(img_path)
            if actual_img_sha != sample.get("image_sha256"):
                errors.append(f"Image checksum mismatch for {sample['image_relpath']}")
            image_hash_to_splits.setdefault(actual_img_sha, set()).add(split)

        if not lbl_path.exists():
            errors.append(f"Missing label file: {sample['label_relpath']}")
        else:
            actual_lbl_sha = sha256_file(lbl_path)
            if actual_lbl_sha != sample.get("label_sha256"):
                errors.append(f"Label checksum mismatch for {sample['label_relpath']}")
            _validate_yolo_label_file(lbl_path, len(classes), errors)

    for mission_id, splits in mission_to_splits.items():
        if len(splits) > 1:
            errors.append(
                f"Data leakage detected: mission '{mission_id}' appears in multiple splits {sorted(splits)}"
            )

    for img_sha, splits in image_hash_to_splits.items():
        if len(splits) > 1:
            errors.append(
                f"Data leakage detected: identical image hash {img_sha[:12]} appears in splits {sorted(splits)}"
            )

    if split_counts.get("train", 0) == 0:
        warnings.append("Train split has 0 samples.")

    return DatasetValidationReport(
        valid=len(errors) == 0,
        dataset_version=version,
        task=task,
        classes=classes,
        split_counts=split_counts,
        errors=errors,
        warnings=warnings,
    )


def _validate_yolo_label_file(label_path: Path, num_classes: int, errors: list[str]) -> None:
    for line_no, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{label_path.name}:{line_no} expected 5 YOLO fields, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:])
        except ValueError:
            errors.append(f"{label_path.name}:{line_no} contains non-numeric label values")
            continue
        if cls_id < 0 or cls_id >= num_classes:
            errors.append(f"{label_path.name}:{line_no} class_id {cls_id} out of range [0, {num_classes - 1}]")
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            errors.append(f"{label_path.name}:{line_no} normalized YOLO coordinates out of bounds")
