import json
from pathlib import Path

from services.common.contracts import BoundingBox, ModelEntry
from training.datasets.validator import validate_dataset_version
from training.evaluation.evaluator import (
    GroundTruthBox,
    PredictedBox,
    PromotionPolicy,
    compare_and_decide_promotion,
    evaluate_predictions,
    generate_model_card,
    generate_registry_patch,
)
from training.yolo.train import TrainingConfig, run_training


def test_evaluation_metrics_and_controlled_promotion_gate() -> None:
    gts = [
        GroundTruthBox("s1", "survivor", BoundingBox(x1=10, y1=10, x2=50, y2=50)),
        GroundTruthBox("s1", "fire_hotspot", BoundingBox(x1=100, y1=100, x2=150, y2=150)),
        GroundTruthBox("s2", "survivor", BoundingBox(x1=20, y1=20, x2=60, y2=60)),
    ]
    strong_preds = [
        PredictedBox("s1", "survivor", 0.92, BoundingBox(x1=12, y1=12, x2=49, y2=49)),
        PredictedBox("s1", "fire_hotspot", 0.88, BoundingBox(x1=102, y1=98, x2=149, y2=151)),
        PredictedBox("s2", "survivor", 0.85, BoundingBox(x1=19, y1=21, x2=61, y2=60)),
    ]
    weak_preds = [
        PredictedBox("s1", "survivor", 0.80, BoundingBox(x1=10, y1=10, x2=50, y2=50)),
        PredictedBox("s1", "fire_hotspot", 0.70, BoundingBox(x1=0, y1=0, x2=10, y2=10)),  # FP
    ]

    strong_metrics = evaluate_predictions(gts, strong_preds)
    weak_metrics = evaluate_predictions(gts, weak_preds)

    assert strong_metrics.precision == 1.0
    assert strong_metrics.recall == 1.0
    assert strong_metrics.map50 == 1.0
    assert weak_metrics.map50 < strong_metrics.map50

    # Candidate beats active -> approved
    approved_decision = compare_and_decide_promotion(
        candidate=strong_metrics,
        active=weak_metrics,
        policy=PromotionPolicy(min_map50=0.5, min_recall=0.5, min_map50_delta=0.05),
    )
    assert approved_decision.approved is True
    assert approved_decision.map50_delta is not None and approved_decision.map50_delta > 0

    # Regressed candidate -> rejected
    rejected_decision = compare_and_decide_promotion(
        candidate=weak_metrics,
        active=strong_metrics,
        policy=PromotionPolicy(min_map50=0.5, min_recall=0.5, min_map50_delta=0.01),
    )
    assert rejected_decision.approved is False
    assert len(rejected_decision.reasons) >= 1

    model = ModelEntry(
        model_id="disaster-v2",
        task="disaster",
        repository="human-centered-computing/tapetum-disaster",
        revision="v2.0.0",
        classes=["survivor", "fire_hotspot"],
    )
    card = generate_model_card(
        model=model,
        dataset_version="disaster-20261130",
        training_config={"epochs": 50, "imgsz": 640},
        decision=approved_decision,
    )
    assert "# disaster-v2" in card
    assert "mAP@50" in card

    patch = generate_registry_patch(model=model, metrics=strong_metrics)
    assert "disaster-v2:" in patch
    assert "map50: 1.0" in patch


def test_dataset_validator_catches_leakage_and_training_dry_run(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds_v1"
    for split in ("train", "val", "test"):
        (ds_dir / "images" / split).mkdir(parents=True)
        (ds_dir / "labels" / split).mkdir(parents=True)

    img_train = ds_dir / "images" / "train" / "m1_f0.png"
    lbl_train = ds_dir / "labels" / "train" / "m1_f0.txt"
    img_train.write_bytes(b"img-train-bytes")
    lbl_train.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    from services.common.registry import sha256_file

    (ds_dir / "data.yaml").write_text(
        f"path: {ds_dir}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n  0: person\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "dataset_version": "v1",
        "task": "general_drone",
        "classes": ["person"],
        "split_counts": {"train": 1, "val": 0, "test": 0},
        "samples": [
            {
                "sample_id": "m1_f0",
                "mission_id": "msn-1",
                "frame_index": 0,
                "split": "train",
                "image_relpath": "images/train/m1_f0.png",
                "label_relpath": "labels/train/m1_f0.txt",
                "image_sha256": sha256_file(img_train),
                "label_sha256": sha256_file(lbl_train),
            }
        ],
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Dry-run training succeeds on clean dataset
    result = run_training(
        TrainingConfig(
            mode="new",
            task="general_drone",
            dataset_dir=str(ds_dir),
            output_dir=str(tmp_path / "run_out"),
            dry_run=True,
        )
    )
    assert result["status"] == "dry_run_validated"
    assert (tmp_path / "run_out" / "training_config.yaml").exists()

    # Introduce mission leakage across train and test -> validator must fail
    img_test = ds_dir / "images" / "test" / "m1_f1.png"
    lbl_test = ds_dir / "labels" / "test" / "m1_f1.txt"
    img_test.write_bytes(b"img-test-bytes")
    lbl_test.write_text("0 0.4 0.4 0.2 0.2\n", encoding="utf-8")
    manifest["samples"].append(
        {
            "sample_id": "m1_f1",
            "mission_id": "msn-1",
            "frame_index": 1,
            "split": "test",
            "image_relpath": "images/test/m1_f1.png",
            "label_relpath": "labels/test/m1_f1.txt",
            "image_sha256": sha256_file(img_test),
            "label_sha256": sha256_file(lbl_test),
        }
    )
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    leak_report = validate_dataset_version(ds_dir)
    assert leak_report.valid is False
    assert any("leakage" in err.lower() for err in leak_report.errors)
