"""Object detection evaluation (IoU, precision, recall, F1, AP@50, mAP@50) and controlled model promotion."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from services.common.contracts import (
    BoundingBox,
    EvaluationMetrics,
    ModelEntry,
    PromotionDecision,
    utc_now_iso,
)
from services.detection.backends import compute_iou


@dataclass(frozen=True)
class GroundTruthBox:
    sample_id: str
    class_name: str
    bbox: BoundingBox


@dataclass(frozen=True)
class PredictedBox:
    sample_id: str
    class_name: str
    confidence: float
    bbox: BoundingBox


@dataclass(frozen=True)
class PromotionPolicy:
    min_map50: float = 0.35
    min_recall: float = 0.30
    min_map50_delta: float = 0.01
    max_per_class_regression: float = 0.05


def evaluate_predictions(
    ground_truths: list[GroundTruthBox],
    predictions: list[PredictedBox],
    iou_threshold: float = 0.5,
) -> EvaluationMetrics:
    """Compute detection precision, recall, F1, per-class AP@50, and mAP@50."""
    gt_by_sample_class: dict[tuple[str, str], list[GroundTruthBox]] = defaultdict(list)
    gt_by_class: dict[str, int] = defaultdict(int)
    for gt in ground_truths:
        gt_by_sample_class[(gt.sample_id, gt.class_name)].append(gt)
        gt_by_class[gt.class_name] += 1

    preds_by_class: dict[str, list[PredictedBox]] = defaultdict(list)
    for pred in predictions:
        preds_by_class[pred.class_name].append(pred)

    all_classes = sorted(set(gt_by_class.keys()) | set(preds_by_class.keys()))
    per_class_ap50: dict[str, float] = {}
    total_tp = 0
    total_fp = 0

    for cls_name in all_classes:
        cls_preds = sorted(preds_by_class.get(cls_name, []), key=lambda p: p.confidence, reverse=True)
        matched_flags: dict[tuple[str, str], list[bool]] = {
            key: [False] * len(boxes)
            for key, boxes in gt_by_sample_class.items()
            if key[1] == cls_name
        }

        tp_list: list[int] = []
        fp_list: list[int] = []

        for pred in cls_preds:
            key = (pred.sample_id, cls_name)
            candidates = gt_by_sample_class.get(key, [])
            best_iou = 0.0
            best_idx = -1
            for idx, gt in enumerate(candidates):
                if matched_flags[key][idx]:
                    continue
                iou = compute_iou(pred.bbox, gt.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_iou >= iou_threshold and best_idx >= 0:
                matched_flags[key][best_idx] = True
                tp_list.append(1)
                fp_list.append(0)
            else:
                tp_list.append(0)
                fp_list.append(1)

        total_tp += sum(tp_list)
        total_fp += sum(fp_list)
        cls_gt_count = gt_by_class.get(cls_name, 0)
        if cls_gt_count > 0:
            per_class_ap50[cls_name] = round(_compute_ap(tp_list, fp_list, cls_gt_count), 4)

    total_gt = len(ground_truths)
    total_pred = len(predictions)
    total_fn = max(0, total_gt - total_tp)
    precision = total_tp / total_pred if total_pred > 0 else 0.0
    recall = total_tp / total_gt if total_gt > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    map50 = sum(per_class_ap50.values()) / len(per_class_ap50) if per_class_ap50 else 0.0

    return EvaluationMetrics(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        map50=round(map50, 4),
        per_class_ap50=per_class_ap50,
        total_gt=total_gt,
        total_pred=total_pred,
        true_positives=total_tp,
        false_positives=total_fp,
        false_negatives=total_fn,
    )


def _compute_ap(tp_list: list[int], fp_list: list[int], total_gt: int) -> float:
    if not tp_list or total_gt <= 0:
        return 0.0
    cum_tp = 0
    cum_fp = 0
    recalls = [0.0]
    precisions = [1.0]
    for tp, fp in zip(tp_list, fp_list):
        cum_tp += tp
        cum_fp += fp
        recalls.append(cum_tp / total_gt)
        precisions.append(cum_tp / max(1, cum_tp + cum_fp))
    recalls.append(1.0)
    precisions.append(0.0)

    # Monotonic precision envelope
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    ap = 0.0
    for i in range(1, len(recalls)):
        if recalls[i] != recalls[i - 1]:
            ap += (recalls[i] - recalls[i - 1]) * precisions[i]
    return ap


def compare_and_decide_promotion(
    candidate: EvaluationMetrics,
    active: EvaluationMetrics | None = None,
    policy: PromotionPolicy | None = None,
) -> PromotionDecision:
    """Apply measurable acceptance criteria before promoting a candidate checkpoint."""
    pol = policy or PromotionPolicy()
    reasons: list[str] = []

    if candidate.map50 < pol.min_map50:
        reasons.append(
            f"Candidate mAP@50 ({candidate.map50:.4f}) is below minimum threshold ({pol.min_map50:.4f})."
        )
    if candidate.recall < pol.min_recall:
        reasons.append(
            f"Candidate recall ({candidate.recall:.4f}) is below minimum threshold ({pol.min_recall:.4f})."
        )

    map50_delta: float | None = None
    if active is not None:
        map50_delta = round(candidate.map50 - active.map50, 4)
        if map50_delta < pol.min_map50_delta:
            reasons.append(
                f"Candidate mAP@50 improvement ({map50_delta:+.4f}) is below required delta "
                f"({pol.min_map50_delta:+.4f}) over active model ({active.map50:.4f})."
            )
        for cls_name, active_ap in active.per_class_ap50.items():
            cand_ap = candidate.per_class_ap50.get(cls_name, 0.0)
            drop = active_ap - cand_ap
            if drop > pol.max_per_class_regression:
                reasons.append(
                    f"Per-class regression on '{cls_name}': AP@50 dropped by {drop:.4f} "
                    f"(allowed <= {pol.max_per_class_regression:.4f})."
                )

    approved = len(reasons) == 0
    if approved:
        reasons.append("Candidate satisfies all acceptance and non-regression criteria.")

    return PromotionDecision(
        approved=approved,
        reasons=reasons,
        candidate_metrics=candidate,
        active_metrics=active,
        map50_delta=map50_delta,
    )


def generate_model_card(
    *,
    model: ModelEntry,
    dataset_version: str,
    training_config: dict[str, Any],
    decision: PromotionDecision,
    known_limitations: list[str] | None = None,
) -> str:
    """Generate a Hugging Face model card Markdown document compliant with CONTRIBUTING.md."""
    limitations = known_limitations or [
        "Performance may degrade under severe motion blur, heavy fog, or extreme oblique angles.",
        "Always review evidence frames and telemetry before operational decisions.",
    ]
    m = decision.candidate_metrics
    per_class_rows = "\n".join(
        f"| `{cls}` | {ap:.4f} |" for cls, ap in sorted(m.per_class_ap50.items())
    ) or "| (none) | 0.0000 |"

    return f"""---
license: agpl-3.0
tags:
  - tapetum-sentinel
  - object-detection
  - {model.task}
  - {model.framework}
---

# {model.model_id}

- **Task:** `{model.task}`
- **Framework:** `{model.framework}`
- **Repository:** `{model.repository}`
- **Revision:** `{model.revision}`
- **Dataset Version:** `{dataset_version}`
- **Generated At:** `{utc_now_iso()}`

## Supported Classes

{", ".join(f"`{c}`" for c in model.classes)}

## Evaluation Metrics (Fixed Test Set)

| Metric | Value |
| --- | ---: |
| Precision | {m.precision:.4f} |
| Recall | {m.recall:.4f} |
| F1 | {m.f1:.4f} |
| mAP@50 | {m.map50:.4f} |

### Per-Class AP@50

| Class | AP@50 |
| --- | ---: |
{per_class_rows}

## Promotion Gate Decision

- **Approved:** `{decision.approved}`
- **Notes:** {"; ".join(decision.reasons)}

## Training Configuration

```yaml
{yaml.safe_dump(training_config, sort_keys=False).strip()}
```

## Known Limitations

{chr(10).join(f"- {item}" for item in limitations)}
"""


def generate_registry_patch(
    *,
    model: ModelEntry,
    metrics: EvaluationMetrics,
    output_path: Path | None = None,
) -> str:
    """Produce a YAML snippet ready for a GitHub PR updating model-registry/models.yaml."""
    patch = {
        model.model_id: {
            "task": model.task,
            "provider": model.provider,
            "repository": model.repository,
            "revision": model.revision,
            "artifact": model.artifact,
            "framework": model.framework,
            "status": "active",
            "sha256": model.sha256,
            "classes": model.classes,
            "metrics": {
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "map50": metrics.map50,
            },
        }
    }
    rendered = yaml.safe_dump({"models": patch}, sort_keys=False)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    return rendered
