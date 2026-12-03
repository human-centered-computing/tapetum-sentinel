"""Leakage-free YOLO dataset exporter consuming ONLY human-approved feedback annotations."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from database.migrator import apply_migrations, connect_sqlite
from services.common.contracts import (
    BoundingBox,
    DatasetExportRequest,
    DatasetExportSummary,
    utc_now_iso,
)
from services.common.registry import ModelRegistry, sha256_file


class DatasetExportError(ValueError):
    """Raised when an approved dataset cannot be exported safely."""


class DatasetExporter:
    """Exports human-approved feedback into immutable, leakage-free YOLO dataset versions."""

    def __init__(
        self,
        db_path: str | Path,
        export_root: str | Path,
        registry: ModelRegistry,
    ) -> None:
        self.db_path = Path(db_path)
        apply_migrations(self.db_path)
        self.export_root = Path(export_root)
        self.registry = registry

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def export(self, request: DatasetExportRequest) -> DatasetExportSummary:
        ratio_sum = request.train_ratio + request.val_ratio + request.test_ratio
        if abs(ratio_sum - 1.0) > 1e-4:
            raise DatasetExportError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0 (got {ratio_sum:.4f})"
            )

        model = self.registry.resolve_task(request.task)
        classes = list(model.classes)
        class_to_id = {name: idx for idx, name in enumerate(classes)}

        conn = self._connect()
        try:
            approved_rows = conn.execute(
                """
                SELECT * FROM feedback_items
                WHERE task = ? AND status = 'approved' AND privacy_cleared = 1
                ORDER BY created_at ASC
                """,
                (request.task,),
            ).fetchall()

            if not approved_rows:
                raise DatasetExportError(
                    f"No human-approved, privacy-cleared feedback items found for task '{request.task}'."
                )

            # Group approved feedback by (mission_id, frame_index) and deduplicate frame hashes
            frame_groups: dict[tuple[str, int], list[sqlite3.Row]] = defaultdict(list)
            seen_frame_hashes: dict[str, tuple[str, int]] = {}
            for row in approved_rows:
                key = (row["mission_id"], int(row["frame_index"]))
                fsha = row["frame_sha256"]
                if fsha in seen_frame_hashes and seen_frame_hashes[fsha] != key:
                    # Deduplicate identical frames across different missions
                    continue
                seen_frame_hashes[fsha] = key
                frame_groups[key].append(row)

            # Assign each unique mission_id to a single split (zero-leakage group splitting)
            mission_ids = sorted({mid for mid, _ in frame_groups})
            mission_split = self._assign_mission_splits(
                mission_ids, request.train_ratio, request.val_ratio
            )

            version = request.dataset_version or (
                f"{request.task}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            )
            out_dir = self.export_root / version
            if out_dir.exists():
                raise DatasetExportError(f"Dataset version '{version}' already exists at {out_dir}")

            for split in ("train", "val", "test"):
                (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
                (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

            split_counts = {"train": 0, "val": 0, "test": 0}
            manifest_samples: list[dict[str, Any]] = []
            approved_feedback_ids: list[str] = []

            for (mission_id, frame_index), fb_rows in sorted(frame_groups.items()):
                split = mission_split[mission_id]
                frame_row = conn.execute(
                    "SELECT * FROM frames WHERE mission_id = ? AND frame_index = ?",
                    (mission_id, frame_index),
                ).fetchone()
                if frame_row is None:
                    continue

                frame_w = int(frame_row["width"])
                frame_h = int(frame_row["height"])
                src_img_str = fb_rows[0]["image_path"] or frame_row["enhanced_image_path"] or frame_row["original_image_path"]
                if not src_img_str or not Path(src_img_str).exists():
                    continue
                src_img = Path(src_img_str)

                # Start from original detections on this frame and apply approved corrections
                orig_dets = conn.execute(
                    "SELECT * FROM detections WHERE mission_id = ? AND frame_index = ?",
                    (mission_id, frame_index),
                ).fetchall()
                annotations: dict[str, tuple[str, BoundingBox]] = {
                    d["detection_id"]: (
                        d["class_name"],
                        BoundingBox(
                            x1=float(d["x1"]),
                            y1=float(d["y1"]),
                            x2=float(d["x2"]),
                            y2=float(d["y2"]),
                        ),
                    )
                    for d in orig_dets
                }

                for fb in fb_rows:
                    approved_feedback_ids.append(fb["feedback_id"])
                    ftype = fb["feedback_type"]
                    det_id = fb["detection_id"]
                    if ftype == "false_positive" and det_id in annotations:
                        del annotations[det_id]
                    elif ftype == "wrong_class" and det_id in annotations and fb["proposed_class"]:
                        _, box = annotations[det_id]
                        annotations[det_id] = (fb["proposed_class"], box)
                    elif ftype == "poor_bbox" and det_id in annotations and fb["bbox_x1"] is not None:
                        cls_name, _ = annotations[det_id]
                        annotations[det_id] = (
                            cls_name,
                            BoundingBox(
                                x1=float(fb["bbox_x1"]),
                                y1=float(fb["bbox_y1"]),
                                x2=float(fb["bbox_x2"]),
                                y2=float(fb["bbox_y2"]),
                            ),
                        )
                    elif ftype == "missed_detection" and fb["proposed_class"] and fb["bbox_x1"] is not None:
                        annotations[f"added-{fb['feedback_id']}"] = (
                            fb["proposed_class"],
                            BoundingBox(
                                x1=float(fb["bbox_x1"]),
                                y1=float(fb["bbox_y1"]),
                                x2=float(fb["bbox_x2"]),
                                y2=float(fb["bbox_y2"]),
                            ),
                        )

                sample_stem = f"{mission_id}_f{frame_index:05d}"
                dst_img = out_dir / "images" / split / f"{sample_stem}{src_img.suffix or '.png'}"
                dst_lbl = out_dir / "labels" / split / f"{sample_stem}.txt"
                shutil.copy2(src_img, dst_img)

                label_lines: list[str] = []
                for cls_name, box in annotations.values():
                    if cls_name not in class_to_id:
                        continue
                    cx, cy, bw, bh = box.to_yolo(frame_w, frame_h)
                    label_lines.append(f"{class_to_id[cls_name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                dst_lbl.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
                split_counts[split] += 1
                manifest_samples.append(
                    {
                        "sample_id": sample_stem,
                        "mission_id": mission_id,
                        "frame_index": frame_index,
                        "split": split,
                        "image_relpath": str(dst_img.relative_to(out_dir)),
                        "label_relpath": str(dst_lbl.relative_to(out_dir)),
                        "image_sha256": sha256_file(dst_img),
                        "label_sha256": sha256_file(dst_lbl),
                        "box_count": len(label_lines),
                    }
                )

            if sum(split_counts.values()) == 0:
                shutil.rmtree(out_dir, ignore_errors=True)
                raise DatasetExportError("No exportable frame images found for approved feedback.")

            data_yaml = {
                "path": str(out_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": len(classes),
                "names": {idx: name for idx, name in enumerate(classes)},
            }
            (out_dir / "data.yaml").write_text(
                yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
            )

            manifest = {
                "schema_version": 1,
                "dataset_version": version,
                "task": request.task,
                "created_at": utc_now_iso(),
                "leakage_policy": "mission_group_isolated",
                "classes": classes,
                "mission_splits": mission_split,
                "split_counts": split_counts,
                "approved_feedback_ids": approved_feedback_ids,
                "samples": manifest_samples,
            }
            manifest_path = out_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
            manifest_sha = sha256_file(manifest_path)

            export_id = f"exp-{uuid.uuid4().hex[:10]}"
            created_at = manifest["created_at"]
            with conn:
                conn.execute(
                    """
                    INSERT INTO dataset_exports (
                        export_id, dataset_version, task, output_dir,
                        total_samples, train_count, val_count, test_count,
                        manifest_sha256, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        export_id,
                        version,
                        request.task,
                        str(out_dir.resolve()),
                        sum(split_counts.values()),
                        split_counts["train"],
                        split_counts["val"],
                        split_counts["test"],
                        manifest_sha,
                        created_at,
                    ),
                )

            return DatasetExportSummary(
                export_id=export_id,
                dataset_version=version,
                task=request.task,
                output_dir=str(out_dir.resolve()),
                total_samples=sum(split_counts.values()),
                train_count=split_counts["train"],
                val_count=split_counts["val"],
                test_count=split_counts["test"],
                manifest_sha256=manifest_sha,
                created_at=created_at,
            )
        finally:
            conn.close()

    @staticmethod
    def _assign_mission_splits(
        mission_ids: list[str],
        train_ratio: float,
        val_ratio: float,
    ) -> dict[str, str]:
        """Deterministic group assignment ensuring a mission never spans multiple splits."""
        if len(mission_ids) == 1:
            return {mission_ids[0]: "train"}
        if len(mission_ids) == 2:
            return {mission_ids[0]: "train", mission_ids[1]: "val"}

        ordered = sorted(
            mission_ids,
            key=lambda mid: hashlib.sha256(mid.encode("utf-8")).hexdigest(),
        )
        n = len(ordered)
        n_test = max(1, round(n * (1.0 - train_ratio - val_ratio)))
        n_val = max(1, round(n * val_ratio))
        n_train = max(1, n - n_val - n_test)
        while n_train + n_val + n_test > n:
            if n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                n_test -= 1

        assignments: dict[str, str] = {}
        for idx, mid in enumerate(ordered):
            if idx < n_train:
                assignments[mid] = "train"
            elif idx < n_train + n_val:
                assignments[mid] = "val"
            else:
                assignments[mid] = "test"
        return assignments
