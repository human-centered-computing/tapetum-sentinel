"""Stable Pydantic service contracts shared across Tapetum Sentinel services."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @model_validator(mode="after")
    def _validate_order(self) -> "BoundingBox":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("BoundingBox requires x2 > x1 and y2 > y1")
        return self

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def to_yolo(self, frame_width: int, frame_height: int) -> tuple[float, float, float, float]:
        cx, cy = self.center
        return (
            min(1.0, max(0.0, cx / frame_width)),
            min(1.0, max(0.0, cy / frame_height)),
            min(1.0, max(0.0, self.width / frame_width)),
            min(1.0, max(0.0, self.height / frame_height)),
        )


class GeoMetadata(BaseModel):
    latitude: float | None = None
    longitude: float | None = None
    altitude_m: float | None = None
    heading_deg: float | None = None
    gimbal_pitch_deg: float | None = None


class FrameMetadata(BaseModel):
    frame_index: int
    timestamp_sec: float
    width: int
    height: int
    geo: GeoMetadata = Field(default_factory=GeoMetadata)
    camera_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class EnhancementConfig(BaseModel):
    enabled: bool = True
    sigmas: list[float] = Field(default_factory=lambda: [15.0, 80.0, 200.0])
    low_light_threshold: float = 0.48
    tapetum_gain: float = 1.35
    gamma: float = 0.82
    color_restoration_alpha: float = 125.0
    blend_strength: float = 0.78
    force: bool = False


class EnhancementMetrics(BaseModel):
    applied: bool
    mean_luminance_before: float
    mean_luminance_after: float
    contrast_before: float
    contrast_after: float
    processing_ms: float


class Detection(BaseModel):
    detection_id: str
    frame_index: int
    timestamp_sec: float
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    track_id: int | None = None
    model_id: str
    geo: GeoMetadata = Field(default_factory=GeoMetadata)
    evidence_path: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class TrackSummary(BaseModel):
    track_uid: str
    mission_id: str
    track_id: int
    primary_class: str
    first_frame_index: int
    last_frame_index: int
    first_timestamp_sec: float
    last_timestamp_sec: float
    detection_count: int
    avg_confidence: float
    max_confidence: float
    first_geo: GeoMetadata = Field(default_factory=GeoMetadata)
    last_geo: GeoMetadata = Field(default_factory=GeoMetadata)


class ModelEntry(BaseModel):
    model_id: str
    task: str
    provider: str = "huggingface"
    repository: str = "local"
    revision: str = "main"
    artifact: str = "best.pt"
    framework: str = "ultralytics"
    status: str = "planned"
    classes: list[str] = Field(default_factory=list)
    sha256: str | None = None
    endpoint_url: str | None = None
    local_checkpoint_path: str | None = None
    release_notes: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)


class TaskEntry(BaseModel):
    task_id: str
    display_name: str
    description: str
    active_model: str
    previous_model: str | None = None
    model: ModelEntry | None = None


class MissionSummary(BaseModel):
    mission_id: str
    name: str
    task: str
    model_id: str
    model_revision: str
    source_type: str
    camera_id: str | None = None
    fps: float
    total_frames: int
    total_detections: int = 0
    total_tracks: int = 0
    enhanced_enabled: bool = True
    class_counts: dict[str, int] = Field(default_factory=dict)
    status: str = "completed"
    created_at: str


class EvidenceCitation(BaseModel):
    detection_id: str
    mission_id: str
    frame_index: int
    timestamp_sec: float
    track_id: int | None = None
    class_name: str
    confidence: float
    bbox: BoundingBox
    geo: GeoMetadata = Field(default_factory=GeoMetadata)
    evidence_path: str | None = None
    evidence_url: str | None = None


class QuestionRequest(BaseModel):
    mission_id: str | None = None
    question: str = Field(min_length=2, max_length=2000)
    max_citations: int = Field(default=8, ge=1, le=50)
    use_local_llm: bool = True


class AnswerResponse(BaseModel):
    question: str
    mission_id: str | None = None
    answer: str
    engine: Literal["ollama", "offline_grounded_synthesizer"]
    model: str
    citations: list[EvidenceCitation] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    grounded: bool = True


FeedbackType = Literal["missed_detection", "false_positive", "wrong_class", "poor_bbox"]
FeedbackStatus = Literal["submitted", "validation_failed", "validated", "approved", "rejected"]


class FeedbackSubmission(BaseModel):
    mission_id: str
    frame_index: int = Field(ge=0)
    detection_id: str | None = None
    feedback_type: FeedbackType
    proposed_class: str | None = None
    bbox: BoundingBox | None = None
    contributor_id: str = "local-operator"
    license: str = "AGPL-3.0"
    privacy_cleared: bool = False
    notes: str = ""


class FeedbackRecord(BaseModel):
    feedback_id: str
    mission_id: str
    frame_index: int
    detection_id: str | None = None
    task: str
    feedback_type: FeedbackType
    proposed_class: str | None = None
    original_class: str | None = None
    bbox: BoundingBox | None = None
    frame_width: int
    frame_height: int
    frame_sha256: str
    image_path: str | None = None
    contributor_id: str
    license: str
    privacy_cleared: bool
    notes: str
    status: FeedbackStatus
    validation_errors: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str


class FeedbackReviewRequest(BaseModel):
    reviewer_id: str = Field(min_length=1)
    decision: Literal["approved", "rejected"]
    privacy_verified: bool = True
    license_verified: bool = True
    notes: str = ""


class DatasetExportRequest(BaseModel):
    task: str
    dataset_version: str | None = None
    train_ratio: float = Field(default=0.7, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)


class DatasetExportSummary(BaseModel):
    export_id: str
    dataset_version: str
    task: str
    output_dir: str
    total_samples: int
    train_count: int
    val_count: int
    test_count: int
    manifest_sha256: str
    created_at: str


class EvaluationMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    map50: float
    per_class_ap50: dict[str, float] = Field(default_factory=dict)
    total_gt: int = 0
    total_pred: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0


class PromotionDecision(BaseModel):
    approved: bool
    reasons: list[str]
    candidate_metrics: EvaluationMetrics
    active_metrics: EvaluationMetrics | None = None
    map50_delta: float | None = None
