"""Model-independent task-specific object detection service."""

from services.detection.backends import (
    DetectorBackend,
    OfflineSaliencyDetectorBackend,
    UltralyticsYOLOBackend,
)
from services.detection.service import DetectionService

__all__ = [
    "DetectionService",
    "DetectorBackend",
    "OfflineSaliencyDetectorBackend",
    "UltralyticsYOLOBackend",
]
