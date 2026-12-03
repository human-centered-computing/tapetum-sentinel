"""Multi-object tracking and drone telemetry metadata fusion service."""

from services.tracking.metadata_fusion import fuse_frame_metadata, parse_telemetry_sidecar
from services.tracking.service import TrackingService
from services.tracking.tracker import MultiObjectTracker

__all__ = [
    "MultiObjectTracker",
    "TrackingService",
    "fuse_frame_metadata",
    "parse_telemetry_sidecar",
]
