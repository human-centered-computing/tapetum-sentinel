from pathlib import Path

import numpy as np

from services.common.config import REPO_ROOT
from services.common.contracts import FrameMetadata
from services.common.registry import ModelRegistry
from services.detection.service import DetectionService
from services.tracking.metadata_fusion import parse_telemetry_sidecar
from services.tracking.service import TrackingService


def _make_moving_drone_sequence() -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for i in range(4):
        img = np.full((160, 240, 3), (28, 34, 30), dtype=np.uint8)
        # Moving bright orange/red fire hotspot
        x1 = 30 + i * 10
        img[40:68, x1 : x1 + 28] = (235, 65, 25)
        # Moving bright blue flooded/water region
        bx1 = 140 + i * 6
        img[95:125, bx1 : bx1 + 36] = (30, 90, 235)
        frames.append(img)
    return frames


def test_detection_and_persistent_tracking_with_srt_metadata(tmp_path: Path) -> None:
    registry = ModelRegistry(REPO_ROOT / "model-registry", tmp_path / "models")
    detector = DetectionService(registry=registry, allow_download=False)
    tracker_svc = TrackingService()

    images = _make_moving_drone_sequence()
    frames_meta: list[FrameMetadata] = []
    dets_per_frame = []

    for idx, img in enumerate(images):
        model, dets = detector.detect_frame(
            image=img,
            task_id="disaster",
            frame_index=idx,
            timestamp_sec=float(idx),
            confidence_threshold=0.25,
        )
        assert model.model_id == "disaster-v1"
        assert len(dets) >= 2
        frames_meta.append(FrameMetadata(frame_index=idx, timestamp_sec=float(idx), width=240, height=160))
        dets_per_frame.append(dets)

    srt_text = """1
00:00:00,000 --> 00:00:01,000
[latitude: 37.58120] [longitude: 36.92340] [rel_alt: 45.5] [heading: 120.0]

2
00:00:02,000 --> 00:00:03,000
[latitude: 37.58180] [longitude: 36.92410] [rel_alt: 48.2] [heading: 122.0]
"""
    telemetry = parse_telemetry_sidecar(srt_text, "flight.srt")
    assert len(telemetry) == 2

    fused_frames, tracked_dets, tracks = tracker_svc.track_sequence(
        mission_id="msn-test",
        frames_meta=frames_meta,
        frame_detections=dets_per_frame,
        telemetry=telemetry,
    )

    assert fused_frames[0].geo.latitude == 37.58120
    assert fused_frames[0].geo.altitude_m == 45.5
    assert fused_frames[3].geo.latitude == 37.58180

    # Objects should stay associated across frames rather than spawning brand-new tracks every frame
    assert len(tracks) == 2
    assert all(t.detection_count == 4 for t in tracks)
    detected_classes = {t.primary_class for t in tracks}
    assert "fire_hotspot" in detected_classes
    assert "flooded_zone" in detected_classes
    assert all(d.track_id is not None and d.geo.latitude is not None for frame in tracked_dets for d in frame)


def test_parse_json_and_csv_telemetry() -> None:
    json_samples = parse_telemetry_sidecar(
        '[{"timestamp_sec": 0.0, "latitude": 41.01, "longitude": 28.97, "altitude_m": 60}]',
        "flight.json",
    )
    assert len(json_samples) == 1
    assert json_samples[0].geo.latitude == 41.01

    csv_samples = parse_telemetry_sidecar(
        "timestamp_sec,latitude,longitude,altitude_m\n1.5,39.92,32.85,80.0\n",
        "flight.csv",
    )
    assert len(csv_samples) == 1
    assert csv_samples[0].geo.altitude_m == 80.0


def test_http_detector_supports_list_and_wrapped_responses(monkeypatch) -> None:
    import httpx

    from services.common.contracts import ModelEntry
    from services.detection.backends import HTTPDetectorBackend

    model = ModelEntry(model_id="http", task="disaster", classes=["survivor"])
    item = {"bbox": [1, 2, 10, 12], "class_name": "survivor", "confidence": 0.9}
    for payload in ([item], {"detections": [item]}):
        monkeypatch.setattr(
            httpx, "post", lambda url, **kwargs: httpx.Response(
                200, json=payload, request=httpx.Request("POST", url)
            )
        )
        results = HTTPDetectorBackend("http://example.invalid").predict(
            np.zeros((20, 20, 3), dtype=np.uint8), model, 0, 0.0
        )
        assert len(results) == 1
        assert results[0].class_name == "survivor"
