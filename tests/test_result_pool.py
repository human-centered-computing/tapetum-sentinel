from pathlib import Path

import av
import numpy as np
from fastapi.testclient import TestClient

from apps.api.main import create_app
from services.common.config import REPO_ROOT, Settings
from services.common.contracts import BoundingBox, Detection, ModelEntry
from services.enhancement.registry import EnhancerRegistry


def _write_dark_drone_mp4(path: Path, frames: int = 5) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=2)
        stream.width = 200
        stream.height = 140
        stream.pix_fmt = "yuv420p"

        for i in range(frames):
            rgb = np.full((140, 200, 3), (10, 14, 16), dtype=np.uint8)
            x1 = 24 + i * 10
            rgb[42:74, x1 : x1 + 30] = (165, 38, 20)
            rgb[86:116, 120:158] = (24, 62, 160)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def _test_settings(tmp_path: Path) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        model_cache_dir=tmp_path / "models",
        registry_dir=REPO_ROOT / "model-registry",
        db_path=tmp_path / "data" / "tapetum.db",
        enhancement_service_url=None,
        detection_service_url=None,
        tracking_service_url=None,
        knowledge_service_url=None,
        local_llm_service_url=None,
        ollama_base_url="http://127.0.0.1:19999",
        ollama_model="llama3.2:3b",
        ollama_timeout_seconds=1.0,
        default_sample_fps=2.0,
        default_confidence_threshold=0.25,
        offline_mode=True,
    )


def test_enhancer_registry_loads_all_plugins_and_produces_distinct_outputs() -> None:
    registry = EnhancerRegistry(REPO_ROOT / "model-registry")
    ids = {e.enhancer_id for e in registry.list_enhancers()}
    assert {
        "passthrough",
        "retinex_tapetum",
        "clahe_local_contrast",
        "zero_dce_curve",
        "gamma_hdr_fusion",
    }.issubset(ids)

    dark = np.full((96, 128, 3), (12, 15, 18), dtype=np.uint8)
    dark[25:55, 35:75] = (90, 28, 20)

    outputs = {}
    for eid in ("passthrough", "retinex_tapetum", "clahe_local_contrast", "zero_dce_curve", "gamma_hdr_fusion"):
        res = registry.get_plugin(eid).enhance(dark)
        outputs[eid] = res
        assert res.image.shape == dark.shape
        if eid != "passthrough":
            assert res.applied is True
            assert res.mean_luminance_after > res.mean_luminance_before

    # Different models should produce measurably different enhancement outputs
    assert not np.array_equal(outputs["retinex_tapetum"].image, outputs["zero_dce_curve"].image)
    assert not np.array_equal(outputs["clahe_local_contrast"].image, outputs["gamma_hdr_fusion"].image)


def test_concurrent_producer_consumer_streaming_over_result_pool(tmp_path: Path) -> None:
    """Prove detection consumer processes early frames from Result Pool while producer is still running."""
    app = create_app(_test_settings(tmp_path))
    coordinator = app.state.pool_coordinator
    pool_store = app.state.pool_store

    # Plug in a custom enhancer AND a custom detector dynamically
    app.state.enhancer_registry.register_callable(
        enhancer_id="custom_gain_v1",
        display_name="Custom Linear Gain Model",
        fn=lambda img, params: np.clip(img.astype(np.float32) * float(params.get("gain", 2.2)), 0, 255).astype(np.uint8),
        default_params={"gain": 2.2},
    )
    custom_model = ModelEntry(
        model_id="custom-det-v1",
        task="disaster",
        framework="custom",
        classes=["survivor", "fire_hotspot"],
    )
    app.state.detection_service.register_callable_detector(
        custom_model,
        lambda image, model, fidx, ts, conf: [
            Detection(
                detection_id=f"custom-{fidx}",
                frame_index=fidx,
                timestamp_sec=ts,
                class_id=1,
                class_name="fire_hotspot",
                confidence=0.93,
                bbox=BoundingBox(x1=20, y1=40, x2=60, y2=80),
                model_id=model.model_id,
            )
        ],
    )

    video = _write_dark_drone_mp4(tmp_path / "stream.mp4", frames=5)
    ingested = coordinator.ingest_mission(
        source_path=video,
        name="Concurrent Pool Test",
        task_id="disaster",
        sample_fps=2.0,
    )
    mission_id = ingested["mission_id"]

    # Launch slow-ish enhancement producer and immediately attach detection consumer to its Result Pool
    enh_run = coordinator.start_enhancement_run(
        mission_id=mission_id,
        enhancer_id="custom_gain_v1",
        per_frame_delay_sec=0.05,
    )
    det_run = coordinator.start_detection_run(
        mission_id=mission_id,
        enhancement_run_id=enh_run["enhancement_run_id"],
        task_id="disaster",
        detector_model_id="custom-det-v1",
        sync_to_knowledge=True,
        poll_interval_sec=0.01,
    )

    coordinator.wait_for_runs([enh_run["enhancement_run_id"], det_run["detection_run_id"]])
    status = pool_store.get_pool_status(mission_id, event_limit=100)

    assert status["enhancement_runs"][0]["status"] == "completed"
    assert status["detection_runs"][0]["status"] == "completed"
    assert status["detection_runs"][0]["total_detections"] == status["raw_frame_count"]

    # Verify producer and consumer ran concurrently: first frame_detected happened before producer run_completed
    event_types = [(e["stage"], e["event_type"]) for e in status["events"]]
    first_detected_idx = event_types.index(("detection", "frame_detected"))
    producer_done_idx = event_types.index(("enhancement", "run_completed"))
    assert first_detected_idx < producer_done_idx


def test_pool_api_multi_enhancer_comparison_and_independent_triggers(tmp_path: Path) -> None:
    app = create_app(_test_settings(tmp_path))
    client = TestClient(app)

    enhancers = client.get("/api/v1/enhancers").json()
    assert len(enhancers) >= 5

    # Register a new custom parameterized enhancer via REST API
    reg_enh = client.post(
        "/api/v1/enhancers/register",
        json={
            "enhancer_id": "zero_dce_strong",
            "display_name": "Zero-DCE Strong (8 iters)",
            "provider": "builtin",
            "algorithm": "zero_dce_curve",
            "default_params": {"iterations": 8, "alpha_strength": 0.95},
        },
    )
    assert reg_enh.status_code == 200

    # Register a second detector model via REST API
    reg_det = client.post(
        "/api/v1/models/register",
        json={
            "model_id": "disaster-alt-detector",
            "task": "disaster",
            "provider": "local",
            "framework": "ultralytics",
            "classes": ["survivor", "damaged_structure", "flooded_zone", "fire_hotspot", "rescue_vehicle"],
        },
    )
    assert reg_det.status_code == 200

    video = _write_dark_drone_mp4(tmp_path / "compare.mp4", frames=3)
    with video.open("rb") as vf:
        resp = client.post(
            "/api/v1/pool/missions",
            data={
                "name": "Multi-Enhancer Night Comparison",
                "task": "disaster",
                "enhancer_ids": "passthrough,retinex_tapetum,clahe_local_contrast,zero_dce_strong",
                "sample_fps": "2.0",
                "wait": "true",
            },
            files={"media": ("compare.mp4", vf, "video/mp4")},
        )
    assert resp.status_code == 200, resp.text
    launched = resp.json()
    mission_id = launched["mission_id"]
    assert len(launched["enhancement_runs"]) == 4
    assert len(launched["detection_runs"]) == 4

    # Independently trigger a 5th enhancer on the SAME existing raw Frame Pool (no re-upload!)
    extra_enh = client.post(
        f"/api/v1/pool/missions/{mission_id}/enhancements",
        json={
            "enhancer_id": "gamma_hdr_fusion",
            "auto_detect_task": "disaster",
            "wait": True,
        },
    )
    assert extra_enh.status_code == 200, extra_enh.text
    extra_enh_run_id = extra_enh.json()["enhancement_run"]["enhancement_run_id"]

    # Independently trigger the 2nd detection model on that enhancement run's Result Pool
    extra_det = client.post(
        f"/api/v1/pool/missions/{mission_id}/detections",
        json={
            "enhancement_run_id": extra_enh_run_id,
            "task": "disaster",
            "detector_model_id": "disaster-alt-detector",
            "wait": True,
        },
    )
    assert extra_det.status_code == 200, extra_det.text
    assert extra_det.json()["status"] == "completed"

    # Fetch full side-by-side comparison across all 5 enhancement models
    comp = client.get(f"/api/v1/pool/missions/{mission_id}/compare?frame_index=0").json()
    assert len(comp["enhancements"]) == 5
    enhancer_ids_seen = {e["enhancer_id"] for e in comp["enhancements"]}
    assert enhancer_ids_seen == {
        "passthrough",
        "retinex_tapetum",
        "clahe_local_contrast",
        "zero_dce_strong",
        "gamma_hdr_fusion",
    }

    # Verify every enhanced image and annotated detection image is servable as PNG
    assert client.get(comp["raw_frame"]["raw_image_url"]).status_code == 200
    for entry in comp["enhancements"]:
        assert entry["status"] == "completed"
        assert entry["frame_metrics"] is not None
        assert client.get(entry["enhanced_image_url"]).headers["content-type"] == "image/png"
        assert len(entry["detection_runs"]) >= 1
        ann_url = entry["detection_runs"][0]["annotated_image_url"]
        assert client.get(ann_url).headers["content-type"] == "image/png"

    # Q&A works seamlessly over the primary synced pool run
    qa = client.post(
        "/api/v1/qa/ask",
        json={"mission_id": mission_id, "question": "Hangi tespitler var?"},
    )
    assert qa.status_code == 200
    assert qa.json()["grounded"] is True


def test_failed_primary_enhancer_cannot_publish_completed_mission(tmp_path: Path) -> None:
    app = create_app(_test_settings(tmp_path))
    coordinator = app.state.pool_coordinator
    pool_store = app.state.pool_store

    def fail(image, params):
        raise RuntimeError("test enhancement failure")

    app.state.enhancer_registry.register_callable(
        enhancer_id="failing", display_name="Failing enhancer", fn=fail
    )
    video = _write_dark_drone_mp4(tmp_path / "failure.mp4", frames=3)
    mission_id = coordinator.ingest_mission(
        source_path=video, name="Failure test", task_id="disaster", sample_fps=2.0
    )["mission_id"]
    er = coordinator.start_enhancement_run(mission_id=mission_id, enhancer_id="failing")
    dr = coordinator.start_detection_run(
        mission_id=mission_id, enhancement_run_id=er["enhancement_run_id"],
        task_id="disaster", sync_to_knowledge=True,
    )
    coordinator.wait_for_runs([er["enhancement_run_id"], dr["detection_run_id"]])
    assert pool_store.get_enhancement_run(er["enhancement_run_id"])["status"] == "failed"
    det = pool_store.get_detection_run(dr["detection_run_id"])
    assert det["status"] == "failed"
    assert "test enhancement failure" in det["error_message"]
    assert app.state.store.get_mission(mission_id).status == "failed"
    assert not app.state.store.get_mission_frames(mission_id)
    extra = coordinator.start_enhancement_run(mission_id=mission_id, enhancer_id="passthrough")
    secondary = coordinator.start_detection_run(
        mission_id=mission_id, enhancement_run_id=extra["enhancement_run_id"],
        task_id="disaster", sync_to_knowledge=False,
    )
    coordinator.wait_for_runs([extra["enhancement_run_id"], secondary["detection_run_id"]])
    assert pool_store.get_detection_run(secondary["detection_run_id"])["status"] == "completed"
    assert app.state.store.get_mission(mission_id).status == "failed"
