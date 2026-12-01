from pathlib import Path

import av
import numpy as np
from fastapi.testclient import TestClient

from apps.api.main import create_app
from services.common.config import REPO_ROOT, Settings
from services.enhancement.app import app as enhancement_app
from services.tracking.app import app as tracking_app


def _write_synthetic_drone_mp4(path: Path) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=2)
        stream.width = 240
        stream.height = 160
        stream.pix_fmt = "yuv420p"

        for i in range(6):
            # Dark night drone footage with a moving warm target
            rgb = np.full((160, 240, 3), (12, 16, 18), dtype=np.uint8)
            x1 = 35 + i * 8
            rgb[50:82, x1 : x1 + 32] = (180, 40, 20)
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
        ollama_base_url="http://127.0.0.1:19999",  # intentionally unreachable to verify offline fallback
        ollama_model="llama3.2:3b",
        ollama_timeout_seconds=1.0,
        default_sample_fps=2.0,
        default_confidence_threshold=0.25,
        offline_mode=True,
    )


def test_full_end_to_end_video_mission_qa_and_feedback_api(tmp_path: Path) -> None:
    app = create_app(_test_settings(tmp_path))
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/").status_code == 200  # Desktop workbench HTML served

    tasks = client.get("/api/v1/tasks").json()
    assert any(t["task_id"] == "disaster" for t in tasks)

    video_path = _write_synthetic_drone_mp4(tmp_path / "night_flight.mp4")
    srt_bytes = (
        "1\n00:00:00,000 --> 00:00:01,000\n"
        "[latitude: 38.42370] [longitude: 27.14280] [rel_alt: 62.5]\n"
    ).encode("utf-8")

    with video_path.open("rb") as vf:
        resp = client.post(
            "/api/v1/missions",
            data={
                "name": "Izmir Night Drone Survey",
                "task": "disaster",
                "sample_fps": "2.0",
                "enhance": "true",
                "camera_id": "drone-eo-1",
            },
            files={
                "media": ("night_flight.mp4", vf, "video/mp4"),
                "telemetry": ("night_flight.srt", srt_bytes, "text/plain"),
            },
        )
    assert resp.status_code == 200, resp.text
    mission = resp.json()
    mission_id = mission["mission_id"]
    assert mission["source_type"] == "video"
    assert mission["total_frames"] >= 3
    assert mission["total_detections"] >= 1
    assert mission["total_tracks"] >= 1

    # Verify Retinex enhancement actually lifted night frame luminance
    frames = client.get(f"/api/v1/missions/{mission_id}/frames").json()
    assert frames[0]["enhancement_applied"] == 1
    assert frames[0]["mean_luminance_after"] > frames[0]["mean_luminance_before"]
    assert frames[0]["latitude"] == 38.4237

    # Verify all three evidence frame variants are downloadable PNGs
    for variant in ("original", "enhanced", "annotated"):
        img_resp = client.get(
            f"/api/v1/missions/{mission_id}/frames/0/image?variant={variant}"
        )
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"

    # Ask evidence-backed question (Turkish) and verify citation link works
    qa_resp = client.post(
        "/api/v1/qa/ask",
        json={
            "mission_id": mission_id,
            "question": "Yangın veya anomali nerede tespit edildi?",
            "use_local_llm": True,
        },
    )
    assert qa_resp.status_code == 200
    qa = qa_resp.json()
    assert qa["grounded"] is True
    assert qa["engine"] == "offline_grounded_synthesizer"
    assert len(qa["citations"]) >= 1
    citation_url = qa["citations"][0]["evidence_url"]
    assert client.get(citation_url).status_code == 200

    # Submit feedback -> human approve -> export YOLO dataset via API
    fb_resp = client.post(
        "/api/v1/feedback",
        json={
            "mission_id": mission_id,
            "frame_index": 0,
            "feedback_type": "missed_detection",
            "proposed_class": "survivor",
            "bbox": {"x1": 140, "y1": 70, "x2": 175, "y2": 115},
            "notes": "Thermal/visual signature near east ridge",
        },
    )
    assert fb_resp.status_code == 200
    fb = fb_resp.json()
    assert fb["status"] == "validated"

    rev_resp = client.post(
        f"/api/v1/feedback/{fb['feedback_id']}/review",
        json={
            "reviewer_id": "qa-lead",
            "decision": "approved",
            "privacy_verified": True,
            "license_verified": True,
        },
    )
    assert rev_resp.status_code == 200
    assert rev_resp.json()["status"] == "approved"

    exp_resp = client.post(
        "/api/v1/feedback/export",
        json={"task": "disaster", "dataset_version": "disaster-e2e-v1"},
    )
    assert exp_resp.status_code == 200
    exp = exp_resp.json()
    assert exp["total_samples"] == 1
    assert Path(exp["output_dir"], "data.yaml").exists()
    assert Path(exp["output_dir"], "manifest.json").exists()


def test_standalone_microservice_health_endpoints() -> None:
    from scripts.run_service import SERVICE_MAP, load_service_app

    assert set(SERVICE_MAP.keys()) == {"enhancement", "detection", "tracking", "knowledge", "local-llm"}
    assert TestClient(enhancement_app).get("/health").json()["service"] == "enhancement"
    assert TestClient(tracking_app).get("/health").json()["service"] == "tracking"
    local_llm_app, port = load_service_app("local-llm")
    assert port == 8005
    assert TestClient(local_llm_app).get("/health").json()["service"] == "local-llm"


def test_api_model_activation_and_rollback(tmp_path: Path) -> None:
    from services.common.contracts import ModelEntry

    app = create_app(_test_settings(tmp_path))
    app.state.registry.register_local_candidate(
        ModelEntry(
            model_id="disaster-v2",
            task="disaster",
            repository="human-centered-computing/tapetum-disaster",
            revision="v2",
            classes=["survivor", "damaged_structure", "flooded_zone", "fire_hotspot", "rescue_vehicle"],
        )
    )
    client = TestClient(app)

    act = client.post(
        "/api/v1/models/disaster/activate",
        json={"model_id": "disaster-v2", "approved_by": "ops-lead", "notes": "Higher recall"},
    )
    assert act.status_code == 200
    assert act.json()["active_model"] == "disaster-v2"
    assert act.json()["previous_model"] == "disaster-v1"

    rb = client.post("/api/v1/models/disaster/rollback", json={"approved_by": "ops-lead"})
    assert rb.status_code == 200
    assert rb.json()["active_model"] == "disaster-v1"
