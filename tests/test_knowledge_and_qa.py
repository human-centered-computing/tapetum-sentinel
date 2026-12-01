from pathlib import Path

from database.migrator import apply_migrations
from services.common.contracts import (
    BoundingBox,
    Detection,
    EnhancementMetrics,
    FrameMetadata,
    GeoMetadata,
    QuestionRequest,
    TrackSummary,
)
from services.knowledge.store import KnowledgeStore
from services.local_llm import LocalLLMRAGService


class _StubOllamaClient:
    model = "llama3.2:3b-stub"

    def chat(self, system_prompt: str, user_prompt: str, model: str | None = None) -> str:
        assert "fire_hotspot" in user_prompt
        return "Verified: 1 fire_hotspot observed at Frame #0 (t=0.00s), track #1, GPS (37.58120, 36.92340)."


def _seed_store(tmp_path: Path) -> tuple[KnowledgeStore, str]:
    db_path = tmp_path / "tapetum.db"
    first_applied = apply_migrations(db_path)
    assert len(first_applied) >= 2
    assert apply_migrations(db_path) == []  # idempotent

    store = KnowledgeStore(db_path)
    geo = GeoMetadata(latitude=37.5812, longitude=36.9234, altitude_m=52.0)
    det = Detection(
        detection_id="det-fire-001",
        frame_index=0,
        timestamp_sec=0.0,
        class_id=3,
        class_name="fire_hotspot",
        confidence=0.91,
        bbox=BoundingBox(x1=20, y1=30, x2=80, y2=90),
        track_id=1,
        model_id="disaster-v1",
        geo=geo,
        evidence_path="/tmp/frame0.png",
    )
    store.save_mission_analysis(
        mission_id="msn-qa-1",
        name="Night Ridge Patrol",
        task="disaster",
        model_id="disaster-v1",
        model_revision="main",
        source_path="/tmp/video.mp4",
        source_type="video",
        source_sha256="abc123",
        camera_id="cam-1",
        fps=1.0,
        enhanced_enabled=True,
        frames=[FrameMetadata(frame_index=0, timestamp_sec=0.0, width=320, height=240, geo=geo)],
        enhancement_metrics=[
            EnhancementMetrics(
                applied=True,
                mean_luminance_before=0.11,
                mean_luminance_after=0.44,
                contrast_before=0.06,
                contrast_after=0.22,
                processing_ms=12.4,
            )
        ],
        frame_image_paths=[{"original": "/tmp/o.png", "enhanced": "/tmp/e.png", "annotated": "/tmp/a.png"}],
        detections_per_frame=[[det]],
        tracks=[
            TrackSummary(
                track_uid="msn-qa-1-trk-1",
                mission_id="msn-qa-1",
                track_id=1,
                primary_class="fire_hotspot",
                first_frame_index=0,
                last_frame_index=0,
                first_timestamp_sec=0.0,
                last_timestamp_sec=0.0,
                detection_count=1,
                avg_confidence=0.91,
                max_confidence=0.91,
                first_geo=geo,
                last_geo=geo,
            )
        ],
    )
    return (store, "msn-qa-1")


def test_offline_rag_qa_english_and_turkish_citations(tmp_path: Path) -> None:
    store, mission_id = _seed_store(tmp_path)
    rag = LocalLLMRAGService(store=store, ollama_client=None)

    tr_resp = rag.answer(QuestionRequest(mission_id=mission_id, question="Yangın nerede tespit edildi?"))
    assert tr_resp.engine == "offline_grounded_synthesizer"
    assert tr_resp.grounded is True
    assert len(tr_resp.citations) == 1
    assert tr_resp.citations[0].class_name == "fire_hotspot"
    assert tr_resp.citations[0].geo.latitude == 37.5812
    assert "fire_hotspot" in tr_resp.answer
    assert len(tr_resp.tool_calls) >= 2

    en_resp = rag.answer(QuestionRequest(mission_id=mission_id, question="Where was fire detected on track 1?"))
    assert en_resp.citations[0].track_id == 1
    assert "Frame #0" in en_resp.answer


def test_local_ollama_adapter_receives_verified_evidence(tmp_path: Path) -> None:
    store, mission_id = _seed_store(tmp_path)
    rag = LocalLLMRAGService(store=store, ollama_client=_StubOllamaClient())

    resp = rag.answer(QuestionRequest(mission_id=mission_id, question="Summarize fire detections."))
    assert resp.engine == "ollama"
    assert resp.model == "llama3.2:3b-stub"
    assert "Frame #0" in resp.answer
    assert len(resp.citations) == 1
