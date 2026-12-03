"""Evidence-backed Local LLM / RAG question answering service.

Translates natural-language questions into deterministic retrieval tool calls over
KnowledgeStore, formats verified evidence citations, and optionally synthesizes a
natural-language answer using a local Ollama LLM with strict grounding rules.
"""

from __future__ import annotations

import json
import re
from typing import Any

from services.common.contracts import (
    AnswerResponse,
    EvidenceCitation,
    QuestionRequest,
)
from services.knowledge.store import KnowledgeStore

CLASS_SYNONYMS: dict[str, tuple[str, ...]] = {
    "person": ("person", "people", "human", "insan", "kişi", "kisi", "yaya", "personel"),
    "survivor": ("survivor", "kazazede", "kurtarılan", "yaralı", "yarali", "canlı", "canli"),
    "vehicle": ("vehicle", "car", "truck", "araç", "arac", "otomobil", "kamyon", "vasıta"),
    "rescue_vehicle": ("rescue", "ambulance", "kurtarma", "ambulans", "itfaiye"),
    "building": ("building", "structure", "bina", "yapı", "yapi"),
    "damaged_structure": ("damaged", "collapse", "rubble", "hasarlı", "hasarli", "enkaz", "yıkık"),
    "fire_hotspot": ("fire", "flame", "hotspot", "smoke", "yangın", "yangin", "alev", "ısı"),
    "flooded_zone": ("flood", "water", "sel", "su baskını", "su baskini", "taşkın"),
    "water_craft": ("boat", "ship", "tekne", "gemi"),
    "stressed_crop": ("crop", "plant", "ekin", "ürün", "stres", "bitki"),
    "irrigation_leak": ("irrigation", "leak", "sulama", "sızıntı", "sizinti"),
    "livestock": ("livestock", "cattle", "sheep", "hayvan", "sürü", "suru"),
    "tractor": ("tractor", "traktör", "traktor"),
    "perimeter_breach": ("breach", "intrusion", "ihlal", "sınır", "sinir"),
    "unattended_object": ("unattended", "bag", "package", "sahipsiz", "paket"),
    "light_source": ("light", "flash", "ışık", "isik", "fener"),
    "anomaly": ("anomaly", "anomali", "olağandışı"),
}

TURKISH_MARKERS = (
    "kaç",
    "kac",
    "nerede",
    "ne zaman",
    "hangi",
    "tespit",
    "özet",
    "ozet",
    "göster",
    "goster",
    "var mı",
    "var mi",
    "araç",
    "arac",
    "yangın",
    "yangin",
    "insan",
    "kare",
    "iz",
)

GROUNDED_SYSTEM_PROMPT = (
    "You are Tapetum Sentinel's offline evidence-backed video analyst. "
    "Answer ONLY from the provided structured database facts and evidence citations. "
    "Never invent objects, counts, timestamps, or GPS coordinates. "
    "Always reference specific frame numbers, timestamps (seconds), track IDs, and GPS "
    "coordinates when available. Respond in the same language as the user's question."
)


class LocalLLMRAGService:
    """Translates natural-language questions into KnowledgeStore tool calls + grounded answers."""

    def __init__(self, store: KnowledgeStore, ollama_client: Any | None = None) -> None:
        self.store = store
        self.ollama_client = ollama_client

    def answer(self, request: QuestionRequest) -> AnswerResponse:
        question = request.question.strip()
        is_tr = self._detect_turkish(question)
        mission_id = request.mission_id

        # If no mission_id specified, target the most recent mission if one exists
        if mission_id is None:
            missions = self.store.list_missions(limit=1)
            if missions:
                mission_id = missions[0].mission_id

        tool_calls: list[dict[str, Any]] = []
        analytics: dict[str, Any] = {}
        if mission_id:
            analytics = self.store.get_mission_analytics(mission_id)
            tool_calls.append(
                {
                    "tool": "get_mission_analytics",
                    "args": {"mission_id": mission_id},
                    "found": bool(analytics),
                }
            )

        target_class = self._extract_target_class(question, analytics)
        track_id = self._extract_track_id(question)
        time_window = self._extract_time_window(question)

        citations: list[EvidenceCitation] = []
        if target_class or track_id is not None or time_window is not None:
            query_args = {
                "mission_id": mission_id,
                "class_name": target_class,
                "track_id": track_id,
                "start_time": time_window[0] if time_window else None,
                "end_time": time_window[1] if time_window else None,
                "limit": request.max_citations,
            }
            citations = self.store.query_detections(**query_args)
            tool_calls.append(
                {
                    "tool": "query_detections",
                    "args": query_args,
                    "result_count": len(citations),
                }
            )

        if not citations:
            citations = self.store.search_evidence(
                question, mission_id=mission_id, limit=request.max_citations
            )
            tool_calls.append(
                {
                    "tool": "search_evidence",
                    "args": {"query_text": question, "mission_id": mission_id},
                    "result_count": len(citations),
                }
            )

        if not citations and mission_id:
            citations = self.store.query_detections(
                mission_id=mission_id, limit=request.max_citations
            )
            tool_calls.append(
                {
                    "tool": "query_detections_fallback",
                    "args": {"mission_id": mission_id, "limit": request.max_citations},
                    "result_count": len(citations),
                }
            )

        tracks = self.store.get_tracks(mission_id, primary_class=target_class) if mission_id else []
        if mission_id:
            tool_calls.append(
                {
                    "tool": "get_tracks",
                    "args": {"mission_id": mission_id, "primary_class": target_class},
                    "result_count": len(tracks),
                }
            )

        # Attempt local Ollama synthesis if requested and available
        if request.use_local_llm and self.ollama_client is not None:
            evidence_bundle = self._build_evidence_prompt(
                question=question,
                analytics=analytics,
                citations=citations,
                tracks=[t.model_dump() for t in tracks[:10]],
            )
            llm_text = self.ollama_client.chat(GROUNDED_SYSTEM_PROMPT, evidence_bundle)
            if llm_text:
                return AnswerResponse(
                    question=question,
                    mission_id=mission_id,
                    answer=llm_text,
                    engine="ollama",
                    model=getattr(self.ollama_client, "model", "ollama"),
                    citations=citations,
                    tool_calls=tool_calls,
                    grounded=True,
                )

        # Offline deterministic evidence-backed answer synthesis
        answer_text = self._synthesize_offline_answer(
            question=question,
            analytics=analytics,
            citations=citations,
            tracks=tracks,
            target_class=target_class,
            track_id=track_id,
            is_tr=is_tr,
        )
        return AnswerResponse(
            question=question,
            mission_id=mission_id,
            answer=answer_text,
            engine="offline_grounded_synthesizer",
            model="tapetum-rag-v1",
            citations=citations,
            tool_calls=tool_calls,
            grounded=True,
        )

    @staticmethod
    def _detect_turkish(text: str) -> bool:
        lower = text.lower()
        if any(ch in lower for ch in "ğüşıöç"):
            return True
        return any(marker in lower for marker in TURKISH_MARKERS)

    @staticmethod
    def _extract_target_class(question: str, analytics: dict[str, Any]) -> str | None:
        lower = question.lower()
        present_classes = list((analytics.get("mission") or {}).get("class_counts", {}).keys())
        for cls_name in present_classes:
            if cls_name.lower() in lower or cls_name.replace("_", " ").lower() in lower:
                return cls_name

        for canonical, keywords in CLASS_SYNONYMS.items():
            if any(re.search(rf"\b{re.escape(kw)}\b", lower) or kw in lower for kw in keywords):
                if not present_classes or canonical in present_classes:
                    return canonical
                # If user asked for a class not in mission, still return canonical so answer states 0 accurately
                return canonical
        return None

    @staticmethod
    def _extract_track_id(question: str) -> int | None:
        match = re.search(r"(?:track|iz|takip)\s*#?\s*(\d+)", question, re.IGNORECASE)
        return int(match.group(1)) if match else None

    @staticmethod
    def _extract_time_window(question: str) -> tuple[float, float] | None:
        match = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:s|sec|sn)?\s*(?:-|to|ile|arasında)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|sn)?",
            question,
            re.IGNORECASE,
        )
        if not match:
            return None
        start, end = float(match.group(1)), float(match.group(2))
        return (min(start, end), max(start, end))

    @staticmethod
    def _build_evidence_prompt(
        *,
        question: str,
        analytics: dict[str, Any],
        citations: list[EvidenceCitation],
        tracks: list[dict[str, Any]],
    ) -> str:
        payload = {
            "question": question,
            "mission_analytics": analytics,
            "tracks": tracks,
            "evidence_citations": [c.model_dump() for c in citations],
        }
        return (
            "Answer the user question strictly using the following verified evidence JSON:\n"
            + json.dumps(payload, indent=2)
        )

    @staticmethod
    def _synthesize_offline_answer(
        *,
        question: str,
        analytics: dict[str, Any],
        citations: list[EvidenceCitation],
        tracks: list[Any],
        target_class: str | None,
        track_id: int | None,
        is_tr: bool,
    ) -> str:
        if not analytics:
            return (
                "Henüz analiz edilmiş bir görev kaydı bulunamadı. Önce bir video veya görüntü yükleyip analiz edin."
                if is_tr
                else "No analyzed missions were found in the local knowledge base yet. Upload and analyze a video or image first."
            )

        mission = analytics["mission"]
        class_counts: dict[str, int] = mission.get("class_counts") or {}
        track_counts: dict[str, int] = analytics.get("unique_tracks_by_class") or {}
        enh = analytics.get("enhancement_summary") or {}

        lines: list[str] = []
        if is_tr:
            lines.append(
                f"Görev '{mission['name']}' (görev tipi: {mission['task']}, model: {mission['model_id']}@{mission['model_revision']}) "
                f"için toplam {mission['total_frames']} kare analiz edildi; {mission['total_detections']} tespit ve "
                f"{mission['total_tracks']} benzersiz iz kaydedildi."
            )
            if target_class:
                cnt = class_counts.get(target_class, 0)
                t_cnt = track_counts.get(target_class, 0)
                lines.append(
                    f"Sorgulanan '{target_class}' sınıfı için {cnt} tespit ({t_cnt} benzersiz iz) bulundu."
                )
            elif track_id is not None:
                lines.append(f"İz #{track_id} için {len(citations)} kanıt kaydı bulundu.")
            elif class_counts:
                summary_str = ", ".join(f"{k}: {v}" for k, v in sorted(class_counts.items()))
                lines.append(f"Sınıf dağılımı: {summary_str}.")

            if enh.get("enhanced_frames", 0) > 0:
                lines.append(
                    f"Retinex Tapetum iyileştirmesi {enh['enhanced_frames']} karede uygulandı "
                    f"(ortalama parlaklık {enh['avg_luminance_before']:.3f} → {enh['avg_luminance_after']:.3f})."
                )

            if citations:
                lines.append("Doğrulanmış kanıt referansları:")
                for c in citations[:5]:
                    gps_str = (
                        f", GPS ({c.geo.latitude:.5f}, {c.geo.longitude:.5f})"
                        if c.geo.latitude is not None and c.geo.longitude is not None
                        else ""
                    )
                    alt_str = f", irtifa {c.geo.altitude_m:.1f}m" if c.geo.altitude_m is not None else ""
                    lines.append(
                        f"- Kare #{c.frame_index} (t={c.timestamp_sec:.2f}s): {c.class_name} "
                        f"[iz #{c.track_id}, güven {c.confidence:.2f}{gps_str}{alt_str}]"
                    )
            else:
                lines.append("Bu sorguyla eşleşen bir tespit kanıtı bulunamadı.")
        else:
            lines.append(
                f"Mission '{mission['name']}' (task: {mission['task']}, model: {mission['model_id']}@{mission['model_revision']}) "
                f"analyzed {mission['total_frames']} frame(s) with {mission['total_detections']} detection(s) across "
                f"{mission['total_tracks']} persistent track(s)."
            )
            if target_class:
                cnt = class_counts.get(target_class, 0)
                t_cnt = track_counts.get(target_class, 0)
                lines.append(
                    f"For class '{target_class}': {cnt} detection(s) across {t_cnt} unique track(s)."
                )
            elif track_id is not None:
                lines.append(f"Track #{track_id} has {len(citations)} supporting evidence record(s).")
            elif class_counts:
                summary_str = ", ".join(f"{k}: {v}" for k, v in sorted(class_counts.items()))
                lines.append(f"Detected classes: {summary_str}.")

            if enh.get("enhanced_frames", 0) > 0:
                lines.append(
                    f"Retinex Tapetum enhancement improved {enh['enhanced_frames']} frame(s) "
                    f"(mean luminance {enh['avg_luminance_before']:.3f} -> {enh['avg_luminance_after']:.3f})."
                )

            if citations:
                lines.append("Verified evidence citations:")
                for c in citations[:5]:
                    gps_str = (
                        f", GPS ({c.geo.latitude:.5f}, {c.geo.longitude:.5f})"
                        if c.geo.latitude is not None and c.geo.longitude is not None
                        else ""
                    )
                    alt_str = f", alt {c.geo.altitude_m:.1f}m" if c.geo.altitude_m is not None else ""
                    lines.append(
                        f"- Frame #{c.frame_index} (t={c.timestamp_sec:.2f}s): {c.class_name} "
                        f"[track #{c.track_id}, conf {c.confidence:.2f}{gps_str}{alt_str}]"
                    )
            else:
                lines.append("No matching detection evidence was found for this query.")

        return "\n".join(lines)
