"""Standalone FastAPI microservice for Local LLM / RAG Evidence Question Answering."""

from __future__ import annotations

from fastapi import FastAPI

from services.common.config import Settings
from services.common.contracts import AnswerResponse, QuestionRequest
from services.knowledge.store import KnowledgeStore
from services.local_llm import LocalLLMRAGService, OllamaClient

settings = Settings.from_env()
settings.ensure_directories()
store = KnowledgeStore(settings.db_path)
ollama = OllamaClient(
    base_url=settings.ollama_base_url,
    model=settings.ollama_model,
    timeout_seconds=settings.ollama_timeout_seconds,
)
rag_service = LocalLLMRAGService(store=store, ollama_client=ollama)

app = FastAPI(title="Tapetum Sentinel Local LLM RAG Service", version="0.2.0")


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "local-llm",
        "ollama_reachable": ollama.is_available(),
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_endpoint(request: QuestionRequest) -> AnswerResponse:
    return rag_service.answer(request)
