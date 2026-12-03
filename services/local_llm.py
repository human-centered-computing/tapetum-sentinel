"""Clean Python import bridge for the hyphenated `services/local-llm/` module directory."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

_LOCAL_LLM_DIR = Path(__file__).resolve().parent / "local-llm"


def _load_module(alias: str, filename: str) -> ModuleType:
    if alias in sys.modules:
        return sys.modules[alias]
    path = _LOCAL_LLM_DIR / filename
    spec = importlib.util.spec_from_file_location(alias, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


_ollama_mod = _load_module("services._local_llm_ollama_client", "ollama_client.py")
_rag_mod = _load_module("services._local_llm_rag", "rag.py")

OllamaClient = _ollama_mod.OllamaClient
LocalLLMRAGService = _rag_mod.LocalLLMRAGService

__all__ = ["LocalLLMRAGService", "OllamaClient"]
