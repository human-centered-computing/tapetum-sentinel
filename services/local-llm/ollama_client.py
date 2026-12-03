"""Local Ollama HTTP client with offline health probing and strict timeout handling."""

from __future__ import annotations

import httpx


class OllamaClient:
    """Thin client for a local Ollama daemon (offline-capable, no external API calls)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:3b",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=min(2.0, self.timeout_seconds))
            return response.status_code == 200
        except Exception:
            return False

    def chat(self, system_prompt: str, user_prompt: str, model: str | None = None) -> str | None:
        target_model = model or self.model
        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": target_model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "options": {"temperature": 0.1},
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            content = (payload.get("message") or {}).get("content", "").strip()
            return content or None
        except Exception:
            return None
