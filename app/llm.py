"""LLM 客户端。走 Ollama 的 /api/chat，流式与非流式共用一套。

注意：这里没有做重试和超时兜底之外的处理，W5 再补 model routing 和缓存。
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterator

from .config import settings


class OllamaClient:
    def __init__(self, base: str | None = None, model: str | None = None) -> None:
        self.base = (base or settings.ollama_base).rstrip("/")
        self.model = model or settings.chat_model

    def _payload(self, messages: list[dict], stream: bool) -> bytes:
        return json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "stream": stream,
                "options": {"temperature": settings.chat_temperature},
            }
        ).encode()

    def chat(self, messages: list[dict], timeout: int = 120) -> str:
        req = urllib.request.Request(
            f"{self.base}/api/chat",
            data=self._payload(messages, stream=False),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode())
        return (body.get("message") or {}).get("content", "").strip()

    def stream(self, messages: list[dict], timeout: int = 120) -> Iterator[str]:
        req = urllib.request.Request(
            f"{self.base}/api/chat",
            data=self._payload(messages, stream=True),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw.decode())
                except json.JSONDecodeError:
                    continue
                piece = (obj.get("message") or {}).get("content", "")
                if piece:
                    yield piece
                if obj.get("done"):
                    break


client = OllamaClient()