"""Async client for Ollama's /api/chat endpoint.

Supports text chat, vision (multimodal), streaming, and tool calling.
"""

import base64
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
import structlog

logger = structlog.get_logger()


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self._client = httpx.AsyncClient(base_url=base_url, timeout=120.0)

    async def chat(
        self,
        model: str,
        messages: list[dict],
        images: list[bytes] | None = None,
        tools: list[dict] | None = None,
    ) -> str:
        """Send a chat request to Ollama. Supports vision with image bytes."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],  # deep-copy dicts
            "stream": False,
        }

        if tools:
            payload["tools"] = tools

        # For vision: attach base64 images to the last user message
        if images and payload["messages"]:
            last_msg = payload["messages"][-1]
            last_msg["images"] = [base64.b64encode(img).decode() for img in images]

        start = time.monotonic()
        response = await self._client.post("/api/chat", json=payload)
        response.raise_for_status()
        result = response.json()
        elapsed = (time.monotonic() - start) * 1000

        content = result["message"]["content"]
        logger.info("ollama_chat", model=model, latency_ms=round(elapsed))
        return content

    async def chat_with_tools(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict],
        images: list[bytes] | None = None,
    ) -> dict:
        """Chat with tool calling support. Returns the full message dict
        which may contain tool_calls alongside content."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "stream": False,
            "tools": tools,
        }

        if images and payload["messages"]:
            last_msg = payload["messages"][-1]
            last_msg["images"] = [base64.b64encode(img).decode() for img in images]

        start = time.monotonic()
        response = await self._client.post("/api/chat", json=payload)
        response.raise_for_status()
        result = response.json()
        elapsed = (time.monotonic() - start) * 1000

        message = result["message"]
        has_tools = bool(message.get("tool_calls"))
        logger.info(
            "ollama_chat_tools",
            model=model,
            has_tool_calls=has_tools,
            latency_ms=round(elapsed),
        )
        return message

    async def chat_stream(
        self,
        model: str,
        messages: list[dict],
        images: list[bytes] | None = None,
    ) -> AsyncIterator[str]:
        """Stream chat tokens from Ollama.

        Yields token strings as they arrive. Each SSE line from Ollama is
        a JSON object with ``message.content``; the final chunk has
        ``"done": true``.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "stream": True,
        }

        if images and payload["messages"]:
            last_msg = payload["messages"][-1]
            last_msg["images"] = [base64.b64encode(img).decode() for img in images]

        start = time.monotonic()
        total_tokens = 0
        async with self._client.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    total_tokens += 1
                    yield token
                if chunk.get("done"):
                    break

        elapsed = (time.monotonic() - start) * 1000
        logger.info(
            "ollama_chat_stream",
            model=model,
            tokens=total_tokens,
            latency_ms=round(elapsed),
        )

    async def list_models(self) -> list[str]:
        try:
            response = await self._client.get("/api/tags")
            response.raise_for_status()
            return [m["name"] for m in response.json().get("models", [])]
        except Exception:
            return []

    async def is_available(self) -> bool:
        try:
            response = await self._client.get("/api/tags")
            return response.status_code == 200
        except Exception:
            return False

    async def close(self):
        await self._client.aclose()
