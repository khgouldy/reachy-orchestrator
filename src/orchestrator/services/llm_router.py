"""Routes queries to the best available LLM.

Routing logic:
1. If images provided -> vision model (kimi-vl-a3b-thinking via Ollama)
2. If complex query -> escalation model (deepseek-r1:14b via Ollama)
3. Default -> local Ollama text model (qwen3:8b)
"""

from collections.abc import AsyncIterator

import structlog

from orchestrator.config import Settings
from orchestrator.services.ollama_client import OllamaClient

logger = structlog.get_logger()


class LLMRouter:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.ollama = OllamaClient(settings.ollama_url)

    async def route(
        self,
        messages: list[dict],
        system_prompt: str = "",
        images: list[bytes] | None = None,
    ) -> tuple[str, str]:
        """
        Route to the best available model.
        Returns (response_text, model_name).
        """
        # Vision queries always go to the vision model
        if images:
            model = self.settings.ollama_vision_model
            all_messages = self._prepend_system(messages, system_prompt)
            response = await self.ollama.chat(model, all_messages, images=images)
            return response, model

        # Complex queries go to the escalation model
        if self._estimate_complexity(messages):
            model = self.settings.ollama_escalation_model
            logger.info("routing_to_escalation", model=model, reason="complex_query")
            all_messages = self._prepend_system(messages, system_prompt)
            response = await self.ollama.chat(model, all_messages)
            return response, model

        # Default: local Ollama text model
        model = self.settings.ollama_text_model
        all_messages = self._prepend_system(messages, system_prompt)
        response = await self.ollama.chat(model, all_messages)
        return response, model

    async def route_stream(
        self,
        messages: list[dict],
        system_prompt: str = "",
        images: list[bytes] | None = None,
    ) -> AsyncIterator[tuple[str, str]]:
        """Stream tokens from the best available model.

        Same routing logic as ``route()`` but yields ``(token, model_name)``
        tuples as they arrive from Ollama.
        """
        if images:
            model = self.settings.ollama_vision_model
        elif self._estimate_complexity(messages):
            model = self.settings.ollama_escalation_model
            logger.info("routing_to_escalation_stream", model=model, reason="complex_query")
        else:
            model = self.settings.ollama_text_model

        all_messages = self._prepend_system(messages, system_prompt)
        async for token in self.ollama.chat_stream(model, all_messages, images=images):
            yield token, model

    def _prepend_system(self, messages: list[dict], system_prompt: str) -> list[dict]:
        if not system_prompt:
            return messages
        return [{"role": "system", "content": system_prompt}] + messages

    def _estimate_complexity(self, messages: list[dict]) -> bool:
        """Heuristic: route complex queries to the escalation model.

        Simple keyword + length based for now. This is a good place
        to plug in a more sophisticated classifier later.
        """
        if not messages:
            return False
        last_msg = messages[-1].get("content", "")

        complexity_keywords = [
            "analyze", "compare", "explain in detail", "step by step",
            "write code", "debug", "multi-step", "plan", "summarize",
            "research", "pros and cons",
        ]
        word_count = len(last_msg.split())
        has_keywords = any(kw in last_msg.lower() for kw in complexity_keywords)

        return word_count > 100 or has_keywords

    async def close(self):
        await self.ollama.close()
