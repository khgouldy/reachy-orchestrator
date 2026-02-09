"""Routes queries to the best available LLM with tool calling and context fusion.

Routing logic:
1. If images provided -> vision model (kimi-vl-a3b-thinking via Ollama)
2. If complex query -> escalation model (deepseek-r1:14b via Ollama)
3. Default -> local Ollama text model (qwen3:8b)

Tool calling: when tools are provided, uses Ollama's native function calling.
The LLM can invoke robot actions (look, express, remember) alongside text.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import structlog

from orchestrator.config import Settings
from orchestrator.services.ollama_client import OllamaClient

if TYPE_CHECKING:
    from orchestrator.services.tool_executor import ToolExecutor

logger = structlog.get_logger()


class LLMRouter:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.ollama = OllamaClient(settings.ollama_url)
        self.tool_executor: ToolExecutor | None = None

    async def route(
        self,
        messages: list[dict],
        system_prompt: str = "",
        images: list[bytes] | None = None,
        tools: list[dict] | None = None,
    ) -> tuple[str, str]:
        """Route to the best available model.
        Returns (response_text, model_name).
        """
        if images:
            model = self.settings.ollama_vision_model
            all_messages = self._prepend_system(messages, system_prompt)
            response = await self.ollama.chat(model, all_messages, images=images)
            return response, model

        if self._estimate_complexity(messages):
            model = self.settings.ollama_escalation_model
            logger.info("routing_to_escalation", model=model, reason="complex_query")
            all_messages = self._prepend_system(messages, system_prompt)
            response = await self.ollama.chat(model, all_messages)
            return response, model

        model = self.settings.ollama_text_model
        all_messages = self._prepend_system(messages, system_prompt)

        # Tool calling path: let the LLM invoke robot actions
        if tools and self.tool_executor:
            return await self._route_with_tools(model, all_messages, tools, images)

        response = await self.ollama.chat(model, all_messages)
        return response, model

    async def _route_with_tools(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict],
        images: list[bytes] | None = None,
        max_rounds: int = 3,
    ) -> tuple[str, str]:
        """Multi-round tool calling loop.

        The LLM may return tool_calls which we execute and feed back,
        continuing until the LLM returns a final text response.
        """
        current_messages = list(messages)

        for _ in range(max_rounds):
            msg = await self.ollama.chat_with_tools(
                model, current_messages, tools, images=images,
            )
            images = None  # Only send images on first round

            tool_calls = msg.get("tool_calls", [])
            content = msg.get("content", "")

            if not tool_calls:
                return content, model

            # Execute all tool calls
            current_messages.append(msg)  # Include assistant's tool request
            results = await self.tool_executor.execute_tool_calls(tool_calls)
            current_messages.extend(results)

            # If there's also text content alongside tools, capture it
            if content:
                return content, model

        # Fallback: ran out of rounds, get a final text response without tools
        final = await self.ollama.chat(model, current_messages)
        return final, model

    async def route_stream(
        self,
        messages: list[dict],
        system_prompt: str = "",
        images: list[bytes] | None = None,
    ) -> AsyncIterator[tuple[str, str]]:
        """Stream tokens from the best available model.

        Yields ``(token, model_name)`` tuples as they arrive from Ollama.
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
