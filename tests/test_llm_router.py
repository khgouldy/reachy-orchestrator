"""Tests for LLMRouter."""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from orchestrator.config import Settings
from orchestrator.services.llm_router import LLMRouter


@pytest.fixture
def settings():
    return Settings(
        ollama_text_model="qwen3:8b",
        ollama_vision_model="kimi-vl-a3b-thinking",
        ollama_escalation_model="deepseek-r1:14b",
    )


@pytest.fixture
def router(settings):
    with patch("orchestrator.services.llm_router.OllamaClient") as MockOllama:
        mock_ollama = AsyncMock()
        MockOllama.return_value = mock_ollama
        r = LLMRouter(settings)
        # Replace the ollama attribute with the mock directly
        r.ollama = mock_ollama
        yield r


class TestLLMRouterRouting:
    """Test the route() method dispatches to the correct model."""

    async def test_routes_to_vision_model_when_images_provided(self, router):
        router.ollama.chat.return_value = "I see a robot."
        messages = [{"role": "user", "content": "What is this?"}]
        images = [b"\xff\xd8\xff\xe0"]

        response, model = await router.route(messages, images=images)

        assert model == "kimi-vl-a3b-thinking"
        assert response == "I see a robot."
        router.ollama.chat.assert_awaited_once()
        call_kwargs = router.ollama.chat.call_args
        assert call_kwargs[1].get("images") == images or call_kwargs[0][2] == images

    async def test_routes_to_escalation_model_for_complex_query(self, router):
        router.ollama.chat.return_value = "Here is a detailed analysis."
        messages = [{"role": "user", "content": "Please analyze this data step by step."}]

        response, model = await router.route(messages)

        assert model == "deepseek-r1:14b"
        assert response == "Here is a detailed analysis."

    async def test_routes_to_default_text_model_for_simple_query(self, router):
        router.ollama.chat.return_value = "Hello!"
        messages = [{"role": "user", "content": "Hi there"}]

        response, model = await router.route(messages)

        assert model == "qwen3:8b"
        assert response == "Hello!"

    async def test_vision_takes_priority_over_complexity(self, router):
        """Even if query is complex, images should route to vision model."""
        router.ollama.chat.return_value = "Complex vision result."
        messages = [{"role": "user", "content": "Analyze this image step by step in detail."}]
        images = [b"\xff\xd8"]

        _, model = await router.route(messages, images=images)

        assert model == "kimi-vl-a3b-thinking"

    async def test_system_prompt_is_prepended(self, router):
        router.ollama.chat.return_value = "Response."
        messages = [{"role": "user", "content": "Hello"}]

        await router.route(messages, system_prompt="You are helpful.")

        call_args = router.ollama.chat.call_args[0]
        sent_messages = call_args[1]
        assert sent_messages[0] == {"role": "system", "content": "You are helpful."}
        assert sent_messages[1] == {"role": "user", "content": "Hello"}


class TestEstimateComplexity:
    """Test the _estimate_complexity() heuristic."""

    def test_detects_analyze_keyword(self, settings):
        router = LLMRouter(settings)
        messages = [{"role": "user", "content": "Please analyze this topic."}]
        assert router._estimate_complexity(messages) is True

    def test_detects_step_by_step_keyword(self, settings):
        router = LLMRouter(settings)
        messages = [{"role": "user", "content": "Explain step by step how this works."}]
        assert router._estimate_complexity(messages) is True

    def test_detects_compare_keyword(self, settings):
        router = LLMRouter(settings)
        messages = [{"role": "user", "content": "Compare these two approaches."}]
        assert router._estimate_complexity(messages) is True

    def test_detects_write_code_keyword(self, settings):
        router = LLMRouter(settings)
        messages = [{"role": "user", "content": "Write code that sorts a list."}]
        assert router._estimate_complexity(messages) is True

    def test_detects_debug_keyword(self, settings):
        router = LLMRouter(settings)
        messages = [{"role": "user", "content": "Debug this error."}]
        assert router._estimate_complexity(messages) is True

    def test_detects_long_messages_over_100_words(self, settings):
        router = LLMRouter(settings)
        long_text = " ".join(["word"] * 101)
        messages = [{"role": "user", "content": long_text}]
        assert router._estimate_complexity(messages) is True

    def test_short_simple_message_is_not_complex(self, settings):
        router = LLMRouter(settings)
        messages = [{"role": "user", "content": "Hello, how are you?"}]
        assert router._estimate_complexity(messages) is False

    def test_empty_messages_is_not_complex(self, settings):
        router = LLMRouter(settings)
        assert router._estimate_complexity([]) is False

    def test_message_at_exactly_100_words_is_not_complex(self, settings):
        router = LLMRouter(settings)
        text_100 = " ".join(["word"] * 100)
        messages = [{"role": "user", "content": text_100}]
        assert router._estimate_complexity(messages) is False

    def test_uses_last_message_only(self, settings):
        router = LLMRouter(settings)
        messages = [
            {"role": "user", "content": "Analyze this data."},
            {"role": "assistant", "content": "Sure thing."},
            {"role": "user", "content": "Thanks"},
        ]
        # "Thanks" has no keywords and is short
        assert router._estimate_complexity(messages) is False


class TestPrependSystem:
    """Test the _prepend_system() helper."""

    def test_adds_system_message_when_prompt_given(self, settings):
        router = LLMRouter(settings)
        messages = [{"role": "user", "content": "hi"}]
        result = router._prepend_system(messages, "You are a robot.")
        assert len(result) == 2
        assert result[0] == {"role": "system", "content": "You are a robot."}
        assert result[1] == {"role": "user", "content": "hi"}

    def test_returns_messages_unchanged_when_no_prompt(self, settings):
        router = LLMRouter(settings)
        messages = [{"role": "user", "content": "hi"}]
        result = router._prepend_system(messages, "")
        assert result is messages  # same reference, not modified

    def test_does_not_mutate_original_list(self, settings):
        router = LLMRouter(settings)
        messages = [{"role": "user", "content": "hi"}]
        result = router._prepend_system(messages, "system prompt")
        assert len(messages) == 1  # original unchanged
        assert len(result) == 2
