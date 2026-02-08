"""Tests for VisionService."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from orchestrator.config import Settings
from orchestrator.services.vision_service import VisionService, DEFAULT_VISION_PROMPT


@pytest.fixture
def settings():
    return Settings(ollama_vision_model="kimi-vl-a3b-thinking")


@pytest.fixture
def mock_ollama():
    return AsyncMock()


@pytest.fixture
def mock_reachy():
    return AsyncMock()


@pytest.fixture
def vision(settings, mock_ollama, mock_reachy):
    return VisionService(
        settings=settings,
        ollama=mock_ollama,
        reachy_client=mock_reachy,
    )


class TestDescribe:
    """Test the describe() method."""

    async def test_captures_frame_from_agent_when_none_provided(self, vision, mock_reachy, mock_ollama):
        mock_reachy.capture_frame.return_value = b"\xff\xd8fake-jpeg"
        mock_ollama.chat.return_value = "A robot arm on a table."

        description, model, latency = await vision.describe()

        mock_reachy.capture_frame.assert_awaited_once()
        assert description == "A robot arm on a table."
        assert model == "kimi-vl-a3b-thinking"
        assert latency > 0.0

    async def test_uses_provided_frame_bytes(self, vision, mock_reachy, mock_ollama):
        mock_ollama.chat.return_value = "A person waving."
        frame = b"\xff\xd8\xff\xe0provided-frame"

        description, model, latency = await vision.describe(frame_bytes=frame)

        # Should NOT call capture_frame when frame_bytes provided
        mock_reachy.capture_frame.assert_not_awaited()
        assert description == "A person waving."

    async def test_returns_error_when_frame_capture_fails(self, vision, mock_reachy, mock_ollama):
        mock_reachy.capture_frame.return_value = None

        description, model, latency = await vision.describe()

        assert "Could not capture a frame" in description
        assert model == "kimi-vl-a3b-thinking"
        assert latency == 0.0
        mock_ollama.chat.assert_not_awaited()

    async def test_calls_ollama_chat_with_correct_params(self, vision, mock_reachy, mock_ollama):
        mock_ollama.chat.return_value = "Description here."
        frame = b"\xff\xd8jpeg-data"

        await vision.describe(prompt="What do you see?", frame_bytes=frame)

        mock_ollama.chat.assert_awaited_once_with(
            model="kimi-vl-a3b-thinking",
            messages=[{"role": "user", "content": "What do you see?"}],
            images=[frame],
        )

    async def test_returns_tuple_of_description_model_latency(self, vision, mock_reachy, mock_ollama):
        mock_ollama.chat.return_value = "A desk."
        frame = b"\xff\xd8"

        result = await vision.describe(frame_bytes=frame)

        assert isinstance(result, tuple)
        assert len(result) == 3
        description, model, latency = result
        assert isinstance(description, str)
        assert isinstance(model, str)
        assert isinstance(latency, float)

    async def test_uses_default_prompt_when_none_given(self, vision, mock_reachy, mock_ollama):
        mock_ollama.chat.return_value = "Something."
        frame = b"\xff\xd8"

        await vision.describe(frame_bytes=frame)

        call_args = mock_ollama.chat.call_args
        sent_messages = call_args[1]["messages"]
        assert sent_messages[0]["content"] == DEFAULT_VISION_PROMPT

    async def test_handles_ollama_exception_gracefully(self, vision, mock_reachy, mock_ollama):
        mock_ollama.chat.side_effect = Exception("Model not found")
        frame = b"\xff\xd8"

        description, model, latency = await vision.describe(frame_bytes=frame)

        assert "Vision model error" in description
        assert "Model not found" in description
        assert model == "kimi-vl-a3b-thinking"
        assert latency == 0.0

    async def test_custom_prompt_is_forwarded(self, vision, mock_reachy, mock_ollama):
        mock_ollama.chat.return_value = "Custom result."
        frame = b"\xff\xd8"

        description, _, _ = await vision.describe(
            prompt="Count the people in this image.",
            frame_bytes=frame,
        )

        call_args = mock_ollama.chat.call_args
        sent_messages = call_args[1]["messages"]
        assert sent_messages[0]["content"] == "Count the people in this image."
        assert description == "Custom result."
