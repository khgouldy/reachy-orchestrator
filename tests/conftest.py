"""Shared fixtures for orchestrator integration tests."""

import time

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from httpx import AsyncClient, ASGITransport

from orchestrator.config import Settings
from orchestrator.main import create_app
from orchestrator.services.conversation import ConversationManager
from orchestrator.services.prompt_loader import PromptLoader


@pytest.fixture()
def test_settings() -> Settings:
    """Settings with STT/TTS disabled and agent mocked for fast tests."""
    return Settings(
        stt_backend="none",
        tts_backend="none",
        agent_mock=True,
        ollama_url="http://localhost:11434",
        memory_enabled=False,
        awareness_enabled=False,
        behavior_enabled=False,
        tool_calling_enabled=False,
        alerts_enabled=False,
        narrator_enabled=False,
        face_recognition_enabled=False,
        sound_localization_enabled=False,
        tracking_enabled=False,
    )


def _setup_app_state(app, settings):
    """Manually set up app state that would normally be set by lifespan.

    ASGITransport doesn't trigger ASGI lifespan events, so we
    initialize the minimal state needed for endpoints to work.
    """
    from orchestrator.services.llm_router import LLMRouter
    from orchestrator.services.reachy_client import ReachyClient

    app.state.start_time = time.time()
    app.state.settings = settings
    app.state.llm_router = LLMRouter(settings)
    app.state.reachy_client = ReachyClient(
        base_url=settings.agent_url, mock=settings.agent_mock,
    )
    app.state.conversation_manager = ConversationManager(
        timeout=settings.conversation_timeout,
        max_messages=settings.max_context_messages,
    )
    app.state.prompt_loader = PromptLoader()
    app.state.system_prompt = app.state.prompt_loader.get(settings.default_prompt_mode)

    # STT/TTS stubs
    stt_mock = MagicMock()
    stt_mock.is_available = False
    app.state.stt_service = stt_mock

    tts_mock = MagicMock()
    tts_mock.is_available = False
    app.state.tts_service = tts_mock

    # New services (disabled in tests)
    app.state.memory_service = None
    app.state.awareness_service = None
    app.state.behavior_engine = None
    app.state.tool_executor = None
    app.state.tool_definitions = []
    app.state.alert_service = None
    app.state.narrator_service = None
    app.state.face_service = None
    app.state.sound_localizer = None
    app.state.tracker_service = None

    # Vision service
    from orchestrator.services.vision_service import VisionService
    app.state.vision_service = VisionService(
        settings=settings,
        ollama=app.state.llm_router.ollama,
        reachy_client=app.state.reachy_client,
    )

    # Persistence stub
    persistence_mock = AsyncMock()
    persistence_mock.get_history = AsyncMock(return_value=[])
    persistence_mock.list_conversations = AsyncMock(return_value=[])
    persistence_mock.save_message = AsyncMock()
    persistence_mock.shutdown = AsyncMock()
    app.state.persistence = persistence_mock


@pytest.fixture()
def mock_ollama():
    """Patch OllamaClient methods so no real Ollama server is needed."""
    with (
        patch(
            "orchestrator.services.ollama_client.OllamaClient.chat",
            new_callable=AsyncMock,
        ) as mock_chat,
        patch(
            "orchestrator.services.ollama_client.OllamaClient.chat_with_tools",
            new_callable=AsyncMock,
        ) as mock_chat_tools,
        patch(
            "orchestrator.services.ollama_client.OllamaClient.is_available",
            new_callable=AsyncMock,
        ) as mock_available,
        patch(
            "orchestrator.services.ollama_client.OllamaClient.list_models",
            new_callable=AsyncMock,
        ) as mock_list,
    ):
        mock_available.return_value = True
        mock_list.return_value = ["qwen3:8b", "deepseek-r1:14b"]
        mock_chat.return_value = "Hello! I'm Reachy, nice to meet you."
        mock_chat_tools.return_value = {
            "content": "Hello! I'm Reachy, nice to meet you.",
            "tool_calls": [],
        }

        yield {
            "chat": mock_chat,
            "chat_with_tools": mock_chat_tools,
            "is_available": mock_available,
            "list_models": mock_list,
        }


@pytest.fixture()
async def client(test_settings, mock_ollama):
    """Async HTTP client wired to the FastAPI app."""
    app = create_app(test_settings)
    _setup_app_state(app, test_settings)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture()
async def client_and_mocks(test_settings, mock_ollama):
    """Same as `client` but also exposes the mock dict for assertions."""
    app = create_app(test_settings)
    _setup_app_state(app, test_settings)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac, mock_ollama
