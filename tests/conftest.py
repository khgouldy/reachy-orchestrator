"""Shared fixtures for orchestrator integration tests."""

import pytest
from unittest.mock import AsyncMock, patch

from httpx import AsyncClient, ASGITransport

from orchestrator.config import Settings
from orchestrator.main import create_app


@pytest.fixture()
def test_settings() -> Settings:
    """Settings with STT/TTS disabled and agent mocked for fast tests."""
    return Settings(
        stt_backend="none",
        tts_backend="none",
        agent_mock=True,
        ollama_url="http://localhost:11434",
    )


@pytest.fixture()
def mock_ollama():
    """Patch OllamaClient methods so no real Ollama server is needed.

    Yields a dict of AsyncMock objects keyed by method name so individual
    tests can override return values.
    """
    with (
        patch(
            "orchestrator.services.ollama_client.OllamaClient.chat",
            new_callable=AsyncMock,
        ) as mock_chat,
        patch(
            "orchestrator.services.ollama_client.OllamaClient.is_available",
            new_callable=AsyncMock,
        ) as mock_available,
        patch(
            "orchestrator.services.ollama_client.OllamaClient.list_models",
            new_callable=AsyncMock,
        ) as mock_list,
    ):
        # Sensible defaults: Ollama is reachable, text model is available
        mock_available.return_value = True
        mock_list.return_value = ["qwen3:8b", "deepseek-r1:14b"]
        mock_chat.return_value = "Hello! I'm Reachy, nice to meet you."

        yield {
            "chat": mock_chat,
            "is_available": mock_available,
            "list_models": mock_list,
        }


@pytest.fixture()
async def client(test_settings, mock_ollama):
    """Async HTTP client wired to the FastAPI app via ASGI transport.

    The app lifespan (startup/shutdown) runs automatically because
    httpx.AsyncClient honours the ASGI lifespan protocol.
    """
    app = create_app(test_settings)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture()
async def client_and_mocks(test_settings, mock_ollama):
    """Same as `client` but also exposes the mock dict for assertions.

    Usage:
        async def test_foo(client_and_mocks):
            client, mocks = client_and_mocks
            mocks["chat"].return_value = "custom response"
            resp = await client.post(...)
    """
    app = create_app(test_settings)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac, mock_ollama
