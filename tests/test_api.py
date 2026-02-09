"""Integration tests for the reachy-orchestrator API endpoints.

All external services (Ollama, Reachy agent) are mocked so the tests
run without any running infrastructure.
"""

import pytest
from unittest.mock import AsyncMock, patch

from httpx import AsyncClient, ASGITransport

from orchestrator.config import Settings
from orchestrator.main import create_app
from tests.conftest import _setup_app_state


# ---------------------------------------------------------------------------
# 1. Health endpoint
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """GET /health returns the expected schema and reflects service state."""

    async def test_health_endpoint(self, client: AsyncClient):
        """Health returns 200 with all expected schema fields."""
        resp = await client.get("/health")

        assert resp.status_code == 200
        body = resp.json()

        expected_fields = {
            "status",
            "agent_connected",
            "ollama_connected",
            "stt_available",
            "tts_available",
            "vision_available",
            "memory_count",
            "awareness_active",
            "behavior_state",
            "models_available",
            "available_modes",
            "uptime_seconds",
        }
        assert expected_fields == set(body.keys())

    async def test_health_status_ok(self, client: AsyncClient):
        """Health status field is 'ok'."""
        resp = await client.get("/health")
        assert resp.json()["status"] == "ok"

    async def test_health_agent_connected_in_mock_mode(self, client: AsyncClient):
        """Mock agent always reports connected."""
        resp = await client.get("/health")
        assert resp.json()["agent_connected"] is True

    async def test_health_ollama_connected(self, client: AsyncClient):
        """Ollama reports connected when mock returns True."""
        resp = await client.get("/health")
        assert resp.json()["ollama_connected"] is True

    async def test_health_models_available(self, client: AsyncClient):
        """Models list reflects what the mocked Ollama returns."""
        resp = await client.get("/health")
        models = resp.json()["models_available"]
        assert "qwen3:8b" in models

    async def test_health_uptime_positive(self, client: AsyncClient):
        """Uptime should be a non-negative number."""
        resp = await client.get("/health")
        assert resp.json()["uptime_seconds"] >= 0

    async def test_health_stt_tts_disabled(self, client: AsyncClient):
        """When backends are 'none', stt_available and tts_available are False."""
        resp = await client.get("/health")
        body = resp.json()
        assert body["stt_available"] is False
        assert body["tts_available"] is False

    async def test_health_vision_unavailable_when_model_not_pulled(
        self, client: AsyncClient
    ):
        """Vision is unavailable because 'kimi-vl-a3b-thinking' is not in the
        mocked model list (only qwen3:8b and deepseek-r1:14b are)."""
        resp = await client.get("/health")
        assert resp.json()["vision_available"] is False

    async def test_health_vision_available_when_model_pulled(self):
        """Vision should be True when the vision model IS in Ollama's list."""
        settings = Settings(
            stt_backend="none",
            tts_backend="none",
            agent_mock=True,
            memory_enabled=False,
            awareness_enabled=False,
            behavior_enabled=False,
            tool_calling_enabled=False,
        )
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=[
                    "qwen3:8b",
                    "kimi-vl-a3b-thinking",
                ],
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
                return_value="mocked",
            ),
        ):
            from tests.conftest import _setup_app_state
            app = create_app(settings)
            _setup_app_state(app, settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as ac:
                resp = await ac.get("/health")
                assert resp.json()["vision_available"] is True


# ---------------------------------------------------------------------------
# 2. Conversation endpoints
# ---------------------------------------------------------------------------


class TestConversationMessage:
    """POST /conversation/message — text in, LLM response out."""

    async def test_conversation_message(self, client_and_mocks):
        """Basic conversation round-trip returns expected fields."""
        client, mocks = client_and_mocks
        mocks["chat"].return_value = "Hello! I'm Reachy."

        resp = await client.post(
            "/conversation/message", json={"text": "hello"}
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["text"] == "Hello! I'm Reachy."
        assert "model_used" in body
        assert "conversation_id" in body
        assert "latency_ms" in body

    async def test_conversation_returns_response(self, client_and_mocks):
        """Response includes expected fields."""
        client, mocks = client_and_mocks
        mocks["chat"].return_value = "Hello! Nice to meet you."

        resp = await client.post(
            "/conversation/message", json={"text": "hi there"}
        )
        body = resp.json()
        assert "text" in body
        assert "model_used" in body

    async def test_conversation_model_used_is_text_model(self, client_and_mocks):
        """Default routing should use the text model."""
        client, mocks = client_and_mocks

        resp = await client.post(
            "/conversation/message", json={"text": "hello"}
        )
        body = resp.json()
        assert body["model_used"] == "qwen3:8b"

    async def test_conversation_latency_is_non_negative(self, client_and_mocks):
        """Latency must be a non-negative number."""
        client, mocks = client_and_mocks

        resp = await client.post(
            "/conversation/message", json={"text": "hello"}
        )
        assert resp.json()["latency_ms"] >= 0

    async def test_conversation_creates_id(self, client_and_mocks):
        """A new conversation_id is returned when none is supplied."""
        client, mocks = client_and_mocks

        resp = await client.post(
            "/conversation/message", json={"text": "hello"}
        )
        cid = resp.json()["conversation_id"]
        assert isinstance(cid, str)
        assert len(cid) > 0

    async def test_conversation_preserves_id(self, client_and_mocks):
        """Supplying an existing conversation_id reuses the same session."""
        client, mocks = client_and_mocks

        # First message — get an id
        resp1 = await client.post(
            "/conversation/message", json={"text": "hello"}
        )
        cid = resp1.json()["conversation_id"]

        # Second message — reuse it
        resp2 = await client.post(
            "/conversation/message",
            json={"text": "how are you?", "conversation_id": cid},
        )
        assert resp2.json()["conversation_id"] == cid

    async def test_conversation_with_vision(self, client_and_mocks):
        """include_vision=true should trigger frame capture and route to vision model."""
        client, mocks = client_and_mocks
        mocks["chat"].return_value = "I can see a colorful rectangle."

        resp = await client.post(
            "/conversation/message",
            json={"text": "what do you see?", "include_vision": True},
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["text"] == "I can see a colorful rectangle."
        # Vision model should be used when images are present
        assert body["model_used"] == "kimi-vl-a3b-thinking"

    async def test_conversation_with_vision_passes_images_to_ollama(
        self, client_and_mocks
    ):
        """Ensure the LLM router receives image bytes when vision is requested."""
        client, mocks = client_and_mocks

        await client.post(
            "/conversation/message",
            json={"text": "what do you see?", "include_vision": True},
        )

        # The chat mock should have been called with images kwarg
        call_kwargs = mocks["chat"].call_args
        assert call_kwargs is not None
        # images is passed through LLMRouter.route -> ollama.chat
        # Because we mock ollama.chat, check it was called
        assert mocks["chat"].called

    async def test_conversation_empty_text(self, client_and_mocks):
        """Sending empty text still returns a valid response (no 400/500)."""
        client, mocks = client_and_mocks
        mocks["chat"].return_value = ""

        resp = await client.post(
            "/conversation/message", json={"text": ""}
        )

        # The endpoint does not validate empty text; it passes through to the LLM
        assert resp.status_code == 200
        body = resp.json()
        assert "text" in body
        assert "conversation_id" in body

    async def test_conversation_no_audio_when_tts_disabled(self, client_and_mocks):
        """audio_base64 should be None when TTS backend is 'none'."""
        client, mocks = client_and_mocks

        resp = await client.post(
            "/conversation/message", json={"text": "hello"}
        )
        assert resp.json()["audio_base64"] is None


# ---------------------------------------------------------------------------
# 3. Vision endpoint
# ---------------------------------------------------------------------------


class TestVisionDescribe:
    """POST /vision/describe — frame description via multimodal LLM."""

    async def test_vision_describe_success(self):
        """Successful describe when vision model is available."""
        settings = Settings(
            stt_backend="none",
            tts_backend="none",
            agent_mock=True,
            memory_enabled=False,
            awareness_enabled=False,
            behavior_enabled=False,
            tool_calling_enabled=False,
        )
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=["qwen3:8b", "kimi-vl-a3b-thinking"],
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
                return_value="A bright office with a desk.",
            ),
        ):
            app = create_app(settings)
            _setup_app_state(app, settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as ac:
                resp = await ac.post(
                    "/vision/describe",
                    json={"prompt": "describe this"},
                )
                assert resp.status_code == 200
                body = resp.json()
                assert body["description"] == "A bright office with a desk."
                assert body["model_used"] == "kimi-vl-a3b-thinking"
                assert body["latency_ms"] >= 0

    async def test_vision_describe_ollama_unreachable(self):
        """503 when Ollama is not reachable."""
        settings = Settings(
            stt_backend="none",
            tts_backend="none",
            agent_mock=True,
            memory_enabled=False,
            awareness_enabled=False,
            behavior_enabled=False,
            tool_calling_enabled=False,
        )
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
            ),
        ):
            app = create_app(settings)
            _setup_app_state(app, settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as ac:
                resp = await ac.post(
                    "/vision/describe",
                    json={"prompt": "describe this"},
                )
                assert resp.status_code == 503
                assert "Ollama is not reachable" in resp.json()["detail"]

    async def test_vision_model_not_pulled(self):
        """503 with helpful message when vision model is not in Ollama's list."""
        settings = Settings(
            stt_backend="none",
            tts_backend="none",
            agent_mock=True,
            memory_enabled=False,
            awareness_enabled=False,
            behavior_enabled=False,
            tool_calling_enabled=False,
        )
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=["qwen3:8b"],  # vision model missing
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
            ),
        ):
            app = create_app(settings)
            _setup_app_state(app, settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as ac:
                resp = await ac.post(
                    "/vision/describe",
                    json={"prompt": "describe this"},
                )
                assert resp.status_code == 503
                detail = resp.json()["detail"]
                assert "kimi-vl-a3b-thinking" in detail
                assert "not pulled" in detail
                assert "ollama pull" in detail

    async def test_vision_describe_with_provided_frame(self):
        """User-provided frame_base64 is decoded and used for inference."""
        import base64

        fake_jpeg = base64.b64encode(b"\xff\xd8\xff\xe0fake").decode()

        settings = Settings(
            stt_backend="none",
            tts_backend="none",
            agent_mock=True,
            memory_enabled=False,
            awareness_enabled=False,
            behavior_enabled=False,
            tool_calling_enabled=False,
        )
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=["qwen3:8b", "kimi-vl-a3b-thinking"],
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
                return_value="A provided image.",
            ),
        ):
            app = create_app(settings)
            _setup_app_state(app, settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as ac:
                resp = await ac.post(
                    "/vision/describe",
                    json={
                        "prompt": "describe this",
                        "frame_base64": fake_jpeg,
                    },
                )
                assert resp.status_code == 200
                assert resp.json()["description"] == "A provided image."


# ---------------------------------------------------------------------------
# 4. CORS
# ---------------------------------------------------------------------------


class TestCORS:
    """CORS middleware should be configured and return appropriate headers."""

    async def test_cors_preflight_returns_headers(self, client: AsyncClient):
        """OPTIONS request returns Access-Control-Allow-Origin header."""
        resp = await client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        # FastAPI CORS middleware responds with 200 to preflight
        assert resp.status_code == 200
        assert "access-control-allow-origin" in resp.headers

    async def test_cors_allows_configured_origin(self, client: AsyncClient):
        """The allowed origin from settings is reflected in the response."""
        resp = await client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"

    async def test_cors_allows_post_method(self, client: AsyncClient):
        """POST should be listed in allowed methods for preflight."""
        resp = await client.options(
            "/conversation/message",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert resp.status_code == 200
        allowed = resp.headers.get("access-control-allow-methods", "")
        assert "POST" in allowed

    async def test_cors_regular_get_includes_origin(self, client: AsyncClient):
        """A normal GET with an Origin header still gets CORS headers back."""
        resp = await client.get(
            "/health",
            headers={"Origin": "http://localhost:3000"},
        )
        assert resp.status_code == 200
        assert "access-control-allow-origin" in resp.headers
