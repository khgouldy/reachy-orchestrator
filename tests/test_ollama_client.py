"""Tests for OllamaClient."""

import base64

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

import httpx

from orchestrator.services.ollama_client import OllamaClient


@pytest.fixture
def mock_http_client():
    """Create a mock httpx.AsyncClient."""
    return AsyncMock(spec=httpx.AsyncClient)


@pytest.fixture
def client(mock_http_client):
    """Create an OllamaClient with a mocked HTTP client."""
    c = OllamaClient(base_url="http://localhost:11434")
    c._client = mock_http_client
    return c


def _make_response(json_data=None, status_code=200, content=b""):
    """Helper to create a mock httpx.Response."""
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.content = content
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "error", request=MagicMock(), response=resp
        )
    return resp


class TestChat:
    """Test the chat() method."""

    async def test_sends_correct_request_format(self, client, mock_http_client):
        mock_http_client.post.return_value = _make_response(
            json_data={"message": {"content": "Hello back!"}}
        )

        result = await client.chat("qwen3:8b", [{"role": "user", "content": "Hello"}])

        assert result == "Hello back!"
        mock_http_client.post.assert_awaited_once()
        call_args = mock_http_client.post.call_args
        assert call_args[0][0] == "/api/chat"
        payload = call_args[1]["json"]
        assert payload["model"] == "qwen3:8b"
        assert payload["stream"] is False
        assert payload["messages"] == [{"role": "user", "content": "Hello"}]

    async def test_includes_images_when_provided(self, client, mock_http_client):
        mock_http_client.post.return_value = _make_response(
            json_data={"message": {"content": "I see a cat."}}
        )

        image_bytes = b"\xff\xd8\xff\xe0fake-jpeg-data"
        result = await client.chat(
            "kimi-vl", [{"role": "user", "content": "What is this?"}], images=[image_bytes]
        )

        assert result == "I see a cat."
        call_payload = mock_http_client.post.call_args[1]["json"]
        last_msg = call_payload["messages"][-1]
        assert "images" in last_msg
        expected_b64 = base64.b64encode(image_bytes).decode()
        assert last_msg["images"] == [expected_b64]

    async def test_does_not_mutate_original_messages(self, client, mock_http_client):
        mock_http_client.post.return_value = _make_response(
            json_data={"message": {"content": "ok"}}
        )

        original_messages = [{"role": "user", "content": "test"}]
        await client.chat("model", original_messages, images=[b"img"])

        # The original list should not have an "images" key added
        assert "images" not in original_messages[0]

    async def test_raises_on_http_error(self, client, mock_http_client):
        mock_http_client.post.return_value = _make_response(status_code=500)

        with pytest.raises(httpx.HTTPStatusError):
            await client.chat("model", [{"role": "user", "content": "hi"}])


class TestListModels:
    """Test the list_models() method."""

    async def test_parses_response_correctly(self, client, mock_http_client):
        mock_http_client.get.return_value = _make_response(
            json_data={
                "models": [
                    {"name": "qwen3:8b", "size": 5000000},
                    {"name": "llava:7b", "size": 4000000},
                ]
            }
        )

        models = await client.list_models()

        assert models == ["qwen3:8b", "llava:7b"]
        mock_http_client.get.assert_awaited_once_with("/api/tags")

    async def test_returns_empty_list_on_error(self, client, mock_http_client):
        mock_http_client.get.side_effect = httpx.ConnectError("Connection refused")

        models = await client.list_models()

        assert models == []

    async def test_returns_empty_list_when_no_models_key(self, client, mock_http_client):
        mock_http_client.get.return_value = _make_response(json_data={})

        models = await client.list_models()

        assert models == []

    async def test_returns_empty_list_on_http_error(self, client, mock_http_client):
        mock_http_client.get.return_value = _make_response(status_code=500)

        models = await client.list_models()

        assert models == []


class TestIsAvailable:
    """Test the is_available() method."""

    async def test_returns_true_when_reachable(self, client, mock_http_client):
        mock_http_client.get.return_value = _make_response(status_code=200)

        result = await client.is_available()

        assert result is True

    async def test_returns_false_on_connection_error(self, client, mock_http_client):
        mock_http_client.get.side_effect = httpx.ConnectError("Connection refused")

        result = await client.is_available()

        assert result is False

    async def test_returns_false_on_non_200_status(self, client, mock_http_client):
        mock_http_client.get.return_value = _make_response(status_code=503)

        result = await client.is_available()

        assert result is False


class TestClose:
    """Test resource cleanup."""

    async def test_close_calls_aclose(self, client, mock_http_client):
        await client.close()
        mock_http_client.aclose.assert_awaited_once()
