"""Tests for ReachyClient."""

import pytest
from unittest.mock import AsyncMock, MagicMock

import httpx

from orchestrator.services.reachy_client import ReachyClient


@pytest.fixture
def mock_client():
    return ReachyClient(base_url="http://localhost:8100", mock=True)


@pytest.fixture
def live_client():
    """Create a ReachyClient in non-mock mode with mocked httpx."""
    c = ReachyClient(base_url="http://localhost:8100", mock=False)
    c._client = AsyncMock(spec=httpx.AsyncClient)
    return c


def _make_response(json_data=None, status_code=200, content=b""):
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


class TestMockMode:
    """Test ReachyClient in mock mode (no real Pi connection)."""

    async def test_is_connected_returns_true(self, mock_client):
        result = await mock_client.is_connected()
        assert result is True

    async def test_capture_frame_returns_jpeg_bytes(self, mock_client):
        frame = await mock_client.capture_frame()
        assert isinstance(frame, bytes)
        assert len(frame) > 0
        # Should start with JPEG magic bytes
        assert frame[:2] == b"\xff\xd8"

    async def test_capture_audio_returns_empty_string(self, mock_client):
        audio = await mock_client.capture_audio(duration=3.0)
        assert audio == ""

    async def test_speak_returns_none(self, mock_client):
        result = await mock_client.speak("base64data", sample_rate=16000)
        assert result is None

    async def test_move_returns_none(self, mock_client):
        result = await mock_client.move(head={"roll": 0, "pitch": 0, "yaw": 0})
        assert result is None

    async def test_expression_returns_none(self, mock_client):
        result = await mock_client.expression("happy", intensity=0.8)
        assert result is None


class TestLiveMode:
    """Test ReachyClient in live mode with mocked httpx calls."""

    async def test_is_connected_returns_true_on_200(self, live_client):
        live_client._client.get.return_value = _make_response(status_code=200)
        result = await live_client.is_connected()
        assert result is True
        live_client._client.get.assert_awaited_once_with("/health")

    async def test_is_connected_returns_false_on_error(self, live_client):
        live_client._client.get.side_effect = httpx.ConnectError("refused")
        result = await live_client.is_connected()
        assert result is False

    async def test_is_connected_returns_false_on_non_200(self, live_client):
        live_client._client.get.return_value = _make_response(status_code=503)
        result = await live_client.is_connected()
        assert result is False

    async def test_capture_frame_sends_post_and_returns_content(self, live_client):
        jpeg_bytes = b"\xff\xd8\xff\xe0fake-frame"
        live_client._client.post.return_value = _make_response(content=jpeg_bytes)
        result = await live_client.capture_frame()
        assert result == jpeg_bytes
        live_client._client.post.assert_awaited_once_with("/capture/frame")

    async def test_capture_audio_sends_post_with_duration(self, live_client):
        live_client._client.post.return_value = _make_response(
            json_data={"audio_base64": "AAAA=="}
        )
        result = await live_client.capture_audio(duration=3.0)
        assert result == "AAAA=="
        live_client._client.post.assert_awaited_once_with("/capture/audio?duration=3.0")

    async def test_speak_sends_post_with_payload(self, live_client):
        live_client._client.post.return_value = _make_response()
        await live_client.speak("base64audio", sample_rate=22050)
        live_client._client.post.assert_awaited_once_with(
            "/speak",
            json={"audio_base64": "base64audio", "sample_rate": 22050},
        )

    async def test_move_sends_post_with_head_payload(self, live_client):
        live_client._client.post.return_value = _make_response()
        await live_client.move(head={"roll": 0.1}, duration=2.0)
        call_payload = live_client._client.post.call_args[1]["json"]
        assert call_payload["head"] == {"roll": 0.1}
        assert call_payload["duration"] == 2.0

    async def test_move_sends_post_with_all_params(self, live_client):
        live_client._client.post.return_value = _make_response()
        await live_client.move(
            head={"roll": 0.1},
            antennas=[0.5, 0.5],
            body_yaw=0.3,
            duration=1.5,
        )
        call_payload = live_client._client.post.call_args[1]["json"]
        assert call_payload["head"] == {"roll": 0.1}
        assert call_payload["antennas"] == [0.5, 0.5]
        assert call_payload["body_yaw"] == 0.3
        assert call_payload["duration"] == 1.5

    async def test_expression_sends_post(self, live_client):
        live_client._client.post.return_value = _make_response()
        await live_client.expression("surprised", intensity=0.7)
        live_client._client.post.assert_awaited_once_with(
            "/expression",
            json={"name": "surprised", "intensity": 0.7},
        )


class TestClose:
    """Test resource cleanup."""

    async def test_close_calls_aclose(self, live_client):
        await live_client.close()
        live_client._client.aclose.assert_awaited_once()
