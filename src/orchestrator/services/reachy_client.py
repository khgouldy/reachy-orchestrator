"""HTTP client for the reachy-mini-agent REST API (port 8100)."""

import numpy as np
import httpx
import structlog

logger = structlog.get_logger()


class ReachyClient:
    def __init__(self, base_url: str = "http://localhost:8100", mock: bool = True):
        self._use_mock = mock
        self._client = httpx.AsyncClient(base_url=base_url, timeout=30.0)

    async def is_connected(self) -> bool:
        if self._use_mock:
            return True
        try:
            resp = await self._client.get("/health")
            return resp.status_code == 200
        except Exception:
            return False

    async def capture_frame(self) -> bytes | None:
        """Get a JPEG frame from the agent camera."""
        if self._use_mock:
            return self._mock_frame()
        resp = await self._client.post("/capture/frame")
        resp.raise_for_status()
        return resp.content

    async def capture_audio(self, duration: float = 5.0) -> str | None:
        """Get audio from the agent mic. Returns base64-encoded WAV."""
        if self._use_mock:
            return ""
        resp = await self._client.post(f"/capture/audio?duration={duration}")
        resp.raise_for_status()
        return resp.json()["audio_base64"]

    async def speak(self, audio_base64: str, sample_rate: int = 16000) -> None:
        if self._use_mock:
            logger.debug("mock_speak", audio_length=len(audio_base64))
            return
        await self._client.post("/speak", json={
            "audio_base64": audio_base64,
            "sample_rate": sample_rate,
        })

    async def move(self, head: dict | None = None, antennas: list | None = None,
                   body_yaw: float | None = None, duration: float = 1.0) -> None:
        if self._use_mock:
            logger.debug("mock_move", head=head)
            return
        payload: dict = {"duration": duration}
        if head:
            payload["head"] = head
        if antennas:
            payload["antennas"] = antennas
        if body_yaw is not None:
            payload["body_yaw"] = body_yaw
        await self._client.post("/move", json=payload)

    async def expression(self, name: str, intensity: float = 1.0) -> None:
        if self._use_mock:
            logger.debug("mock_expression", name=name)
            return
        await self._client.post("/expression", json={
            "name": name,
            "intensity": intensity,
        })

    def _mock_frame(self) -> bytes:
        """Return a minimal JPEG for testing."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[100:380, 100:540] = [64, 128, 255]
        try:
            import cv2
            _, buf = cv2.imencode(".jpg", frame)
            return buf.tobytes()
        except ImportError:
            return b"\xff\xd8\xff\xe0"  # minimal JPEG header

    async def close(self):
        await self._client.aclose()
