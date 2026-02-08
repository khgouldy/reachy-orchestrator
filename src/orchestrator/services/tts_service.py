"""Text-to-Speech service using Piper TTS.

Piper is a fast, local neural TTS engine that runs on CPU.
Voice models are ONNX files downloaded from Hugging Face.
"""

import asyncio
import base64
import io
import time
import wave
from pathlib import Path

import structlog

from orchestrator.config import Settings

logger = structlog.get_logger()

# Default voice model directory (relative to project root)
MODELS_DIR = Path(__file__).parent.parent.parent.parent / "models" / "piper"


class TTSService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._voice = None
        self._sample_rate = 22050

    async def startup(self) -> None:
        """Load the Piper voice model."""
        if self.settings.tts_backend == "none":
            logger.info("tts_disabled")
            return
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_voice)

    def _load_voice(self):
        from piper import PiperVoice

        voice_name = self.settings.tts_voice
        model_path = MODELS_DIR / f"{voice_name}.onnx"

        if not model_path.exists():
            logger.warning("tts_model_not_found", path=str(model_path))
            return

        self._voice = PiperVoice.load(str(model_path))
        self._sample_rate = self._voice.config.sample_rate
        logger.info("tts_loaded", voice=voice_name, sample_rate=self._sample_rate)

    @property
    def is_available(self) -> bool:
        return self._voice is not None

    async def synthesize(self, text: str) -> tuple[bytes, int]:
        """Convert text to WAV audio bytes.

        Returns (wav_bytes, sample_rate).
        """
        if self._voice is None:
            logger.warning("tts_not_loaded")
            return b"", self._sample_rate

        loop = asyncio.get_event_loop()
        start = time.monotonic()
        wav_bytes = await loop.run_in_executor(None, self._synthesize_sync, text)
        elapsed = (time.monotonic() - start) * 1000
        logger.info("tts_synthesized", text_length=len(text), wav_size=len(wav_bytes),
                     latency_ms=round(elapsed))
        return wav_bytes, self._sample_rate

    def _synthesize_sync(self, text: str) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            self._voice.synthesize_wav(text, wf)
        return buf.getvalue()

    async def synthesize_base64(self, text: str) -> tuple[str, int]:
        """Return base64-encoded WAV audio."""
        wav_bytes, sr = await self.synthesize(text)
        if not wav_bytes:
            return "", sr
        return base64.b64encode(wav_bytes).decode(), sr
