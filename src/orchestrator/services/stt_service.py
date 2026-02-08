"""Speech-to-Text service using faster-whisper.

The Whisper model is loaded once at startup (heavy) and reused
for all transcription requests. All inference runs in a thread
executor to avoid blocking the event loop.
"""

import asyncio
import io
import time
import wave

import numpy as np
import structlog

from orchestrator.config import Settings

logger = structlog.get_logger()


class STTService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None

    async def startup(self) -> None:
        """Load the Whisper model. This downloads on first run (~1.5GB for large-v3-turbo)."""
        if self.settings.stt_backend == "none":
            logger.info("stt_disabled")
            return
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_model)

    def _load_model(self):
        from faster_whisper import WhisperModel

        model_size = self.settings.stt_model
        self._model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
        )
        logger.info("stt_loaded", backend="faster-whisper", model=model_size)

    @property
    def is_available(self) -> bool:
        return self._model is not None

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        """Transcribe audio bytes to text.

        Accepts raw PCM float32 bytes or WAV-encoded bytes.
        """
        if self._model is None:
            logger.warning("stt_not_loaded")
            return ""

        loop = asyncio.get_event_loop()
        start = time.monotonic()
        text = await loop.run_in_executor(None, self._transcribe_sync, audio_bytes, sample_rate)
        elapsed = (time.monotonic() - start) * 1000
        logger.info("stt_transcribed", text_length=len(text), latency_ms=round(elapsed))
        return text

    def _transcribe_sync(self, audio_bytes: bytes, sample_rate: int) -> str:
        # Try WAV format first
        audio_array = self._decode_audio(audio_bytes, sample_rate)

        # faster-whisper accepts numpy array (float32, mono, 16kHz)
        segments, info = self._model.transcribe(
            audio_array,
            language="en",
            vad_filter=True,
        )
        text = " ".join(segment.text for segment in segments).strip()
        return text

    def _decode_audio(self, audio_bytes: bytes, sample_rate: int) -> np.ndarray:
        """Decode audio bytes to float32 numpy array (mono, 16kHz)."""
        try:
            # Try WAV
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                dtype = np.int16 if wf.getsampwidth() == 2 else np.float32
                audio = np.frombuffer(frames, dtype=dtype)
                if dtype == np.int16:
                    audio = audio.astype(np.float32) / 32768.0
                channels = wf.getnchannels()
                if channels > 1:
                    audio = audio.reshape(-1, channels).mean(axis=1)
                wav_sr = wf.getframerate()
                if wav_sr != 16000:
                    from scipy.signal import resample
                    audio = resample(audio, int(len(audio) * 16000 / wav_sr))
                return audio.astype(np.float32)
        except (wave.Error, Exception):
            pass

        # Assume raw PCM float32
        audio = np.frombuffer(audio_bytes, dtype=np.float32)
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        if sample_rate != 16000:
            from scipy.signal import resample
            audio = resample(audio, int(len(audio) * 16000 / sample_rate))
        return audio.astype(np.float32)
