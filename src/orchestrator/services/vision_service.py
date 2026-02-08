"""Vision pipeline: capture frame from agent -> describe via multimodal LLM.

Uses the Ollama vision model (e.g., llava:7b) to analyze camera frames
from the Reachy Mini's teleop camera.
"""

import time

import structlog

from orchestrator.config import Settings
from orchestrator.services.ollama_client import OllamaClient
from orchestrator.services.reachy_client import ReachyClient

logger = structlog.get_logger()

DEFAULT_VISION_PROMPT = "Describe what you see in this image concisely."


class VisionService:
    def __init__(
        self,
        settings: Settings,
        ollama: OllamaClient,
        reachy_client: ReachyClient,
    ):
        self.model = settings.ollama_vision_model
        self.ollama = ollama
        self.reachy_client = reachy_client

    async def describe(
        self,
        prompt: str = DEFAULT_VISION_PROMPT,
        frame_bytes: bytes | None = None,
    ) -> tuple[str, str, float]:
        """Describe a camera frame using the vision model.

        Args:
            prompt: What to ask about the image.
            frame_bytes: JPEG bytes. If None, captures from the agent camera.

        Returns:
            (description, model_used, latency_ms)
        """
        start = time.monotonic()

        # Capture frame if not provided
        if frame_bytes is None:
            frame_bytes = await self.reachy_client.capture_frame()
            if frame_bytes is None:
                return "Could not capture a frame from the camera.", self.model, 0.0

        # Build messages for the vision model
        messages = [{"role": "user", "content": prompt}]

        try:
            description = await self.ollama.chat(
                model=self.model,
                messages=messages,
                images=[frame_bytes],
            )
        except Exception as e:
            logger.error("vision_describe_failed", error=str(e), model=self.model)
            return f"Vision model error: {e}", self.model, 0.0

        elapsed = (time.monotonic() - start) * 1000
        logger.info(
            "vision_describe",
            model=self.model,
            prompt=prompt[:50],
            latency_ms=round(elapsed),
        )
        return description, self.model, elapsed
