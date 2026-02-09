"""Real-time vision awareness: background scene analysis loop.

Periodically captures frames from the robot camera, runs lightweight scene
descriptions, and maintains a rolling context buffer.  This "scene awareness"
is automatically available to inject into any conversation so the robot always
knows what it's looking at.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from orchestrator.services.ollama_client import OllamaClient
    from orchestrator.services.reachy_client import ReachyClient

logger = structlog.get_logger()


@dataclass
class SceneSnapshot:
    description: str
    timestamp: float = field(default_factory=time.time)
    has_person: bool = False
    has_text: bool = False

    @property
    def age_seconds(self) -> float:
        return time.time() - self.timestamp

    def __str__(self) -> str:
        age = int(self.age_seconds)
        return f"[{age}s ago] {self.description}"


class AwarenessService:
    """Background vision loop that maintains scene awareness."""

    SCENE_PROMPT = (
        "Describe what you see in 1-2 short sentences. Note: people present "
        "(how many, what they're doing), objects, text visible, and any changes "
        "or movement. Be factual and concise."
    )

    def __init__(
        self,
        ollama: OllamaClient,
        reachy_client: ReachyClient,
        vision_model: str,
        interval: float = 10.0,
        buffer_size: int = 6,
    ):
        self.ollama = ollama
        self.reachy = reachy_client
        self.vision_model = vision_model
        self.interval = interval
        self._buffer: deque[SceneSnapshot] = deque(maxlen=buffer_size)
        self._task: asyncio.Task | None = None
        self._running = False
        self.enabled = True
        # Callbacks for reactive behavior engine
        self._on_scene_change: list = []

    @property
    def latest(self) -> SceneSnapshot | None:
        return self._buffer[-1] if self._buffer else None

    @property
    def history(self) -> list[SceneSnapshot]:
        return list(self._buffer)

    @property
    def person_detected(self) -> bool:
        latest = self.latest
        return latest is not None and latest.has_person and latest.age_seconds < 30

    def on_scene_change(self, callback):
        """Register a callback for scene changes (used by behavior engine)."""
        self._on_scene_change.append(callback)

    def start(self):
        if self._task is None or self._task.done():
            self._running = True
            self._task = asyncio.create_task(self._loop())
            logger.info("awareness_started", interval=self.interval)

    def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            self._task = None
            logger.info("awareness_stopped")

    def format_context(self) -> str:
        """Format recent scene observations for system prompt injection."""
        if not self._buffer:
            return ""
        lines = [str(snap) for snap in self._buffer]
        return "What you currently see (recent camera observations):\n" + "\n".join(lines)

    async def capture_once(self) -> SceneSnapshot | None:
        """Do a single capture-and-describe cycle."""
        try:
            frame = await self.reachy.capture_frame()
            if not frame:
                return None
            messages = [{"role": "user", "content": self.SCENE_PROMPT}]
            desc = await self.ollama.chat(
                model=self.vision_model,
                messages=messages,
                images=[frame],
            )
            desc = desc.strip()
            has_person = any(w in desc.lower() for w in [
                "person", "people", "someone", "man", "woman", "face", "human",
            ])
            has_text = any(w in desc.lower() for w in [
                "text", "sign", "label", "screen", "writing", "letter",
            ])
            snap = SceneSnapshot(
                description=desc,
                has_person=has_person,
                has_text=has_text,
            )
            return snap
        except Exception as e:
            logger.error("awareness_capture_error", error=str(e))
            return None

    async def _loop(self):
        while self._running:
            try:
                if self.enabled:
                    snap = await self.capture_once()
                    if snap:
                        prev = self.latest
                        self._buffer.append(snap)
                        # Notify listeners of scene changes
                        for cb in self._on_scene_change:
                            try:
                                await cb(snap, prev)
                            except Exception:
                                logger.exception("scene_change_callback_error")
                await asyncio.sleep(self.interval)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("awareness_loop_error")
                await asyncio.sleep(self.interval)
