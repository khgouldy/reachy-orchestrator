"""Proactive Scene Narrator: observes scene changes and speaks about them.

Subscribes to awareness service scene updates, uses the LLM to judge whether
a change is significant, and generates natural spoken observations. Respects
cooldowns and only narrates when the robot is idle or curious (not in active
conversation).
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from orchestrator.services.awareness_service import AwarenessService, SceneSnapshot
    from orchestrator.services.behavior_engine import BehaviorEngine, BehaviorState
    from orchestrator.services.ollama_client import OllamaClient
    from orchestrator.services.tts_service import TTSService
    from orchestrator.services.reachy_client import ReachyClient

logger = structlog.get_logger()


# ── Significance threshold prompt modifiers ──────────────────────────────

THRESHOLD_HINTS = {
    "low": "Be generous — mention even small changes like slight movements or minor shifts.",
    "medium": "Only mention clearly noticeable changes — new people, objects appearing/disappearing, or significant actions.",
    "high": "Be very selective — only mention dramatic changes like someone entering/leaving, a major new object, or an unusual event.",
}

SIGNIFICANCE_PROMPT = """\
You compare two consecutive scene descriptions from a robot's camera.

Previous scene: "{previous}"
Current scene: "{current}"

{threshold_hint}

Has anything significant changed? If so, describe it in one natural sentence \
as if you just noticed it (e.g. "Oh, someone just walked in!" or \
"Looks like that book was moved."). Keep it casual and brief.

If nothing interesting changed (just lighting shifts, camera jitter, \
or the same scene), respond with exactly: NONE"""


@dataclass
class Narration:
    """Record of a single narration event."""

    text: str
    scene_description: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "scene_description": self.scene_description,
            "timestamp": self.timestamp,
        }


class NarratorService:
    """Proactive scene narrator that speaks about significant changes."""

    def __init__(
        self,
        ollama: OllamaClient,
        text_model: str,
        tts: TTSService,
        reachy: ReachyClient,
        awareness: AwarenessService,
        behavior: BehaviorEngine | None = None,
        cooldown: float = 30.0,
        significance_threshold: str = "medium",
    ):
        self.ollama = ollama
        self.text_model = text_model
        self.tts = tts
        self.reachy = reachy
        self.awareness = awareness
        self.behavior = behavior
        self.cooldown = cooldown
        self.significance_threshold = significance_threshold

        self.enabled = True
        self._last_narration_time: float = 0.0
        self._narration_count: int = 0
        self._history: deque[Narration] = deque(maxlen=20)

        # Register as awareness listener
        self.awareness.on_scene_change(self._on_scene_change)

    @property
    def last_narration_time(self) -> float:
        return self._last_narration_time

    @property
    def narration_count(self) -> int:
        return self._narration_count

    @property
    def history(self) -> list[Narration]:
        return list(self._history)

    def _can_narrate(self) -> bool:
        """Check if narration is allowed right now."""
        if not self.enabled:
            return False

        # Cooldown check
        if (time.time() - self._last_narration_time) < self.cooldown:
            return False

        # State gating: only narrate when idle or curious
        if self.behavior is not None:
            from orchestrator.services.behavior_engine import BehaviorState

            if self.behavior.state not in (BehaviorState.IDLE, BehaviorState.CURIOUS):
                return False

        return True

    async def _on_scene_change(
        self, current: SceneSnapshot, previous: SceneSnapshot | None
    ):
        """Awareness callback: evaluate significance and maybe narrate."""
        if not self._can_narrate():
            return

        if previous is None:
            # First snapshot ever — nothing to compare
            return

        narration_text = await self._judge_significance(
            previous.description, current.description
        )
        if narration_text is None:
            return

        await self._speak(narration_text, current.description)

    async def _judge_significance(
        self, previous_desc: str, current_desc: str
    ) -> str | None:
        """Ask the LLM if the scene change is significant.

        Returns the narration sentence or None if nothing interesting.
        """
        threshold_hint = THRESHOLD_HINTS.get(
            self.significance_threshold,
            THRESHOLD_HINTS["medium"],
        )
        prompt = SIGNIFICANCE_PROMPT.format(
            previous=previous_desc,
            current=current_desc,
            threshold_hint=threshold_hint,
        )

        try:
            response = await self.ollama.chat(
                model=self.text_model,
                messages=[{"role": "user", "content": prompt}],
            )
            response = response.strip()

            if not response or response.upper() == "NONE":
                logger.debug("narrator_no_change")
                return None

            logger.info(
                "narrator_significant_change",
                narration=response[:80],
            )
            return response

        except Exception:
            logger.exception("narrator_judge_error")
            return None

    async def _speak(self, text: str, scene_description: str):
        """Synthesize and play the narration via TTS + Reachy speaker."""
        try:
            # Record narration
            narration = Narration(
                text=text,
                scene_description=scene_description,
            )
            self._history.append(narration)
            self._narration_count += 1
            self._last_narration_time = time.time()

            # Transition behavior engine to speaking, then attentive
            if self.behavior is not None:
                from orchestrator.services.behavior_engine import BehaviorState

                self.behavior.set_state(BehaviorState.SPEAKING)

            # Synthesize speech
            audio_b64, sample_rate = await self.tts.synthesize_base64(text)
            if audio_b64:
                await self.reachy.speak(audio_b64, sample_rate)

            # After speaking, enter attentive state (expecting user response)
            if self.behavior is not None:
                from orchestrator.services.behavior_engine import BehaviorState

                self.behavior.set_state(BehaviorState.ATTENTIVE)
                self.behavior.mark_interaction()

            logger.info(
                "narrator_spoke",
                text=text[:80],
                count=self._narration_count,
            )

        except Exception:
            logger.exception("narrator_speak_error")
