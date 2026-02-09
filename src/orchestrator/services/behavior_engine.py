"""Reactive autonomous behavior engine.

Manages the robot's ambient presence: idle animations, attention tracking,
greeting behavior, breathing simulation, and curiosity.  Driven by events
from the awareness service and conversation state.

State machine:
    IDLE -> ATTENTIVE (person detected)
    IDLE -> CURIOUS (bored, look around)
    ATTENTIVE -> LISTENING (user speaking)
    LISTENING -> THINKING (processing)
    THINKING -> SPEAKING (response ready)
    SPEAKING -> ATTENTIVE (done speaking)
    any -> IDLE (no person for timeout)
"""

from __future__ import annotations

import asyncio
import math
import random
import time
from enum import Enum
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from orchestrator.services.awareness_service import AwarenessService, SceneSnapshot
    from orchestrator.services.reachy_client import ReachyClient

logger = structlog.get_logger()


class BehaviorState(str, Enum):
    IDLE = "idle"
    ATTENTIVE = "attentive"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    CURIOUS = "curious"


class BehaviorEngine:
    """Event-driven background behavior system for ambient robot presence."""

    def __init__(
        self,
        reachy: ReachyClient,
        awareness: AwarenessService | None = None,
        idle_timeout: float = 30.0,
        curiosity_interval: float = 45.0,
    ):
        self.reachy = reachy
        self.awareness = awareness
        self.state = BehaviorState.IDLE
        self._prev_state = BehaviorState.IDLE
        self.idle_timeout = idle_timeout
        self.curiosity_interval = curiosity_interval
        self._last_interaction = time.time()
        self._task: asyncio.Task | None = None
        self._running = False
        self.enabled = True

        # Register as awareness listener
        if awareness:
            awareness.on_scene_change(self._on_scene_change)

    def set_state(self, new_state: BehaviorState):
        if new_state != self.state:
            self._prev_state = self.state
            self.state = new_state
            logger.debug("behavior_state_change", old=self._prev_state, new=self.state)

    def mark_interaction(self):
        """Called when user interacts (speaks, sends message)."""
        self._last_interaction = time.time()

    def start(self):
        if self._task is None or self._task.done():
            self._running = True
            self._task = asyncio.create_task(self._loop())
            logger.info("behavior_engine_started")

    def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            self._task = None

    async def notify_listening(self):
        """Call when user starts speaking."""
        self.set_state(BehaviorState.LISTENING)
        self.mark_interaction()
        await self._do_listening_cue()

    async def notify_thinking(self):
        """Call when LLM is processing."""
        self.set_state(BehaviorState.THINKING)
        await self.reachy.expression("thinking", 0.6)

    async def notify_speaking(self):
        """Call when robot starts speaking."""
        self.set_state(BehaviorState.SPEAKING)

    async def notify_done(self):
        """Call when robot finishes a response."""
        if self.awareness and self.awareness.person_detected:
            self.set_state(BehaviorState.ATTENTIVE)
        else:
            self.set_state(BehaviorState.IDLE)

    async def _on_scene_change(self, current: SceneSnapshot, previous: SceneSnapshot | None):
        """React to vision awareness changes."""
        if not self.enabled:
            return
        # Don't interrupt active conversation states
        if self.state in (BehaviorState.LISTENING, BehaviorState.THINKING, BehaviorState.SPEAKING):
            return

        # Person appeared
        if current.has_person and (previous is None or not previous.has_person):
            self.set_state(BehaviorState.ATTENTIVE)
            await self.reachy.expression("greeting", 0.8)
            # Look toward center (person likely in front)
            await self.reachy.move(
                head={"roll": 0, "pitch": -5, "yaw": 0},
                duration=0.5,
            )

        # Person left
        elif not current.has_person and previous and previous.has_person:
            self.set_state(BehaviorState.IDLE)
            # Slight "looking around" as if noticing they left
            await self.reachy.expression("confused", 0.3)

    async def _do_listening_cue(self):
        """Subtle nod/engagement while listening."""
        await self.reachy.expression("nod_yes", 0.3)

    async def _do_idle_animation(self):
        """Subtle breathing-like movement when idle."""
        # Small sinusoidal head bob
        t = time.time()
        pitch = math.sin(t * 0.5) * 2  # +/-2 degrees, slow
        yaw = math.sin(t * 0.3) * 1.5  # slight drift
        await self.reachy.move(
            head={"roll": 0, "pitch": pitch, "yaw": yaw},
            duration=1.0,
        )

    async def _do_curiosity(self):
        """Look around curiously when bored."""
        self.set_state(BehaviorState.CURIOUS)
        directions = [
            {"roll": 0, "pitch": -10, "yaw": -25},
            {"roll": 0, "pitch": 5, "yaw": 15},
            {"roll": 0, "pitch": -5, "yaw": -10},
            {"roll": 0, "pitch": 0, "yaw": 0},
        ]
        chosen = random.choice(directions)
        await self.reachy.move(head=chosen, duration=0.8)
        await asyncio.sleep(2.0)
        # Return to center
        await self.reachy.move(
            head={"roll": 0, "pitch": 0, "yaw": 0},
            duration=0.6,
        )
        self.set_state(BehaviorState.IDLE)

    async def _loop(self):
        """Main behavior loop — runs ambient behaviors based on state."""
        curiosity_timer = time.time()

        while self._running:
            try:
                if not self.enabled:
                    await asyncio.sleep(2.0)
                    continue

                now = time.time()
                idle_duration = now - self._last_interaction

                if self.state == BehaviorState.IDLE:
                    # Breathing animation
                    await self._do_idle_animation()

                    # Trigger curiosity if bored long enough
                    if (now - curiosity_timer) > self.curiosity_interval and idle_duration > self.idle_timeout:
                        await self._do_curiosity()
                        curiosity_timer = now

                elif self.state == BehaviorState.ATTENTIVE:
                    # Subtle engagement — small movements showing attention
                    pitch = math.sin(now * 0.8) * 1  # tiny nods
                    await self.reachy.move(
                        head={"roll": 0, "pitch": -3 + pitch, "yaw": 0},
                        duration=0.8,
                    )

                    # Return to idle if no interaction for a while
                    if idle_duration > self.idle_timeout:
                        self.set_state(BehaviorState.IDLE)

                await asyncio.sleep(2.0)

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("behavior_loop_error")
                await asyncio.sleep(3.0)
