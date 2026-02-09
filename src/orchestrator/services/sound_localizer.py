"""Sound source localization via head-sweep audio sampling.

Since Reachy has a single mono microphone, we estimate sound direction by
rotating the head through discrete yaw positions, capturing a short audio
sample at each, computing RMS energy, and picking the loudest direction.

Optional continuous monitoring mode detects sudden loud sounds (energy spike
above a calibrated noise floor) and triggers a localization sweep
automatically.

Audio format: PCM float32, 16 kHz mono (what Reachy's mic returns).
"""

from __future__ import annotations

import asyncio
import base64
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import structlog

if TYPE_CHECKING:
    from orchestrator.services.behavior_engine import BehaviorEngine
    from orchestrator.services.reachy_client import ReachyClient

logger = structlog.get_logger()


# ── Audio helpers ────────────────────────────────────────────────────────


def compute_rms(audio_bytes: bytes) -> float:
    """Compute RMS energy from raw PCM float32 audio bytes.

    Returns 0.0 for empty / invalid input.
    """
    if not audio_bytes or len(audio_bytes) < 4:
        return 0.0
    samples = np.frombuffer(audio_bytes, dtype=np.float32)
    if len(samples) == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples ** 2)))


def detect_spike(current_rms: float, noise_floor: float, threshold_multiplier: float) -> bool:
    """Return True if *current_rms* is significantly above *noise_floor*.

    A spike is detected when ``current_rms > noise_floor * threshold_multiplier``.
    If the noise floor is near-zero we use a small absolute minimum to avoid
    false positives on silence.
    """
    effective_floor = max(noise_floor, 1e-6)
    return current_rms > effective_floor * threshold_multiplier


# ── Data ─────────────────────────────────────────────────────────────────


@dataclass
class SweepResult:
    """Result of a single localization sweep."""
    direction_yaw: float
    peak_rms: float
    all_readings: dict[float, float]  # yaw -> rms
    timestamp: float = field(default_factory=time.time)


# ── Service ──────────────────────────────────────────────────────────────


class SoundLocalizer:
    """Scan-and-listen sound source localization service."""

    def __init__(
        self,
        reachy: ReachyClient,
        behavior: BehaviorEngine | None = None,
        sweep_positions: int = 5,
        threshold_multiplier: float = 3.0,
        sample_duration: float = 0.4,
        monitor_interval: float = 2.0,
    ):
        self.reachy = reachy
        self.behavior = behavior
        self.sweep_positions = sweep_positions
        self.threshold_multiplier = threshold_multiplier
        self.sample_duration = sample_duration
        self.monitor_interval = monitor_interval

        self.noise_floor: float = 0.0
        self.last_result: SweepResult | None = None
        self.monitoring: bool = False

        self._task: asyncio.Task | None = None
        self._running = False

    # ── Sweep positions ──────────────────────────────────────────────

    def _yaw_positions(self) -> list[float]:
        """Generate evenly-spaced yaw positions for the sweep.

        Range: -40 to +40 degrees, *sweep_positions* steps.
        """
        if self.sweep_positions <= 1:
            return [0.0]
        step = 80.0 / (self.sweep_positions - 1)
        return [-40.0 + i * step for i in range(self.sweep_positions)]

    # ── Audio capture helper ─────────────────────────────────────────

    async def _capture_audio_bytes(self, duration: float) -> bytes:
        """Capture audio via reachy client and decode from base64 to raw bytes."""
        result = await self.reachy.capture_audio(duration=duration)
        if not result:
            return b""
        try:
            return base64.b64decode(result)
        except Exception:
            logger.warning("sound_localizer_decode_error")
            return b""

    # ── Calibration ──────────────────────────────────────────────────

    async def calibrate(self, samples: int = 5, duration: float = 0.5) -> float:
        """Measure ambient noise floor by averaging RMS over several samples.

        Returns the new noise floor value.
        """
        readings: list[float] = []
        for _ in range(samples):
            audio = await self._capture_audio_bytes(duration)
            rms = compute_rms(audio)
            readings.append(rms)
            await asyncio.sleep(0.1)

        if readings:
            self.noise_floor = float(np.mean(readings))
        else:
            self.noise_floor = 0.0

        logger.info("sound_localizer_calibrated", noise_floor=self.noise_floor, samples=len(readings))
        return self.noise_floor

    # ── Localization sweep ───────────────────────────────────────────

    async def locate(self) -> SweepResult:
        """Run a full localization sweep and turn to the loudest direction.

        1. Move head through each yaw position.
        2. Capture a short audio sample at each.
        3. Pick the position with the highest RMS energy.
        4. Turn the head to face that direction.
        """
        from orchestrator.services.behavior_engine import BehaviorState

        # If behavior engine is attached, set to ATTENTIVE during sweep
        prev_state = None
        if self.behavior:
            prev_state = self.behavior.state
            self.behavior.set_state(BehaviorState.ATTENTIVE)

        positions = self._yaw_positions()
        readings: dict[float, float] = {}

        for yaw in positions:
            # Move head to position
            await self.reachy.move(
                head={"roll": 0, "pitch": 0, "yaw": yaw},
                duration=0.3,
            )
            # Wait for head to settle
            await asyncio.sleep(0.35)

            # Capture audio sample
            audio = await self._capture_audio_bytes(self.sample_duration)
            rms = compute_rms(audio)
            readings[yaw] = rms

            logger.debug("sound_sweep_sample", yaw=yaw, rms=rms)

        # Find loudest direction
        best_yaw = max(readings, key=readings.get)  # type: ignore[arg-type]
        best_rms = readings[best_yaw]

        # Turn head to face the sound source
        await self.reachy.move(
            head={"roll": 0, "pitch": 0, "yaw": best_yaw},
            duration=0.4,
        )

        result = SweepResult(
            direction_yaw=best_yaw,
            peak_rms=best_rms,
            all_readings=readings,
        )
        self.last_result = result

        logger.info(
            "sound_localized",
            direction_yaw=best_yaw,
            peak_rms=best_rms,
        )

        return result

    # ── State gating ─────────────────────────────────────────────────

    def _can_sweep(self) -> bool:
        """Check whether a sweep is allowed given current behavior state.

        We do not interrupt LISTENING, THINKING, or SPEAKING.
        """
        if not self.behavior:
            return True

        from orchestrator.services.behavior_engine import BehaviorState

        blocked_states = {
            BehaviorState.LISTENING,
            BehaviorState.THINKING,
            BehaviorState.SPEAKING,
        }
        return self.behavior.state not in blocked_states

    # ── Continuous monitoring ────────────────────────────────────────

    def start(self):
        """Start the background monitoring loop."""
        if self._task is None or self._task.done():
            self._running = True
            self.monitoring = True
            self._task = asyncio.create_task(self._monitor_loop())
            logger.info("sound_localizer_started")

    def stop(self):
        """Stop the background monitoring loop."""
        self._running = False
        self.monitoring = False
        if self._task:
            self._task.cancel()
            self._task = None
            logger.info("sound_localizer_stopped")

    async def _monitor_loop(self):
        """Background loop: periodically sample audio, trigger sweep on spike."""
        while self._running:
            try:
                audio = await self._capture_audio_bytes(self.sample_duration)
                rms = compute_rms(audio)

                if detect_spike(rms, self.noise_floor, self.threshold_multiplier):
                    logger.info(
                        "sound_spike_detected",
                        rms=rms,
                        noise_floor=self.noise_floor,
                    )
                    if self._can_sweep():
                        await self.locate()

                await asyncio.sleep(self.monitor_interval)

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("sound_monitor_loop_error")
                await asyncio.sleep(self.monitor_interval)
