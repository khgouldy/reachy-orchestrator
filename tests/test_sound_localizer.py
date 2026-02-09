"""Tests for the sound source localization service."""

import asyncio
import base64
import struct

import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from orchestrator.services.sound_localizer import (
    SoundLocalizer,
    SweepResult,
    compute_rms,
    detect_spike,
)
from orchestrator.services.behavior_engine import BehaviorEngine, BehaviorState


# ── Helpers ──────────────────────────────────────────────────────────────


def _make_audio_bytes(value: float, num_samples: int = 1600) -> bytes:
    """Create PCM float32 audio bytes with a constant amplitude."""
    samples = np.full(num_samples, value, dtype=np.float32)
    return samples.tobytes()


def _make_audio_base64(value: float, num_samples: int = 1600) -> str:
    """Create base64-encoded PCM float32 audio bytes."""
    return base64.b64encode(_make_audio_bytes(value, num_samples)).decode()


# ── RMS computation ──────────────────────────────────────────────────────


class TestComputeRMS:
    """RMS energy calculation from raw PCM float32 bytes."""

    def test_known_constant_signal(self):
        """RMS of a constant signal equals the absolute value."""
        audio = _make_audio_bytes(0.5, num_samples=100)
        rms = compute_rms(audio)
        assert abs(rms - 0.5) < 1e-6

    def test_silence(self):
        """RMS of silence is zero."""
        audio = _make_audio_bytes(0.0, num_samples=100)
        rms = compute_rms(audio)
        assert rms == 0.0

    def test_negative_constant(self):
        """RMS of a negative constant equals its absolute value."""
        audio = _make_audio_bytes(-0.3, num_samples=100)
        rms = compute_rms(audio)
        assert abs(rms - 0.3) < 1e-6

    def test_empty_bytes(self):
        """Empty input returns 0.0."""
        assert compute_rms(b"") == 0.0

    def test_too_short(self):
        """Input shorter than one float32 returns 0.0."""
        assert compute_rms(b"\x00\x01\x02") == 0.0

    def test_sine_wave(self):
        """RMS of a sine wave is amplitude / sqrt(2)."""
        amplitude = 0.8
        t = np.linspace(0, 1, 16000, dtype=np.float32)
        samples = (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        audio = samples.tobytes()
        rms = compute_rms(audio)
        expected = amplitude / np.sqrt(2)
        assert abs(rms - expected) < 0.01


# ── Spike detection ──────────────────────────────────────────────────────


class TestDetectSpike:
    """Spike detection against a noise floor."""

    def test_above_threshold(self):
        """Sound well above the noise floor triggers a spike."""
        assert detect_spike(0.3, 0.05, 3.0) is True  # 0.3 > 0.05 * 3

    def test_below_threshold(self):
        """Sound at or below the threshold does not trigger."""
        assert detect_spike(0.1, 0.05, 3.0) is False  # 0.1 < 0.15

    def test_exactly_at_threshold(self):
        """Sound exactly at threshold does not trigger (strictly greater)."""
        assert detect_spike(0.15, 0.05, 3.0) is False

    def test_zero_noise_floor(self):
        """Near-zero noise floor uses a minimum to avoid divide-by-zero."""
        # With effective floor of 1e-6, threshold is 3e-6
        assert detect_spike(0.001, 0.0, 3.0) is True

    def test_very_quiet(self):
        """Very quiet sound below effective minimum floor does not trigger."""
        # effective floor = 1e-6, threshold = 1e-6 * 3 = 3e-6
        # 1e-8 < 3e-6 -> no spike
        assert detect_spike(1e-8, 0.0, 3.0) is False

    def test_high_multiplier(self):
        """Higher multiplier means harder to trigger."""
        assert detect_spike(0.5, 0.1, 10.0) is False  # 0.5 < 1.0


# ── Sweep logic ──────────────────────────────────────────────────────────


class TestSweepLogic:
    """Head sweep: correct positions visited, loudest picked."""

    @pytest.fixture()
    def mock_reachy(self):
        reachy = AsyncMock()
        reachy.move = AsyncMock()
        reachy.capture_audio = AsyncMock(return_value="")
        return reachy

    @pytest.mark.asyncio
    async def test_sweep_visits_all_positions(self, mock_reachy):
        """Sweep moves the head to every configured yaw position."""
        localizer = SoundLocalizer(reachy=mock_reachy, sweep_positions=5)

        # Return silence for all captures
        mock_reachy.capture_audio = AsyncMock(
            return_value=_make_audio_base64(0.01)
        )

        result = await localizer.locate()

        # Check we moved to all 5 positions + final positioning
        move_calls = mock_reachy.move.call_args_list
        # 5 sweep moves + 1 final move to best position = 6
        assert len(move_calls) == 6

        # Verify the yaw values visited
        visited_yaws = []
        for call in move_calls[:5]:
            head = call.kwargs.get("head") or call.args[0] if call.args else call.kwargs["head"]
            visited_yaws.append(head["yaw"])

        expected = [-40.0, -20.0, 0.0, 20.0, 40.0]
        assert visited_yaws == expected

    @pytest.mark.asyncio
    async def test_sweep_picks_loudest_direction(self, mock_reachy):
        """The position with the highest RMS is selected."""
        localizer = SoundLocalizer(reachy=mock_reachy, sweep_positions=5)

        # Make position at yaw=20 (index 3) the loudest
        audio_levels = [0.01, 0.02, 0.03, 0.8, 0.05]
        call_count = 0

        async def fake_capture(duration=0.4):
            nonlocal call_count
            level = audio_levels[call_count]
            call_count += 1
            return _make_audio_base64(level)

        mock_reachy.capture_audio = fake_capture

        result = await localizer.locate()

        assert result.direction_yaw == 20.0
        assert abs(result.peak_rms - 0.8) < 1e-5
        assert len(result.all_readings) == 5

    @pytest.mark.asyncio
    async def test_sweep_turns_to_loudest(self, mock_reachy):
        """After the sweep, head is moved to the loudest direction."""
        localizer = SoundLocalizer(reachy=mock_reachy, sweep_positions=3)

        # Make the last position (yaw=40) the loudest
        audio_levels = [0.01, 0.01, 0.5]
        call_count = 0

        async def fake_capture(duration=0.4):
            nonlocal call_count
            level = audio_levels[call_count]
            call_count += 1
            return _make_audio_base64(level)

        mock_reachy.capture_audio = fake_capture

        await localizer.locate()

        # Last move call should be to the loudest position
        last_move = mock_reachy.move.call_args_list[-1]
        head = last_move.kwargs.get("head") or last_move.args[0]
        assert head["yaw"] == 40.0

    @pytest.mark.asyncio
    async def test_single_position_sweep(self, mock_reachy):
        """A sweep with 1 position just checks yaw=0."""
        localizer = SoundLocalizer(reachy=mock_reachy, sweep_positions=1)
        mock_reachy.capture_audio = AsyncMock(
            return_value=_make_audio_base64(0.1)
        )

        result = await localizer.locate()
        assert result.direction_yaw == 0.0

    @pytest.mark.asyncio
    async def test_sweep_stores_last_result(self, mock_reachy):
        """The last_result attribute is updated after each sweep."""
        localizer = SoundLocalizer(reachy=mock_reachy, sweep_positions=3)
        mock_reachy.capture_audio = AsyncMock(
            return_value=_make_audio_base64(0.1)
        )

        assert localizer.last_result is None
        await localizer.locate()
        assert localizer.last_result is not None
        assert isinstance(localizer.last_result, SweepResult)


# ── State gating ─────────────────────────────────────────────────────────


class TestStateGating:
    """Sweep should not run during certain behavior states."""

    @pytest.fixture()
    def mock_reachy(self):
        reachy = AsyncMock()
        reachy.move = AsyncMock()
        reachy.capture_audio = AsyncMock(return_value="")
        return reachy

    def test_can_sweep_no_behavior(self, mock_reachy):
        """Without a behavior engine, sweeps are always allowed."""
        localizer = SoundLocalizer(reachy=mock_reachy, behavior=None)
        assert localizer._can_sweep() is True

    def test_can_sweep_idle(self, mock_reachy):
        """Can sweep when behavior is IDLE."""
        behavior = MagicMock(spec=BehaviorEngine)
        behavior.state = BehaviorState.IDLE
        localizer = SoundLocalizer(reachy=mock_reachy, behavior=behavior)
        assert localizer._can_sweep() is True

    def test_can_sweep_curious(self, mock_reachy):
        """Can sweep when behavior is CURIOUS."""
        behavior = MagicMock(spec=BehaviorEngine)
        behavior.state = BehaviorState.CURIOUS
        localizer = SoundLocalizer(reachy=mock_reachy, behavior=behavior)
        assert localizer._can_sweep() is True

    def test_can_sweep_attentive(self, mock_reachy):
        """Can sweep when behavior is ATTENTIVE."""
        behavior = MagicMock(spec=BehaviorEngine)
        behavior.state = BehaviorState.ATTENTIVE
        localizer = SoundLocalizer(reachy=mock_reachy, behavior=behavior)
        assert localizer._can_sweep() is True

    def test_cannot_sweep_listening(self, mock_reachy):
        """Cannot sweep when user is speaking (LISTENING state)."""
        behavior = MagicMock(spec=BehaviorEngine)
        behavior.state = BehaviorState.LISTENING
        localizer = SoundLocalizer(reachy=mock_reachy, behavior=behavior)
        assert localizer._can_sweep() is False

    def test_cannot_sweep_thinking(self, mock_reachy):
        """Cannot sweep when LLM is processing (THINKING state)."""
        behavior = MagicMock(spec=BehaviorEngine)
        behavior.state = BehaviorState.THINKING
        localizer = SoundLocalizer(reachy=mock_reachy, behavior=behavior)
        assert localizer._can_sweep() is False

    def test_cannot_sweep_speaking(self, mock_reachy):
        """Cannot sweep when robot is speaking (SPEAKING state)."""
        behavior = MagicMock(spec=BehaviorEngine)
        behavior.state = BehaviorState.SPEAKING
        localizer = SoundLocalizer(reachy=mock_reachy, behavior=behavior)
        assert localizer._can_sweep() is False


# ── Calibration ──────────────────────────────────────────────────────────


class TestCalibration:
    """Noise floor calibration via ambient sampling."""

    @pytest.fixture()
    def mock_reachy(self):
        reachy = AsyncMock()
        reachy.move = AsyncMock()
        return reachy

    @pytest.mark.asyncio
    async def test_calibration_updates_noise_floor(self, mock_reachy):
        """Calibration averages multiple ambient samples."""
        mock_reachy.capture_audio = AsyncMock(
            return_value=_make_audio_base64(0.05)
        )
        localizer = SoundLocalizer(reachy=mock_reachy)

        assert localizer.noise_floor == 0.0
        result = await localizer.calibrate(samples=3, duration=0.3)

        assert abs(result - 0.05) < 1e-5
        assert abs(localizer.noise_floor - 0.05) < 1e-5

    @pytest.mark.asyncio
    async def test_calibration_with_varying_levels(self, mock_reachy):
        """Calibration averages varying ambient levels."""
        levels = [0.02, 0.04, 0.06, 0.08, 0.10]
        call_idx = 0

        async def fake_capture(duration=0.5):
            nonlocal call_idx
            level = levels[call_idx]
            call_idx += 1
            return _make_audio_base64(level)

        mock_reachy.capture_audio = fake_capture
        localizer = SoundLocalizer(reachy=mock_reachy)

        result = await localizer.calibrate(samples=5, duration=0.3)
        expected = np.mean(levels)
        assert abs(result - expected) < 1e-5

    @pytest.mark.asyncio
    async def test_calibration_empty_audio(self, mock_reachy):
        """Calibration handles empty audio returns gracefully."""
        mock_reachy.capture_audio = AsyncMock(return_value="")
        localizer = SoundLocalizer(reachy=mock_reachy)

        result = await localizer.calibrate(samples=3, duration=0.3)
        assert result == 0.0


# ── Lifecycle ────────────────────────────────────────────────────────────


class TestLifecycle:
    """Start/stop monitoring loop."""

    @pytest.fixture()
    def mock_reachy(self):
        reachy = AsyncMock()
        reachy.move = AsyncMock()
        reachy.capture_audio = AsyncMock(return_value="")
        return reachy

    @pytest.mark.asyncio
    async def test_start_sets_monitoring(self, mock_reachy):
        """Starting the localizer sets monitoring=True."""
        localizer = SoundLocalizer(reachy=mock_reachy)
        assert localizer.monitoring is False

        localizer.start()
        assert localizer.monitoring is True
        assert localizer._running is True

        # Cleanup
        localizer.stop()

    @pytest.mark.asyncio
    async def test_stop_clears_monitoring(self, mock_reachy):
        """Stopping the localizer clears monitoring state."""
        localizer = SoundLocalizer(reachy=mock_reachy)
        localizer.start()
        localizer.stop()

        assert localizer.monitoring is False
        assert localizer._running is False
        assert localizer._task is None

    @pytest.mark.asyncio
    async def test_monitor_triggers_sweep_on_spike(self, mock_reachy):
        """The monitor loop triggers a sweep when a spike is detected."""
        localizer = SoundLocalizer(
            reachy=mock_reachy,
            threshold_multiplier=2.0,
            monitor_interval=0.05,  # Fast for testing
        )
        localizer.noise_floor = 0.01

        # First call to monitor returns a spike, then we'll stop
        call_count = 0

        async def fake_capture(duration=0.4):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Spike: well above noise floor * threshold
                return _make_audio_base64(0.5)
            # Sweep samples + subsequent monitor samples: lower level
            return _make_audio_base64(0.1)

        mock_reachy.capture_audio = fake_capture

        localizer.start()
        # Let the loop run for a bit
        await asyncio.sleep(0.3)
        localizer.stop()

        # A sweep should have been triggered (move was called for sweep positions)
        assert mock_reachy.move.call_count > 0

    @pytest.mark.asyncio
    async def test_monitor_no_sweep_when_state_blocked(self, mock_reachy):
        """Monitor does not sweep when behavior state blocks it."""
        behavior = MagicMock(spec=BehaviorEngine)
        behavior.state = BehaviorState.SPEAKING

        localizer = SoundLocalizer(
            reachy=mock_reachy,
            behavior=behavior,
            threshold_multiplier=2.0,
            monitor_interval=0.05,
        )
        localizer.noise_floor = 0.01

        # Return a spike
        mock_reachy.capture_audio = AsyncMock(
            return_value=_make_audio_base64(0.5)
        )

        localizer.start()
        await asyncio.sleep(0.2)
        localizer.stop()

        # No move calls because SPEAKING blocks sweeps
        mock_reachy.move.assert_not_called()


# ── Yaw positions ────────────────────────────────────────────────────────


class TestYawPositions:
    """Yaw position generation for different sweep counts."""

    def test_default_5_positions(self):
        reachy = AsyncMock()
        localizer = SoundLocalizer(reachy=reachy, sweep_positions=5)
        positions = localizer._yaw_positions()
        assert positions == [-40.0, -20.0, 0.0, 20.0, 40.0]

    def test_3_positions(self):
        reachy = AsyncMock()
        localizer = SoundLocalizer(reachy=reachy, sweep_positions=3)
        positions = localizer._yaw_positions()
        assert positions == [-40.0, 0.0, 40.0]

    def test_1_position(self):
        reachy = AsyncMock()
        localizer = SoundLocalizer(reachy=reachy, sweep_positions=1)
        positions = localizer._yaw_positions()
        assert positions == [0.0]

    def test_2_positions(self):
        reachy = AsyncMock()
        localizer = SoundLocalizer(reachy=reachy, sweep_positions=2)
        positions = localizer._yaw_positions()
        assert positions == [-40.0, 40.0]
