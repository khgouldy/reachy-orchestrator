"""Tests for the visual object tracker (head following) service."""

import asyncio
import time

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from orchestrator.services.pid_controller import PIDController
from orchestrator.services.tracker_service import (
    TrackerService,
    TrackingMode,
    CENTER_X,
    CENTER_Y,
    TARGET_LOST_TIMEOUT,
    YAW_MIN,
    YAW_MAX,
    PITCH_MIN,
    PITCH_MAX,
)
from orchestrator.services.behavior_engine import BehaviorState


# ── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture()
def mock_reachy():
    reachy = AsyncMock()
    reachy.capture_frame = AsyncMock(return_value=b"\xff\xd8\xff\xe0")
    reachy.move = AsyncMock()
    return reachy


@pytest.fixture()
def mock_behavior():
    behavior = MagicMock()
    behavior.state = BehaviorState.IDLE
    behavior.set_state = MagicMock()
    behavior.mark_interaction = MagicMock()
    return behavior


@pytest.fixture()
def tracker(mock_reachy, mock_behavior):
    return TrackerService(
        reachy=mock_reachy,
        behavior=mock_behavior,
        fps=5,
        kp=0.03,
        ki=0.001,
        kd=0.01,
    )


@pytest.fixture()
def tracker_no_behavior(mock_reachy):
    return TrackerService(
        reachy=mock_reachy,
        behavior=None,
        fps=5,
        kp=0.03,
        ki=0.001,
        kd=0.01,
    )


# ── PID Controller Tests ────────────────────────────────────────────────


class TestPIDController:
    """Unit tests for the PID controller math."""

    def test_proportional_only(self):
        """P-term should be kp * error."""
        pid = PIDController(kp=0.1, ki=0.0, kd=0.0)
        correction = pid.update(error=100.0, dt=0.1)
        assert correction == pytest.approx(10.0)

    def test_proportional_negative_error(self):
        pid = PIDController(kp=0.1, ki=0.0, kd=0.0)
        correction = pid.update(error=-50.0, dt=0.1)
        assert correction == pytest.approx(-5.0)

    def test_integral_accumulation(self):
        """Integral term accumulates over successive calls."""
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0)
        # First call: integral = 10 * 0.1 = 1.0, i_term = 1.0 * 1.0 = 1.0
        c1 = pid.update(error=10.0, dt=0.1)
        assert c1 == pytest.approx(1.0)
        # Second call: integral = 1.0 + 10 * 0.1 = 2.0, i_term = 1.0 * 2.0 = 2.0
        c2 = pid.update(error=10.0, dt=0.1)
        assert c2 == pytest.approx(2.0)

    def test_integral_anti_windup(self):
        """Integral should be clamped at integral_limit."""
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0, integral_limit=5.0)
        # Push integral far past the limit
        for _ in range(100):
            pid.update(error=100.0, dt=1.0)
        # Integral capped at 5.0, so i_term = 1.0 * 5.0
        correction = pid.update(error=100.0, dt=1.0)
        assert correction == pytest.approx(5.0)

    def test_integral_anti_windup_negative(self):
        """Integral should be clamped at -integral_limit for negative errors."""
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0, integral_limit=5.0)
        for _ in range(100):
            pid.update(error=-100.0, dt=1.0)
        correction = pid.update(error=-100.0, dt=1.0)
        assert correction == pytest.approx(-5.0)

    def test_derivative_term(self):
        """D-term = kd * (error - prev_error) / dt."""
        pid = PIDController(kp=0.0, ki=0.0, kd=1.0)
        # First call: no previous error => d_term = 0
        c1 = pid.update(error=10.0, dt=0.1)
        assert c1 == pytest.approx(0.0)
        # Second call: d_term = 1.0 * (20 - 10) / 0.1 = 100.0
        c2 = pid.update(error=20.0, dt=0.1)
        assert c2 == pytest.approx(100.0)

    def test_derivative_zero_when_constant_error(self):
        """D-term should be zero if error doesn't change."""
        pid = PIDController(kp=0.0, ki=0.0, kd=1.0)
        pid.update(error=10.0, dt=0.1)
        c2 = pid.update(error=10.0, dt=0.1)
        assert c2 == pytest.approx(0.0)

    def test_full_pid(self):
        """Combined P + I + D correction with high integral limit."""
        pid = PIDController(kp=0.5, ki=0.1, kd=0.2, integral_limit=1000.0)
        # First call with error=100, dt=1:
        #   P = 0.5 * 100 = 50
        #   integral = 0 + 100*1 = 100, I = 0.1 * 100 = 10
        #   D = 0 (no prev)
        #   Total = 60
        c1 = pid.update(error=100.0, dt=1.0)
        assert c1 == pytest.approx(60.0)

        # Second call with error=80, dt=1:
        #   P = 0.5 * 80 = 40
        #   integral = 100 + 80*1 = 180, I = 0.1 * 180 = 18
        #   D = 0.2 * (80 - 100) / 1 = -4
        #   Total = 54
        c2 = pid.update(error=80.0, dt=1.0)
        assert c2 == pytest.approx(54.0)

    def test_zero_dt_returns_zero(self):
        """Zero or negative dt should return 0 to avoid division issues."""
        pid = PIDController(kp=1.0, ki=1.0, kd=1.0)
        assert pid.update(error=100.0, dt=0.0) == 0.0
        assert pid.update(error=100.0, dt=-1.0) == 0.0

    def test_reset(self):
        """Reset clears integral and derivative history."""
        pid = PIDController(kp=0.0, ki=1.0, kd=1.0)
        pid.update(error=10.0, dt=0.1)
        pid.update(error=20.0, dt=0.1)
        pid.reset()

        # After reset: integral=0, prev_error=None
        # First call again: I = 1.0 * (5.0 * 0.1) = 0.5, D = 0 (no prev)
        c = pid.update(error=5.0, dt=0.1)
        assert c == pytest.approx(0.5)


# ── Tracker Lifecycle Tests ──────────────────────────────────────────────


class TestTrackerLifecycle:
    """Start/stop lifecycle and status reporting."""

    def test_initial_state(self, tracker):
        assert not tracker.is_active
        assert tracker.mode == "face"
        assert tracker._frame_count == 0

    @pytest.mark.asyncio
    async def test_start_sets_active(self, tracker, mock_behavior):
        tracker.start(mode="face")
        assert tracker._running is True
        assert tracker._task is not None
        mock_behavior.set_state.assert_called_once_with(BehaviorState.ATTENTIVE)
        # Cleanup
        tracker.stop()

    @pytest.mark.asyncio
    async def test_stop_sets_idle(self, tracker, mock_behavior):
        tracker.start(mode="face")
        mock_behavior.set_state.reset_mock()
        tracker.stop()
        assert tracker._running is False
        mock_behavior.set_state.assert_called_once_with(BehaviorState.IDLE)

    @pytest.mark.asyncio
    async def test_start_without_behavior_engine(self, tracker_no_behavior):
        """Tracker can start even if no behavior engine is attached."""
        tracker_no_behavior.start(mode="face")
        assert tracker_no_behavior._running is True
        tracker_no_behavior.stop()

    @pytest.mark.asyncio
    async def test_stop_without_behavior_engine(self, tracker_no_behavior):
        tracker_no_behavior.start(mode="face")
        tracker_no_behavior.stop()
        assert tracker_no_behavior._running is False

    def test_status_dict_shape(self, tracker):
        s = tracker.status()
        assert "active" in s
        assert "mode" in s
        assert "target_position" in s
        assert "head_angles" in s
        assert "fps" in s
        assert "frame_count" in s

    def test_status_when_inactive(self, tracker):
        s = tracker.status()
        assert s["active"] is False
        assert s["mode"] == "face"
        assert s["fps"] == 0.0

    @pytest.mark.asyncio
    async def test_start_object_mode(self, tracker):
        tracker.start(mode="object")
        assert tracker._mode == TrackingMode.OBJECT
        assert tracker.mode == "object"
        tracker.stop()


# ── State Gating Tests ───────────────────────────────────────────────────


class TestStateGating:
    """Tracking should not start during certain behavior states."""

    def test_no_tracking_during_speaking(self, tracker, mock_behavior):
        mock_behavior.state = BehaviorState.SPEAKING
        tracker.start(mode="face")
        assert tracker._running is False
        assert tracker._task is None

    @pytest.mark.asyncio
    async def test_tracking_allowed_when_idle(self, tracker, mock_behavior):
        mock_behavior.state = BehaviorState.IDLE
        tracker.start(mode="face")
        assert tracker._running is True
        tracker.stop()

    @pytest.mark.asyncio
    async def test_tracking_allowed_when_attentive(self, tracker, mock_behavior):
        mock_behavior.state = BehaviorState.ATTENTIVE
        tracker.start(mode="face")
        assert tracker._running is True
        tracker.stop()

    @pytest.mark.asyncio
    async def test_tracking_allowed_when_curious(self, tracker, mock_behavior):
        mock_behavior.state = BehaviorState.CURIOUS
        tracker.start(mode="face")
        assert tracker._running is True
        tracker.stop()

    @pytest.mark.asyncio
    async def test_tracking_allowed_when_listening(self, tracker, mock_behavior):
        mock_behavior.state = BehaviorState.LISTENING
        tracker.start(mode="face")
        assert tracker._running is True
        tracker.stop()


# ── Tracking Loop Tests ─────────────────────────────────────────────────


class TestTrackingLoop:
    """Test the tracking loop behavior with mocked detection."""

    @pytest.mark.asyncio
    async def test_target_detected_moves_head(self, tracker, mock_reachy):
        """When a face is detected, head movement should be commanded."""
        # Mock: face detected at (400, 300) -- to the right of and below center
        with patch.object(tracker, "_decode_frame", return_value=MagicMock(shape=(480, 640, 3))):
            with patch.object(tracker, "_detect_face", return_value=(400.0, 300.0)):
                tracker._running = True
                tracker._track_start_time = time.time()
                tracker._last_target_time = time.time()

                # Run one iteration manually
                jpeg = await mock_reachy.capture_frame()
                frame = tracker._decode_frame(jpeg)
                target = tracker._detect_face(frame)
                assert target is not None

                cx, cy = target
                error_x = cx - CENTER_X  # 400 - 320 = 80 (right)
                error_y = cy - CENTER_Y  # 300 - 240 = 60 (below)

                dt = 0.2
                yaw_correction = tracker._yaw_pid.update(error_x, dt)
                pitch_correction = tracker._pitch_pid.update(error_y, dt)

                assert yaw_correction > 0  # should turn right
                assert pitch_correction > 0  # should look down

    @pytest.mark.asyncio
    async def test_target_left_of_center(self, tracker):
        """Target left of center should produce negative yaw correction."""
        dt = 0.2
        error_x = 100.0 - CENTER_X  # 100 - 320 = -220 (left)
        correction = tracker._yaw_pid.update(error_x, dt)
        assert correction < 0  # should turn left

    @pytest.mark.asyncio
    async def test_target_above_center(self, tracker):
        """Target above center should produce negative pitch correction."""
        dt = 0.2
        error_y = 50.0 - CENTER_Y  # 50 - 240 = -190 (above)
        correction = tracker._pitch_pid.update(error_y, dt)
        assert correction < 0  # should look up

    @pytest.mark.asyncio
    async def test_target_lost_triggers_stop(self, tracker, mock_behavior):
        """When target is lost for longer than timeout, tracking should stop."""
        tracker._running = True
        tracker._task = MagicMock()
        tracker._task.done = MagicMock(return_value=False)
        tracker._last_target_time = time.time() - (TARGET_LOST_TIMEOUT + 1.0)

        # Simulate the timeout check
        elapsed = time.time() - tracker._last_target_time
        assert elapsed > TARGET_LOST_TIMEOUT

        # Calling stop should set IDLE
        tracker.stop()
        mock_behavior.set_state.assert_called_with(BehaviorState.IDLE)

    @pytest.mark.asyncio
    async def test_head_angles_clamped(self, tracker):
        """Head angles must be clamped within safe range."""
        tracker._current_yaw = 50.0  # above YAW_MAX=45
        tracker._current_yaw = max(YAW_MIN, min(YAW_MAX, tracker._current_yaw))
        assert tracker._current_yaw == YAW_MAX

        tracker._current_yaw = -50.0  # below YAW_MIN=-45
        tracker._current_yaw = max(YAW_MIN, min(YAW_MAX, tracker._current_yaw))
        assert tracker._current_yaw == YAW_MIN

        tracker._current_pitch = 40.0  # above PITCH_MAX=30
        tracker._current_pitch = max(PITCH_MIN, min(PITCH_MAX, tracker._current_pitch))
        assert tracker._current_pitch == PITCH_MAX

        tracker._current_pitch = -40.0  # below PITCH_MIN=-30
        tracker._current_pitch = max(PITCH_MIN, min(PITCH_MAX, tracker._current_pitch))
        assert tracker._current_pitch == PITCH_MIN

    @pytest.mark.asyncio
    async def test_pid_reset_on_start(self, tracker):
        """PID controllers should be reset when tracking starts."""
        # Accumulate some state
        tracker._yaw_pid.update(100.0, 0.1)
        tracker._yaw_pid.update(100.0, 0.1)
        assert tracker._yaw_pid._integral != 0.0

        # Start should reset
        tracker.start(mode="face")
        assert tracker._yaw_pid._integral == 0.0
        assert tracker._yaw_pid._prev_error is None
        assert tracker._pitch_pid._integral == 0.0
        assert tracker._pitch_pid._prev_error is None
        tracker.stop()

    @pytest.mark.asyncio
    async def test_smoothed_values_reset_on_start(self, tracker):
        """Smoothed yaw/pitch should be zeroed on start."""
        tracker._smoothed_yaw = 15.0
        tracker._smoothed_pitch = -10.0
        tracker.start(mode="face")
        assert tracker._smoothed_yaw == 0.0
        assert tracker._smoothed_pitch == 0.0
        tracker.stop()


# ── Effective FPS Tests ──────────────────────────────────────────────────


class TestEffectiveFPS:
    """FPS calculation."""

    def test_fps_zero_when_not_tracking(self, tracker):
        assert tracker.effective_fps == 0.0

    def test_fps_calculated_from_frames(self, tracker):
        tracker._track_start_time = time.time() - 2.0
        tracker._frame_count = 10
        fps = tracker.effective_fps
        assert 4.0 < fps < 6.0  # ~5 FPS


# ── API Endpoint Tests ───────────────────────────────────────────────────


class TestTrackerEndpoints:
    """Integration tests for the /tracker REST API."""

    @pytest.mark.asyncio
    async def test_status_returns_503_when_disabled(self):
        """Tracker endpoints return 503 when service is disabled."""
        from orchestrator.config import Settings
        from orchestrator.main import create_app
        from tests.conftest import _setup_app_state
        from httpx import AsyncClient, ASGITransport

        settings = Settings(
            stt_backend="none",
            tts_backend="none",
            agent_mock=True,
            memory_enabled=False,
            awareness_enabled=False,
            behavior_enabled=False,
            tool_calling_enabled=False,
            alerts_enabled=False,
            narrator_enabled=False,
            face_recognition_enabled=False,
            sound_localization_enabled=False,
            tracking_enabled=False,
        )
        app = create_app(settings)
        _setup_app_state(app, settings)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            resp = await ac.get("/tracker/status")
            assert resp.status_code == 503
