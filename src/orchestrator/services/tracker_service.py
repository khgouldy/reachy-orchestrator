"""Visual object tracker — keeps the robot head following a target.

Runs a background async loop at ~5-10 FPS when tracking is active.
On each tick it:
  1. Captures a frame from the Reachy camera
  2. Detects the target (face or object) via MediaPipe
  3. Computes pixel-space error from frame center
  4. Feeds error into PID controllers (yaw + pitch) to get corrections
  5. Sends a head movement command

Supports two modes:
  - ``face``   — track the largest detected face
  - ``object`` — track based on an initial bounding-box selection (stub)
"""

from __future__ import annotations

import asyncio
import time
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
import structlog

from orchestrator.services.pid_controller import PIDController

if TYPE_CHECKING:
    from orchestrator.services.behavior_engine import BehaviorEngine
    from orchestrator.services.reachy_client import ReachyClient

logger = structlog.get_logger()

# Frame geometry (Reachy camera = 640x480)
FRAME_W = 640
FRAME_H = 480
CENTER_X = FRAME_W / 2  # 320
CENTER_Y = FRAME_H / 2  # 240

# Head movement limits (degrees)
YAW_MIN, YAW_MAX = -45.0, 45.0
PITCH_MIN, PITCH_MAX = -30.0, 30.0

# Low-pass filter coefficient (0 = ignore new, 1 = no filter)
SMOOTHING_ALPHA = 0.4

# How long to keep tracking after the target is lost
TARGET_LOST_TIMEOUT = 3.0


class TrackingMode(str, Enum):
    FACE = "face"
    OBJECT = "object"


class TrackerService:
    """Background head-tracking service driven by camera vision."""

    def __init__(
        self,
        reachy: ReachyClient,
        behavior: BehaviorEngine | None = None,
        fps: int = 5,
        kp: float = 0.03,
        ki: float = 0.001,
        kd: float = 0.01,
    ):
        self.reachy = reachy
        self.behavior = behavior
        self.fps = fps

        # PID controllers (one per axis)
        self._yaw_pid = PIDController(kp=kp, ki=ki, kd=kd)
        self._pitch_pid = PIDController(kp=kp, ki=ki, kd=kd)

        # State
        self._task: asyncio.Task | None = None
        self._running = False
        self._mode: TrackingMode = TrackingMode.FACE
        self._target_cx: float | None = None
        self._target_cy: float | None = None
        self._last_target_time: float = 0.0
        self._current_yaw: float = 0.0
        self._current_pitch: float = 0.0
        self._smoothed_yaw: float = 0.0
        self._smoothed_pitch: float = 0.0
        self._frame_count: int = 0
        self._track_start_time: float = 0.0

        # MediaPipe detector (lazy-loaded)
        self._face_detector = None

    # ── Lifecycle ────────────────────────────────────────────────────────

    def start(self, mode: str = "face") -> None:
        """Begin tracking in the given mode."""
        # Don't start during SPEAKING
        if self.behavior:
            from orchestrator.services.behavior_engine import BehaviorState
            if self.behavior.state == BehaviorState.SPEAKING:
                logger.warning("tracker_start_blocked", reason="robot is speaking")
                return

        self._mode = TrackingMode(mode)
        if self._task is None or self._task.done():
            self._running = True
            self._frame_count = 0
            self._track_start_time = time.time()
            self._yaw_pid.reset()
            self._pitch_pid.reset()
            self._smoothed_yaw = 0.0
            self._smoothed_pitch = 0.0
            self._current_yaw = 0.0
            self._current_pitch = 0.0
            self._target_cx = None
            self._target_cy = None
            self._last_target_time = time.time()
            self._task = asyncio.create_task(self._loop())
            logger.info("tracker_started", mode=self._mode.value, fps=self.fps)

            if self.behavior:
                from orchestrator.services.behavior_engine import BehaviorState
                self.behavior.set_state(BehaviorState.ATTENTIVE)

    def stop(self) -> None:
        """Stop tracking and return to IDLE."""
        self._running = False
        if self._task:
            self._task.cancel()
            self._task = None
        logger.info("tracker_stopped")

        if self.behavior:
            from orchestrator.services.behavior_engine import BehaviorState
            self.behavior.set_state(BehaviorState.IDLE)

    @property
    def is_active(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    @property
    def mode(self) -> str:
        return self._mode.value

    @property
    def target_position(self) -> tuple[float | None, float | None]:
        return (self._target_cx, self._target_cy)

    @property
    def effective_fps(self) -> float:
        if not self._track_start_time or self._frame_count == 0:
            return 0.0
        elapsed = time.time() - self._track_start_time
        if elapsed <= 0:
            return 0.0
        return self._frame_count / elapsed

    def status(self) -> dict:
        return {
            "active": self.is_active,
            "mode": self.mode,
            "target_position": {
                "cx": self._target_cx,
                "cy": self._target_cy,
            },
            "head_angles": {
                "yaw": round(self._current_yaw, 2),
                "pitch": round(self._current_pitch, 2),
            },
            "fps": round(self.effective_fps, 1),
            "frame_count": self._frame_count,
        }

    # ── Detection ────────────────────────────────────────────────────────

    def _ensure_detector(self):
        """Lazy-initialize MediaPipe face detector."""
        if self._face_detector is None:
            import mediapipe as mp
            self._face_detector = mp.solutions.face_detection.FaceDetection(
                model_selection=0,  # short-range
                min_detection_confidence=0.5,
            )

    def _detect_face(self, frame_bgr: np.ndarray) -> tuple[float, float] | None:
        """Detect the largest face and return its center (cx, cy) in pixels.

        Returns None if no face is found.
        """
        import cv2
        self._ensure_detector()
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._face_detector.process(frame_rgb)

        if not results.detections:
            return None

        # Pick the largest detection (by bounding box area)
        best = None
        best_area = 0.0
        h, w = frame_bgr.shape[:2]
        for det in results.detections:
            bb = det.location_data.relative_bounding_box
            area = bb.width * bb.height
            if area > best_area:
                best_area = area
                best = bb

        if best is None:
            return None

        cx = (best.xmin + best.width / 2) * w
        cy = (best.ymin + best.height / 2) * h
        return (cx, cy)

    def _decode_frame(self, jpeg_bytes: bytes) -> np.ndarray | None:
        """Decode JPEG bytes into a BGR numpy array."""
        import cv2
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame

    # ── Main loop ────────────────────────────────────────────────────────

    async def _loop(self) -> None:
        interval = 1.0 / self.fps
        last_time = time.time()

        while self._running:
            try:
                tick_start = time.time()
                dt = tick_start - last_time
                if dt <= 0:
                    dt = interval
                last_time = tick_start

                # 1. Capture frame
                jpeg = await self.reachy.capture_frame()
                if jpeg is None:
                    await asyncio.sleep(interval)
                    continue

                # 2. Detect target (blocking CV work in a thread)
                frame = await asyncio.to_thread(self._decode_frame, jpeg)
                if frame is None:
                    await asyncio.sleep(interval)
                    continue

                target: tuple[float, float] | None = None
                if self._mode == TrackingMode.FACE:
                    target = await asyncio.to_thread(self._detect_face, frame)

                # 3. Update target state
                if target is not None:
                    self._target_cx, self._target_cy = target
                    self._last_target_time = time.time()
                else:
                    # Target lost — check timeout
                    if time.time() - self._last_target_time > TARGET_LOST_TIMEOUT:
                        logger.info("tracker_target_lost", timeout=TARGET_LOST_TIMEOUT)
                        self.stop()
                        return
                    # Keep last known position (coast)
                    await asyncio.sleep(interval)
                    self._frame_count += 1
                    continue

                # 4. Compute error (pixels from center)
                error_x = self._target_cx - CENTER_X  # positive = target is right
                error_y = self._target_cy - CENTER_Y  # positive = target is below

                # 5. PID correction
                yaw_correction = self._yaw_pid.update(error_x, dt)
                pitch_correction = self._pitch_pid.update(error_y, dt)

                # 6. Apply smoothing (low-pass filter)
                self._smoothed_yaw = (
                    SMOOTHING_ALPHA * yaw_correction
                    + (1 - SMOOTHING_ALPHA) * self._smoothed_yaw
                )
                self._smoothed_pitch = (
                    SMOOTHING_ALPHA * pitch_correction
                    + (1 - SMOOTHING_ALPHA) * self._smoothed_pitch
                )

                # 7. Update head angles, clamp to safe range
                # Positive error_x => target is right => yaw should increase (turn right)
                self._current_yaw += self._smoothed_yaw
                self._current_yaw = max(YAW_MIN, min(YAW_MAX, self._current_yaw))

                # Positive error_y => target is below => pitch should increase (look down)
                self._current_pitch += self._smoothed_pitch
                self._current_pitch = max(PITCH_MIN, min(PITCH_MAX, self._current_pitch))

                # 8. Send movement command
                await self.reachy.move(
                    head={
                        "roll": 0,
                        "pitch": round(self._current_pitch, 2),
                        "yaw": round(self._current_yaw, 2),
                    },
                    duration=interval,
                )

                self._frame_count += 1

                # Maintain target FPS
                elapsed = time.time() - tick_start
                sleep_time = interval - elapsed
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("tracker_loop_error")
                await asyncio.sleep(interval)
