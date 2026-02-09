"""Simple PID controller for smooth head-tracking servo loops.

Used by the tracker service to convert pixel-space tracking errors into
smooth yaw/pitch corrections.  Separate instances are created for each axis.
"""

from __future__ import annotations


class PIDController:
    """Discrete PID controller with anti-windup integral clamping.

    Parameters
    ----------
    kp : float
        Proportional gain.
    ki : float
        Integral gain.
    kd : float
        Derivative gain.
    integral_limit : float
        Maximum absolute value the integral accumulator is allowed to reach
        (anti-windup).  Defaults to 100.0.
    """

    def __init__(
        self,
        kp: float = 0.03,
        ki: float = 0.001,
        kd: float = 0.01,
        integral_limit: float = 100.0,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit

        self._integral: float = 0.0
        self._prev_error: float | None = None

    def update(self, error: float, dt: float) -> float:
        """Compute PID correction for the current error.

        Parameters
        ----------
        error : float
            Current error (target - actual).  Positive means the target is
            to the right / below center (depending on axis convention).
        dt : float
            Time elapsed since last update (seconds).  Must be > 0.

        Returns
        -------
        float
            Correction value to apply.
        """
        if dt <= 0:
            return 0.0

        # Proportional
        p_term = self.kp * error

        # Integral with anti-windup clamp
        self._integral += error * dt
        self._integral = max(-self.integral_limit, min(self.integral_limit, self._integral))
        i_term = self.ki * self._integral

        # Derivative (zero on first call)
        if self._prev_error is not None:
            d_term = self.kd * (error - self._prev_error) / dt
        else:
            d_term = 0.0
        self._prev_error = error

        return p_term + i_term + d_term

    def reset(self) -> None:
        """Reset integral accumulator and derivative history."""
        self._integral = 0.0
        self._prev_error = None
