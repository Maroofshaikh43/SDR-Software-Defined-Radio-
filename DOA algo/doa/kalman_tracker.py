"""
doa/kalman_tracker.py
=====================
Constant-velocity Kalman filter for DOA angle smoothing.

Purpose
-------
Raw per-cycle DOA estimates jump by a few degrees due to:
  • Finite snapshot length (sample covariance noise)
  • Multipath and scintillation
  • Thermal noise at low SNR

The Kalman filter absorbs this jitter while following real drone motion.

State model
-----------
State vector:  x = [θ (deg),  θ̇ (deg/s)]

Process model (constant velocity between updates):

    x[k+1] = F · x[k] + w[k]

    F = [[1,  dt],     w[k] ~ N(0, Q)
         [0,   1]]

    Q = q · [[dt³/3,  dt²/2],     (discrete Wiener / integrated white noise)
              [dt²/2,  dt   ]]

where  q = process_noise  (deg²/s) controls how quickly the filter can
track angular acceleration.  Larger q → more responsive but noisier.

Observation model (we only observe the angle, not the rate):

    z[k] = H · x[k] + v[k]    v[k] ~ N(0, R)

    H = [1, 0]     R = measurement_noise²

Larger R → smoother but slower response.

Angle bounds
------------
DOA angles are in [−90°, +90°], so the usual ±180° wrap-around is not a
concern; the filter works directly in degrees without any angle arithmetic.
"""
from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class KalmanAngleTracker:
    """
    1-D Kalman tracker for DOA angle + angular velocity.

    Parameters
    ----------
    process_noise : float
        Process noise scale q (deg²/s).  Larger → tracks faster motion,
        more output noise.  Typical range: 0.1 … 10.
    measurement_noise : float
        Measurement noise standard deviation (deg).  Larger → smoother
        output, slower response.  Typical range: 1 … 20.
    dt : float or None
        Fixed time step (s).  If None, computed from wall-clock time
        between successive update() calls.
    """

    def __init__(
        self,
        process_noise: float = 1.0,
        measurement_noise: float = 5.0,
        dt: Optional[float] = None,
    ) -> None:
        self._q = float(process_noise)
        self._r = float(measurement_noise) ** 2  # store as variance
        self._dt_fixed = dt

        # State  [θ, θ̇]
        self._x = np.zeros(2, dtype=float)
        # Error covariance — start with large uncertainty
        self._P = np.diag([1000.0, 1000.0])
        self._initialised = False
        self._last_time: Optional[float] = None

    # ── Internal matrix builders ──────────────────────────────────────────
    def _matrices(self, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Build F, Q, H, R for the current time step.

        F : state transition (2×2)
        Q : process noise covariance (2×2)
        H : observation matrix (1×2)
        R : measurement noise covariance (1×1)
        """
        F = np.array([[1.0, dt],
                      [0.0, 1.0]])

        # Discrete Wiener process noise covariance
        Q = self._q * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0],
                                 [dt ** 2 / 2.0, dt]])

        H = np.array([[1.0, 0.0]])
        R = np.array([[self._r]])
        return F, Q, H, R

    # ── Public interface ──────────────────────────────────────────────────
    def update(self, measured_angle: float) -> Tuple[float, float]:
        """
        Feed one DOA measurement and return the filtered state.

        Parameters
        ----------
        measured_angle : float
            Raw DOA estimate in degrees from any algorithm.

        Returns
        -------
        (filtered_angle, angular_velocity) : Tuple[float, float]
            filtered_angle    — Kalman-smoothed DOA, degrees.
            angular_velocity  — Estimated angular rate, deg/s.
        """
        now = time.monotonic()

        # First call: initialise state directly to the measurement
        if not self._initialised:
            self._x = np.array([measured_angle, 0.0])
            self._last_time = now
            self._initialised = True
            logger.debug("Kalman initialised at %.2f°", measured_angle)
            return float(measured_angle), 0.0

        # Time step
        if self._dt_fixed is not None:
            dt = self._dt_fixed
        else:
            dt = max(now - self._last_time, 1e-3)  # guard against zero dt
        self._last_time = now

        F, Q, H, R = self._matrices(dt)

        # ── Predict ───────────────────────────────────────────────────────
        x_pred = F @ self._x                     # predicted state
        P_pred = F @ self._P @ F.T + Q           # predicted covariance

        # ── Update ────────────────────────────────────────────────────────
        S = H @ P_pred @ H.T + R                 # innovation covariance
        K = P_pred @ H.T @ np.linalg.inv(S)      # Kalman gain  (2×1)
        innovation = measured_angle - float((H @ x_pred)[0])

        self._x = x_pred + K.flatten() * innovation
        self._P = (np.eye(2) - K @ H) @ P_pred   # Joseph form avoids asymmetry

        return float(self._x[0]), float(self._x[1])

    def reset(self) -> None:
        """
        Reset filter state.

        Call this when the tracked target is lost and re-acquired so the
        filter does not "remember" the old position across the gap.
        """
        self._x = np.zeros(2)
        self._P = np.diag([1000.0, 1000.0])
        self._initialised = False
        self._last_time = None
        logger.debug("Kalman filter reset.")

    @property
    def angle(self) -> float:
        """Current filtered angle estimate (degrees)."""
        return float(self._x[0])

    @property
    def velocity(self) -> float:
        """Current angular-velocity estimate (deg/s)."""
        return float(self._x[1])

    @property
    def is_initialised(self) -> bool:
        return self._initialised
