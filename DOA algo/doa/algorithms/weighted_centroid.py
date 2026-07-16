"""
doa/algorithms/weighted_centroid.py
====================================
Algorithm 2 — RSSI Weighted Centroid  (upgraded from original)

Method
------
Convert RSSI values to linear power, then take the weighted average of
the nominal antenna angles:

    P_i = 10^(RSSI_i / 10)            linear power for each antenna
    w_i = max(P_i − P_floor, ε)^sharpness   floor-subtracted, power-law weight
    θ̂   = Σ(w_i · θ_i) / Σ(w_i)

where sharpness > 1 concentrates the estimate towards the strongest
channel (useful for high-SNR conditions where one antenna dominates).

For a 2-element system this produces a continuous angle in the range
[rssi_angles[0], rssi_angles[1]] rather than a binary left/right result.

Improvements over the original code
------------------------------------
• Floor subtraction: suppresses the weaker channel proportionally,
  reducing noise-driven drift when both antennas are roughly equal.
• Sharpness exponent: tunable emphasis on the dominant channel.
• Spread check: if |RSSI_L − RSSI_R| < min_spread_db, the signal is too
  isotropic to estimate direction from RSSI; returns the midpoint (0°)
  with zero confidence.
• Confidence: based on the normalised power asymmetry.

Confidence
----------
    asymmetry = |P_L − P_R| / (P_L + P_R)     ∈ [0, 1]

    0 → perfectly balanced → angle = midpoint = 0°, very uncertain
    1 → all power on one side → angle = that side's nominal angle
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from . import DOAAlgorithm
from ..config import DOAEngineConfig
from ..utils import SignalQuality


class WeightedCentroidAlgorithm(DOAAlgorithm):
    """RSSI Weighted Centroid — improved version of the original estimator."""

    name: str = "weighted_centroid"

    def __init__(
        self,
        config: DOAEngineConfig,
        sharpness: float = 1.0,
        min_spread_db: float = 1.0,
    ) -> None:
        """
        Parameters
        ----------
        sharpness : float
            Power-law exponent applied to floor-subtracted weights.
            1.0 = linear blend; >1.0 concentrates the estimate around
            the dominant antenna; <1.0 spreads it.
        min_spread_db : float
            Minimum RSSI difference (dB) required to produce a directional
            estimate.  Below this threshold the signal is treated as
            isotropic and the algorithm returns 0° with zero confidence.
        """
        super().__init__(config)
        self._sharpness = float(sharpness)
        self._min_spread = float(min_spread_db)
        self._angles = np.asarray(config.array.rssi_angles, dtype=float)

    def estimate(
        self,
        x1: np.ndarray,
        x2: np.ndarray,
        quality: SignalQuality,
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        Weighted centroid DOA estimate from two-channel RSSI.

        Parameters
        ----------
        x1, x2  : IQ arrays (not used directly; quality carries the RSSI).
        quality  : pre-computed metrics.

        Returns
        -------
        angle_deg  : weighted centroid angle in degrees.
        confidence : normalised power asymmetry (0–1).
        spectrum   : None.
        """
        rssi = np.array([quality.rssi_left, quality.rssi_right])

        # ── Spread check ──────────────────────────────────────────────────
        spread_db = float(np.max(rssi) - np.min(rssi))
        if spread_db < self._min_spread:
            # Too isotropic to estimate direction from RSSI
            return 0.0, 0.0, None

        # ── Floor subtraction + linear power conversion ───────────────────
        floor = np.min(rssi)
        # Shift to floor, convert dB to linear power
        lin = 10.0 ** ((rssi - floor) / 10.0)
        # Remove the floor contribution (which is now 1.0 in linear scale)
        lin = np.clip(lin - 1.0, 1e-9, None)

        # ── Sharpness exponent ────────────────────────────────────────────
        if self._sharpness != 1.0:
            lin = lin ** self._sharpness

        weights = lin / lin.sum()

        # ── Weighted centroid ─────────────────────────────────────────────
        angle_deg = float(np.sum(weights * self._angles))

        # ── Confidence: normalised power asymmetry ────────────────────────
        lin_total = 10.0 ** (rssi / 10.0)
        p_sum = float(lin_total.sum())
        if p_sum > 0:
            asymmetry = float(abs(lin_total[0] - lin_total[1]) / p_sum)
        else:
            asymmetry = 0.0
        confidence = float(np.clip(asymmetry, 0.0, 1.0))

        return angle_deg, confidence, None
