"""
doa/algorithms/rssi_max.py
==========================
Algorithm 1 — RSSI Maximum

Simplest possible DOA estimator: compare the received signal strength on
the two channels and declare the direction to be whichever side is stronger.

For co-boresighted patch antennas separated horizontally, a signal coming
from the left hemisphere will arrive with slightly more power on the left
antenna (shorter slant path from the same range, plus the antenna's own
gain pattern favours the nearer side in a real installation).

This gives only a binary left/right classification, not a precise angle.
It is the deepest fallback used only when all other methods fail.

Confidence
----------
Confidence scales with the RSSI difference between the two channels:

    ΔdB = |RSSI_L − RSSI_R|
    confidence = clip(ΔdB / 20.0, 0, 1)

    ΔdB = 0  → pure ambiguity   → confidence = 0
    ΔdB = 20 → strong asymmetry → confidence = 1
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from . import DOAAlgorithm
from ..config import DOAEngineConfig
from ..utils import SignalQuality


class RSSIMaxAlgorithm(DOAAlgorithm):
    """RSSI Maximum — binary left/right DOA estimator."""

    name: str = "rssi_max"

    def __init__(self, config: DOAEngineConfig) -> None:
        super().__init__(config)
        # Nominal DOA angles for left and right antennas (degrees)
        self._angles = config.array.rssi_angles  # e.g. (−45, +45)

    def estimate(
        self,
        x1: np.ndarray,
        x2: np.ndarray,
        quality: SignalQuality,
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        Return the nominal angle of the stronger antenna.

        Parameters
        ----------
        x1, x2  : IQ arrays (used only to re-confirm RSSI if needed)
        quality  : pre-computed metrics; rssi_left/rssi_right are used directly.

        Returns
        -------
        angle_deg  : −45° if left is stronger, +45° if right is stronger.
        confidence : scaled by RSSI difference (0 = tied, 1 = 20+ dB apart).
        spectrum   : None (this algorithm produces no spectrum).
        """
        rssi_l = quality.rssi_left
        rssi_r = quality.rssi_right

        # Pick the stronger side
        if rssi_l >= rssi_r:
            angle_deg = float(self._angles[0])  # left  → negative angle
        else:
            angle_deg = float(self._angles[1])  # right → positive angle

        # Confidence: higher RSSI difference = more reliable decision
        rssi_diff_db = abs(rssi_l - rssi_r)
        confidence = float(np.clip(rssi_diff_db / 20.0, 0.0, 1.0))

        return angle_deg, confidence, None
