"""
doa/algorithms/phase_interferometry.py
=======================================
Algorithm 4 — Phase Difference Interferometry

Background
----------
The USRP B210 samples both RX channels from the same ADC clock and TCXO,
making the two channels phase-coherent.  The differential phase between
the channels encodes the wavefront angle of arrival:

    Δφ = (2π / λ) · d · sin(θ)

    ⟹   θ = arcsin( λ · Δφ / (2π · d) )

where:
    Δφ : measured inter-element phase difference (radians)
    λ  : carrier wavelength (metres)
    d  : antenna spacing (metres)
    θ  : angle of arrival from broadside (degrees)

Unambiguous range
-----------------
The arcsin argument is bounded to [−1, 1], so:

    |λ · Δφ / (2π · d)| ≤ 1
    ⟹  |d / λ| ≤ 0.5  for full ±90° coverage

For d = 6.5 cm, λ = 12.5 cm:  d/λ = 0.52  →  unambiguous within ±74.3°.
Angles beyond ±74.3° produce |argument| > 1 and are flagged as ambiguous.

Phase averaging
---------------
Rather than using a single-sample instantaneous phase difference, we use
the circular mean of the per-sample cross-product phasors (see
phase_processing.py).  This suppresses noise by a factor of sqrt(L).

Calibration
-----------
A static hardware phase offset (cable + connector length mismatch) is
subtracted before the arcsin conversion.  The offset is measured during
the broadside calibration routine (source at θ = 0°, where true Δφ = 0).

Phase unwrapping
----------------
The circular mean already handles the ±π ambiguity within a single block.
Multi-block phase unwrapping is handled by the Kalman filter at the engine
level (smooth transitions prevent large jumps between consecutive estimates).

Confidence
----------
Confidence scales with phase stability (1 − phase_variance) and SNR:

    confidence = 0.6 · (1 − phase_variance) + 0.4 · clip(SNR/30, 0, 1)

Low phase variance (high coherence) and high SNR → confidence near 1.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from . import DOAAlgorithm
from ..config import DOAEngineConfig
from ..phase_processing import averaged_phase_difference, phase_to_doa
from ..utils import SignalQuality


class PhaseInterferometryAlgorithm(DOAAlgorithm):
    """
    Inter-element phase difference DOA estimator.

    Exploits the B210's phase-coherent dual-channel operation to convert
    the measured Δφ directly to an arrival angle via the interferometry
    equation.
    """

    name: str = "phase_interferometry"

    def __init__(
        self,
        config: DOAEngineConfig,
        calibration_offset: float = 0.0,
    ) -> None:
        """
        Parameters
        ----------
        calibration_offset : float
            Phase offset (radians) to subtract from raw Δφ measurements.
            Should be loaded from the CalibrationManager at startup.
        """
        super().__init__(config)
        self.calibration_offset = calibration_offset  # can be updated at runtime

    def estimate(
        self,
        x1: np.ndarray,
        x2: np.ndarray,
        quality: SignalQuality,
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        Estimate DOA from the inter-channel phase difference.

        Phase difference convention
        ---------------------------
        Δφ = ∠[ x2 · x1* ]

        Positive Δφ → x2 leads x1 in phase → wavefront arrives at element 1
        first → source is on the positive-angle (right) side.

        Parameters
        ----------
        x1, x2  : IQ arrays from left (RX1) and right (RX2) channels.
        quality  : pre-computed metrics (phase_difference, phase_variance, snr_db).

        Returns
        -------
        angle_deg  : DOA estimate (degrees).
        confidence : 0–1, based on phase stability and SNR.
        spectrum   : None (phase interferometry produces a single-valued estimate).
        """
        # ── Phase measurement ──────────────────────────────────────────────
        # Use the pre-computed circular-mean phase from quality metrics when
        # available; re-compute here to stay self-contained and allow
        # independent testing of this module.
        mean_phase, phase_var = averaged_phase_difference(x1, x2)

        # ── DOA conversion ────────────────────────────────────────────────
        angle_deg, ambiguous = phase_to_doa(
            phase_rad=mean_phase,
            wavelength=self.config.array.wavelength,
            spacing=self.config.array.spacing,
            calibration_offset=self.calibration_offset,
        )

        # ── Confidence ────────────────────────────────────────────────────
        # Phase stability: 1 − variance (0=noisy, 1=stable)
        phase_stability = float(np.clip(1.0 - phase_var, 0.0, 1.0))
        snr_score = float(np.clip(quality.snr_db / 30.0, 0.0, 1.0))
        confidence = float(0.6 * phase_stability + 0.4 * snr_score)

        # Penalise ambiguous readings (|argument| > 1 was clamped)
        if ambiguous:
            confidence *= 0.4

        return angle_deg, float(np.clip(confidence, 0.0, 1.0)), None
