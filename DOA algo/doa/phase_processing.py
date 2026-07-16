"""
doa/phase_processing.py
=======================
Phase difference extraction for two-channel interferometry.

Background
----------
Because both RX channels of the USRP B210 share a single TCXO reference,
they are phase-coherent: the carrier phase between the two ADC streams is
deterministic and drifts very slowly (seconds to minutes timescale).

Per-sample phase difference
---------------------------
For each time sample t:

    Δφ(t) = ∠[ x2(t) · x1*(t) ]

This is the instantaneous phase of x2 relative to x1.

Circular mean (coherent average)
---------------------------------
Arithmetic averaging of angles fails at the ±π wrap boundary.  Instead,
we average the unit-complex cross-product phasors (vector mean on the
unit circle) and extract the angle of their sum:

    ê(t) = x2(t) · x1*(t) / |x2(t) · x1*(t)|
    Δφ_mean = ∠[ (1/L) Σ_t ê(t) ]

The magnitude of the mean phasor |R̄| ∈ [0,1] quantifies phase stability:
    |R̄| → 1  perfect coherence (single tone, high SNR)
    |R̄| → 0  random phase (pure noise or two uncorrelated sources)

Circular variance
-----------------
    V = 1 − |R̄|          (0 = coherent, 1 = uniform/random)

Cross-correlation coefficient
------------------------------
Normalised coherence between the two channels (0–1):

    γ = |E[x1 · x2*]| / sqrt(E[|x1|²] · E[|x2|²])
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def instantaneous_phase_difference(
    x1: np.ndarray,
    x2: np.ndarray,
) -> np.ndarray:
    """
    Per-sample phase difference  Δφ(t) = ∠[ x2(t) · x1*(t) ].

    Parameters
    ----------
    x1, x2 : np.ndarray, shape (L,), complex
        IQ samples from left (RX1) and right (RX2) channels.

    Returns
    -------
    dphi : np.ndarray, shape (L,), float
        Phase differences in radians, range (−π, +π].
    """
    cross = x2 * np.conj(x1)
    return np.angle(cross)


def averaged_phase_difference(
    x1: np.ndarray,
    x2: np.ndarray,
) -> Tuple[float, float]:
    """
    Circular mean and variance of the per-sample phase differences.

    Parameters
    ----------
    x1, x2 : np.ndarray, shape (L,), complex
        IQ samples from left and right channels.

    Returns
    -------
    mean_phase_rad : float
        Circular mean of Δφ(t), in radians.
    phase_variance : float
        Circular variance in [0, 1].  0 = perfectly coherent; 1 = random.
    """
    cross = x2 * np.conj(x1)
    # Normalise to unit magnitude to get only phase information
    magnitude = np.abs(cross) + 1e-30
    unit_cross = cross / magnitude
    # Vector mean on the unit circle
    mean_phasor = np.mean(unit_cross)
    mean_phase = float(np.angle(mean_phasor))
    # Circular variance:  V = 1 − |mean_phasor|
    phase_variance = float(1.0 - np.abs(mean_phasor))
    return mean_phase, phase_variance


def phase_to_doa(
    phase_rad: float,
    wavelength: float,
    spacing: float,
    calibration_offset: float = 0.0,
) -> Tuple[float, bool]:
    """
    Convert a measured inter-element phase difference to a DOA angle.

    Derivation
    ----------
    The extra path length the wavefront travels to reach element 1
    compared to element 0 is:

        Δr = d · sin(θ)

    The corresponding phase difference (element 1 leads element 0 for
    positive θ) is:

        Δφ = 2π · d · sin(θ) / λ

    Solving for θ:

        θ = arcsin( λ · Δφ / (2π · d) )

    Ambiguity
    ---------
    The argument of arcsin must lie in [−1, 1].  This is satisfied when:

        |d · sin(θ)| / λ ≤ 0.5   →   d/λ ≤ 0.5

    For d/λ = 0.52 the unambiguous range is ±74.3°.  Phase measurements
    corresponding to |θ| > 74.3° will produce |argument| > 1 and are
    clamped; the `ambiguous` flag is set True so the caller can lower the
    confidence or fall back to another algorithm.

    Parameters
    ----------
    phase_rad : float
        Measured phase difference Δφ (radians), before calibration correction.
    wavelength : float
        Carrier wavelength λ (metres).
    spacing : float
        Antenna spacing d (metres).
    calibration_offset : float
        Phase offset from calibration (radians).  Subtracted from phase_rad
        before conversion.  0.0 when uncalibrated.

    Returns
    -------
    angle_deg : float
        Estimated DOA in degrees, clamped to [−90°, +90°].
    ambiguous : bool
        True if the arcsin argument exceeded ±1 (wrap-around detected).
    """
    corrected_phase = phase_rad - calibration_offset

    # arcsin argument:  λ · Δφ / (2π · d)
    argument = (wavelength * corrected_phase) / (2.0 * np.pi * spacing)

    ambiguous = bool(abs(argument) > 1.0)
    argument = float(np.clip(argument, -1.0, 1.0))
    angle_deg = float(np.degrees(np.arcsin(argument)))
    return angle_deg, ambiguous


def cross_correlation_magnitude(
    x1: np.ndarray,
    x2: np.ndarray,
) -> float:
    """
    Normalised cross-correlation magnitude (channel coherence).

    γ = |E[x1 · x2*]| / sqrt(E[|x1|²] · E[|x2|²])

    Returns a value in [0, 1]:
        1.0 → perfectly coherent channels (deterministic signal)
        0.0 → completely uncorrelated (independent noise)

    Used as the primary quality gate for phase-based algorithm selection.
    """
    cross_mean = np.abs(np.mean(x1 * np.conj(x2)))
    power1 = np.sqrt(np.mean(np.abs(x1) ** 2))
    power2 = np.sqrt(np.mean(np.abs(x2) ** 2))
    denom = power1 * power2
    if denom < 1e-30:
        return 0.0
    return float(np.clip(cross_mean / denom, 0.0, 1.0))
