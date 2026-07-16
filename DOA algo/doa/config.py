"""
doa/config.py
=============
Central configuration for the DOA engine.

All physical constants and tunable runtime parameters live here so that
the rest of the codebase never hard-codes antenna geometry or SNR thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

# ── Physical constant ──────────────────────────────────────────────────────────
C: float = 299_792_458.0  # speed of light, m/s


# ── Array geometry ─────────────────────────────────────────────────────────────
@dataclass
class ArrayConfig:
    """
    Physical description of the two-element antenna array.

    Coordinate convention
    ---------------------
    Elements lie along the x-axis.  Element 0 (Left / RX1) sits at the
    origin; Element 1 (Right / RX2) sits at x = spacing.

    Positive angle = signal arrives from the right of boresight (0°).
    Negative angle = signal arrives from the left.

    Phase difference convention
    ---------------------------
    For a far-field source at angle θ, the wavefront reaches element 0
    before element 1 when θ < 0 (left of broadside) and after element 1
    when θ > 0.  The measured phase at element 1 relative to element 0 is:

        Δφ = 2π · d · sin(θ) / λ

    So a positive Δφ corresponds to a positive (right-of-centre) DOA.
    """

    frequency: float = 2.4e9    # carrier, Hz
    spacing: float = 0.065      # d, metres  (6.5 cm centre-to-centre)
    num_elements: int = 2

    # Nominal DOA angles for RSSI-only algorithms (degrees).
    # These are the "pointing" directions of each patch antenna; used only
    # when phase information is unavailable.  For co-boresighted patches
    # separated horizontally, ±45° is a reasonable midpoint between the
    # array broadside (0°) and the physical endfire limits (±90°).
    rssi_angles: Tuple[float, float] = (-45.0, 45.0)

    # ── Derived properties ───────────────────────────────────────────────
    @property
    def wavelength(self) -> float:
        """λ = c / f  (metres)."""
        return C / self.frequency

    @property
    def d_over_lambda(self) -> float:
        """
        Normalised spacing d/λ.

        Unambiguous interferometry requires d/λ ≤ 0.5.
        Our d/λ = 0.52, giving an unambiguous range of ±74.3°.
        """
        return self.spacing / self.wavelength

    @property
    def positions(self) -> np.ndarray:
        """Element positions along the x-axis (metres).  Element 0 at origin."""
        return np.array([0.0, self.spacing])

    @property
    def unambiguous_range_deg(self) -> float:
        """
        Maximum unambiguous DOA angle for phase interferometry (degrees).

        Unambiguous when  |d · sin(θ) / λ| ≤ 0.5
        ⟹  |sin(θ)| ≤ λ / (2d)
        ⟹  θ_max = arcsin(λ / 2d)

        For d=6.5 cm, λ=12.5 cm:  θ_max = arcsin(0.962) ≈ 74.3°
        """
        ratio = min(1.0, self.wavelength / (2.0 * self.spacing))
        return float(np.degrees(np.arcsin(ratio)))

    @property
    def phase_sensitivity(self) -> float:
        """
        Phase difference per degree of DOA (rad/deg), evaluated near broadside.

        dΔφ/dθ |_{θ=0} = 2π · d · cos(0) / λ = 2π · d/λ   [rad/rad]
                                                             converted to rad/deg.
        """
        return float((2.0 * np.pi * self.d_over_lambda) * (np.pi / 180.0))


# ── Engine runtime parameters ──────────────────────────────────────────────────
@dataclass
class DOAEngineConfig:
    """
    Runtime parameters for the DOA processing engine.

    Adaptive algorithm selection uses SNR and phase-coherence thresholds
    to pick the best available algorithm for the current signal conditions.
    """

    array: ArrayConfig = field(default_factory=ArrayConfig)

    # Angular scan grid used by spectral algorithms (beamforming, MVDR, MUSIC).
    # 361 points = 0.5° resolution from -90° to +90°.
    scan_angles: np.ndarray = field(
        default_factory=lambda: np.linspace(-90.0, 90.0, 361)
    )

    # ── Adaptive selection thresholds (SNR in dB) ────────────────────────
    # Algorithm is used when SNR ≥ threshold AND any additional conditions met.
    snr_music_threshold: float = 15.0      # MUSIC requires high SNR for accurate noise subspace
    snr_mvdr_threshold: float = 8.0        # MVDR more robust than MUSIC at medium SNR
    snr_beamform_threshold: float = 3.0    # DAS beamforming works at low-to-medium SNR
    snr_phase_threshold: float = 0.0       # Phase interferometry needs coherent signal
    snr_gaussian_threshold: float = -5.0   # Gaussian fit on beam spectrum, works weak signal

    # Minimum cross-channel coherence (0–1) to trust phase-based methods.
    # Below this the B210 oscillator is still locked but channel phase is
    # too noisy to extract a useful Δφ.
    min_coherence_for_phase: float = 0.55

    # ── Kalman filter ────────────────────────────────────────────────────
    # process_noise: larger → tracks faster motion, noisier output (deg²/s)
    # measurement_noise: larger → smoother output, slower response (deg)
    kalman_process_noise: float = 1.0
    kalman_measurement_noise: float = 5.0

    # ── Covariance matrix regularisation ─────────────────────────────────
    # Fraction of trace(R)/N added to diagonal before inversion (MVDR/MUSIC).
    diagonal_loading: float = 1e-4

    # ── Calibration ──────────────────────────────────────────────────────
    calibration_path: str = "doa_calibration.json"
