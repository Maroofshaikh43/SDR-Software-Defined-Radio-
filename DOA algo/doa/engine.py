"""
doa/engine.py
=============
DOA processing engine — the single entry point for the main script.

This class orchestrates the full pipeline:

    IQ data (x1, x2)
        │
        ▼
    Calibration correction
        │
        ▼
    Quality metrics  (covariance, phase, correlation)
        │
        ▼
    Adaptive algorithm selection
        │
        ▼
    DOA algorithm  (angle, confidence, spectrum)
        │
        ▼
    Kalman filter  (filtered_angle)
        │
        ▼
    DOAResult

Usage
-----
    from doa import DOAEngine
    from doa.config import DOAEngineConfig, ArrayConfig

    cfg = DOAEngineConfig(array=ArrayConfig(frequency=2.4e9, spacing=0.065))
    engine = DOAEngine(cfg)

    result = engine.process(x1, x2)          # x1, x2: np.ndarray complex
    print(result.to_dict())
"""
from __future__ import annotations

import logging
import time
from typing import Dict, Optional

import numpy as np

from .algorithms.beamforming import BeamformingAlgorithm
from .algorithms.gaussian_fit import GaussianFitAlgorithm
from .algorithms.music import MUSICAlgorithm
from .algorithms.mvdr import MVDRAlgorithm
from .algorithms.phase_interferometry import PhaseInterferometryAlgorithm
from .algorithms.rssi_max import RSSIMaxAlgorithm
from .algorithms.weighted_centroid import WeightedCentroidAlgorithm
from .calibration import CalibrationManager
from .confidence import compute_quality_metrics
from .covariance import estimate_covariance, signal_noise_power
from .kalman_tracker import KalmanAngleTracker
from .config import DOAEngineConfig
from .phase_processing import averaged_phase_difference, cross_correlation_magnitude
from .selector import select_algorithm
from .utils import DOAResult, SignalQuality

logger = logging.getLogger(__name__)


class DOAEngine:
    """
    Modular, adaptive DOA processing engine for a two-element array.

    Parameters
    ----------
    config      : DOAEngineConfig
        Physical array parameters and algorithm thresholds.
    calibration : CalibrationManager or None
        If None, a default (uncalibrated) manager is created.
    """

    def __init__(
        self,
        config: Optional[DOAEngineConfig] = None,
        calibration: Optional[CalibrationManager] = None,
    ) -> None:
        self.config = config or DOAEngineConfig()
        self.calibration = calibration or CalibrationManager(self.config.calibration_path)

        # ── Instantiate all algorithms ────────────────────────────────────
        cal_offset = self.calibration.phase_offset
        self._algorithms: Dict[str, object] = {
            "rssi_max": RSSIMaxAlgorithm(self.config),
            "weighted_centroid": WeightedCentroidAlgorithm(self.config),
            "gaussian_fit": GaussianFitAlgorithm(self.config),
            "phase_interferometry": PhaseInterferometryAlgorithm(self.config, cal_offset),
            "beamforming": BeamformingAlgorithm(self.config),
            "mvdr": MVDRAlgorithm(self.config),
            "music": MUSICAlgorithm(self.config),
        }

        # ── Kalman filter ─────────────────────────────────────────────────
        self._kalman = KalmanAngleTracker(
            process_noise=self.config.kalman_process_noise,
            measurement_noise=self.config.kalman_measurement_noise,
        )

        # Track whether a signal was present last cycle (for Kalman reset)
        self._last_had_signal = False

    # ── Public interface ──────────────────────────────────────────────────
    def process(
        self,
        x1: np.ndarray,
        x2: np.ndarray,
        force_algorithm: Optional[str] = None,
    ) -> DOAResult:
        """
        Run the full DOA pipeline on one block of IQ data.

        Parameters
        ----------
        x1 : np.ndarray, shape (L,), complex64 or complex128
            IQ samples from the Left antenna (RX1 / channel 0).
        x2 : np.ndarray, shape (L,), complex64 or complex128
            IQ samples from the Right antenna (RX2 / channel 1).
        force_algorithm : str or None
            Override adaptive selection.  One of the keys in self._algorithms.

        Returns
        -------
        result : DOAResult
            Complete per-cycle output including angle, confidence, quality,
            spectra, and calibration status.
        """
        t0 = time.time()

        # ── Ensure complex128 for numerical stability ─────────────────────
        x1 = np.asarray(x1, dtype=np.complex128)
        x2 = np.asarray(x2, dtype=np.complex128)

        # ── Calibration corrections ───────────────────────────────────────
        # Apply IQ phase-imbalance correction to the right channel.
        # The phase offset is passed directly to the phase-interferometry
        # algorithm so only one place handles it.
        x2_cal = self.calibration.correct_x2(x2)

        # ── Quality metrics ───────────────────────────────────────────────
        quality, r = self._compute_quality(x1, x2_cal)

        # ── Adaptive algorithm selection ──────────────────────────────────
        algo_name = force_algorithm if force_algorithm else select_algorithm(quality, self.config)
        algorithm = self._algorithms.get(algo_name)
        if algorithm is None:
            logger.warning("Unknown algorithm '%s'; falling back to weighted_centroid.", algo_name)
            algo_name = "weighted_centroid"
            algorithm = self._algorithms["weighted_centroid"]

        # ── Run selected algorithm ────────────────────────────────────────
        try:
            raw_angle, confidence, spectrum = algorithm.estimate(x1, x2_cal, quality)
        except Exception as exc:
            logger.error("Algorithm '%s' raised %s; falling back to weighted_centroid.", algo_name, exc)
            raw_angle, confidence, spectrum = self._algorithms["weighted_centroid"].estimate(
                x1, x2_cal, quality
            )
            algo_name = "weighted_centroid (fallback)"

        raw_angle = float(np.clip(raw_angle, -90.0, 90.0))

        # ── Kalman filter ─────────────────────────────────────────────────
        filtered_angle, _ = self._kalman.update(raw_angle)
        filtered_angle = float(np.clip(filtered_angle, -90.0, 90.0))

        # ── Collect spectra per algorithm type ────────────────────────────
        beam_spectrum = spectrum if "beamform" in algo_name or "gaussian" in algo_name else None
        music_spectrum = spectrum if "music" in algo_name else None
        mvdr_spectrum = spectrum if "mvdr" in algo_name else None

        # Peak beam power
        beam_power = float(np.max(spectrum)) if spectrum is not None else 0.0

        # ── Assemble result ───────────────────────────────────────────────
        result = DOAResult(
            timestamp=t0,
            algorithm_used=algo_name,
            raw_angle=raw_angle,
            filtered_angle=filtered_angle,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            quality=quality,
            beam_power=beam_power,
            beam_spectrum=beam_spectrum,
            music_spectrum=music_spectrum,
            mvdr_spectrum=mvdr_spectrum,
            calibration_status=self.calibration.status,
        )

        # RSSI calibration correction (applied to result only, not to algorithms)
        result.quality.rssi_left, result.quality.rssi_right = self.calibration.correct_rssi(
            quality.rssi_left, quality.rssi_right
        )

        return result

    def reset_tracker(self) -> None:
        """Reset Kalman filter (call when signal is lost and re-acquired)."""
        self._kalman.reset()

    def update_calibration_offset(self, offset_rad: float) -> None:
        """
        Update the phase calibration offset at runtime (after recalibration).

        Parameters
        ----------
        offset_rad : float
            New phase offset in radians.
        """
        phase_algo = self._algorithms.get("phase_interferometry")
        if phase_algo is not None:
            phase_algo.calibration_offset = offset_rad  # type: ignore[attr-defined]

    # ── Internal helpers ──────────────────────────────────────────────────
    def _compute_quality(
        self, x1: np.ndarray, x2: np.ndarray
    ) -> tuple[SignalQuality, np.ndarray]:
        """
        Compute signal quality metrics and covariance matrix.

        All expensive computations (covariance, phase averaging, correlation)
        are done once here and shared across all algorithms via the
        SignalQuality struct and the returned covariance matrix.

        Returns
        -------
        quality : SignalQuality
        r       : np.ndarray (2×2) — covariance matrix (for downstream use)
        """
        # Data matrix (N × L)
        x = np.vstack([x1, x2])

        # Covariance matrix
        r = estimate_covariance(x, self.config.diagonal_loading)

        # Signal / noise power from eigenvalue decomposition
        signal_power, noise_power = signal_noise_power(r)

        # Phase metrics: circular mean and variance of per-sample Δφ
        phase_diff, phase_var = averaged_phase_difference(x1, x2)

        # Channel coherence / cross-correlation
        correlation = cross_correlation_magnitude(x1, x2)

        quality = compute_quality_metrics(
            x1, x2,
            signal_power, noise_power,
            phase_diff, phase_var,
            correlation,
        )

        return quality, r
