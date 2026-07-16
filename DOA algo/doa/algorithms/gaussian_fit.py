"""
doa/algorithms/gaussian_fit.py
================================
Algorithm 3 — Gaussian Curve Fit

Method
------
First, a conventional delay-and-sum (DAS) beam scan is performed over
−90° … +90°.  This produces a coarse power spectrum P(θ) with a peak
near the true DOA.

A Gaussian function is then fitted to the main lobe region of P(θ):

    G(θ) = A · exp( −(θ − μ)² / (2σ²) ) + B

Parameters: A (peak amplitude), μ (mean = DOA estimate), σ (width), B (offset).
Fitting is performed with scipy.optimize.curve_fit using the DAS peak as
the initial guess for μ.

The fitted μ refines the DAS peak estimate, reducing quantisation error
from the discrete angular grid (from 0.5° grid spacing to sub-degree
precision).

Why Gaussian?
-------------
The array's angular response (beam pattern) near the main lobe of a
two-element array is approximately Gaussian for typical electrical
spacings.  The sinc-like mainlobe of the DAS beamformer can be modelled
as Gaussian near the peak without significant error.

Fallback
--------
If the Gaussian fit fails (e.g. insufficient SNR, flat spectrum, or
scipy not available), falls back to reporting the DAS peak angle with
reduced confidence.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

from . import DOAAlgorithm
from ..config import DOAEngineConfig
from ..covariance import estimate_covariance
from ..steering_vectors import steering_matrix
from ..utils import SignalQuality

logger = logging.getLogger(__name__)

try:
    from scipy.optimize import curve_fit as _scipy_curve_fit
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False
    logger.warning("scipy not available; GaussianFit will fall back to DAS peak only.")


def _gaussian(theta: np.ndarray, A: float, mu: float, sigma: float, B: float) -> np.ndarray:
    """Gaussian function:  G(θ) = A·exp(−(θ−μ)²/(2σ²)) + B."""
    return A * np.exp(-0.5 * ((theta - mu) / sigma) ** 2) + B


class GaussianFitAlgorithm(DOAAlgorithm):
    """
    Gaussian-fit DOA estimator.

    Fits a Gaussian to the DAS beam power spectrum to sub-grid precision.
    """

    name: str = "gaussian_fit"

    def __init__(
        self,
        config: DOAEngineConfig,
        fit_window_deg: float = 30.0,
    ) -> None:
        """
        Parameters
        ----------
        fit_window_deg : float
            Half-width of the fitting window around the DAS peak.
            Only samples within ±fit_window_deg of the coarse peak are used
            for the fit.  Reduces sensitivity to sidelobes.
        """
        super().__init__(config)
        self._window = float(fit_window_deg)
        self._scan = config.scan_angles                       # (M,)
        self._A = steering_matrix(self._scan, config.array)  # (N, M)

    def estimate(
        self,
        x1: np.ndarray,
        x2: np.ndarray,
        quality: SignalQuality,
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        Estimate DOA via Gaussian fit on the DAS beam spectrum.

        Returns
        -------
        angle_deg  : Gaussian peak μ (degrees).
        confidence : 0–1 based on fit quality and signal quality.
        spectrum   : DAS beam power spectrum over scan_angles.
        """
        # ── Step 1: Build DAS spectrum ────────────────────────────────────
        x = np.vstack([x1, x2])                             # (2, L)
        r = estimate_covariance(x, self.config.diagonal_loading)

        # DAS power:  P(θ) = a^H(θ)·R·a(θ) / N²
        n = x.shape[0]
        # Vectorised:  diag(A^H · R · A) — shape (M,)
        ar = self._A.conj().T @ r                           # (M, N)
        spectrum = np.real(np.einsum('ij,ji->i', ar, self._A)) / (n ** 2)
        spectrum = np.clip(spectrum, 0.0, None)

        # ── Step 2: Coarse DAS peak ───────────────────────────────────────
        peak_idx = int(np.argmax(spectrum))
        coarse_angle = float(self._scan[peak_idx])

        # ── Step 3: Gaussian fit in a window around the peak ─────────────
        if not _SCIPY_AVAILABLE:
            # No scipy: return DAS peak with lower confidence
            confidence = float(np.clip(quality.quality_score * 0.7, 0.0, 1.0))
            return coarse_angle, confidence, spectrum

        window_mask = np.abs(self._scan - coarse_angle) <= self._window
        theta_window = self._scan[window_mask]
        power_window = spectrum[window_mask]

        if len(theta_window) < 4:
            confidence = float(np.clip(quality.quality_score * 0.7, 0.0, 1.0))
            return coarse_angle, confidence, spectrum

        # Initial parameter guess
        A0 = float(np.max(power_window) - np.min(power_window))
        mu0 = coarse_angle
        sigma0 = self._window / 2.0
        B0 = float(np.min(power_window))

        try:
            popt, pcov = _scipy_curve_fit(
                _gaussian,
                theta_window,
                power_window,
                p0=[A0, mu0, sigma0, B0],
                maxfev=1000,
                bounds=(
                    [0.0, coarse_angle - self._window, 1.0, -np.inf],
                    [np.inf, coarse_angle + self._window, 90.0, np.inf],
                ),
            )
            A_fit, mu_fit, sigma_fit, B_fit = popt

            # Clamp result to scan range
            mu_fit = float(np.clip(mu_fit, self._scan[0], self._scan[-1]))

            # ── Confidence ────────────────────────────────────────────────
            # Fit uncertainty: sqrt of diagonal of covariance matrix for μ
            try:
                mu_std = float(np.sqrt(pcov[1, 1]))
            except (ValueError, IndexError):
                mu_std = float(self._window)
            # Map std-dev to [0,1]: small std → high confidence
            fit_score = float(np.clip(1.0 - mu_std / self._window, 0.0, 1.0))
            confidence = float(np.clip(0.6 * fit_score + 0.4 * quality.quality_score, 0.0, 1.0))

            return mu_fit, confidence, spectrum

        except (RuntimeError, ValueError) as exc:
            logger.debug("Gaussian fit failed: %s; using DAS peak.", exc)
            confidence = float(np.clip(quality.quality_score * 0.7, 0.0, 1.0))
            return coarse_angle, confidence, spectrum
