"""
doa/algorithms/mvdr.py
=======================
Algorithm 6 — MVDR (Minimum Variance Distortionless Response / Capon)

Theory
------
The Capon beamformer minimises the output power subject to the constraint
that the response in the look direction equals unity (distortionless):

    minimise   w^H · R · w
    subject to  w^H · a(θ) = 1

The solution is the MVDR weight vector:

    w_MVDR(θ) = R⁻¹ · a(θ) / ( a^H(θ) · R⁻¹ · a(θ) )

The output (pseudo-) power spectrum is:

    P_MVDR(θ) = 1 / ( a^H(θ) · R⁻¹ · a(θ) )

Properties
----------
• Higher angular resolution than DAS: MVDR adapts nulls towards
  interferers, sharpening the mainlobe.
• For N=2 and 1 source the resolution improvement over DAS is modest,
  but the sidelobe suppression is significant.
• Requires R⁻¹: ill-conditioned at low SNR.  Diagonal loading stabilises
  the inversion:  R_reg = R + δ·I  (see covariance.py).
• Peak location is robust; absolute level is not calibrated.

Vectorised inversion
--------------------
For N=2 we could use the closed-form inverse, but we use np.linalg.inv
for generality (easily extended to N>2 in future).

The vectorised spectrum computation uses the pre-inverted matrix R⁻¹:

    P_MVDR(θ_m) = 1 / real( a^H(θ_m) · R⁻¹ · a(θ_m) )

Computed as diag(A^H · R⁻¹ · A)^{−1} in one matrix multiply.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

from . import DOAAlgorithm
from ..confidence import spectrum_confidence
from ..config import DOAEngineConfig
from ..covariance import estimate_covariance
from ..steering_vectors import steering_matrix
from ..utils import SignalQuality

logger = logging.getLogger(__name__)


class MVDRAlgorithm(DOAAlgorithm):
    """MVDR (Capon) beamformer — adaptive spectral DOA estimator."""

    name: str = "mvdr"

    def __init__(self, config: DOAEngineConfig) -> None:
        super().__init__(config)
        self._scan = config.scan_angles                       # (M,)
        self._A = steering_matrix(self._scan, config.array)  # (N, M)

    def estimate(
        self,
        x1: np.ndarray,
        x2: np.ndarray,
        quality: SignalQuality,
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        MVDR pseudo-spectrum DOA estimate.

        Parameters
        ----------
        x1, x2  : IQ arrays (L samples each).
        quality  : pre-computed quality metrics (SNR used in confidence).

        Returns
        -------
        angle_deg  : DOA estimate (degrees).
        confidence : spectrum_confidence(PSLR, quality).
        spectrum   : MVDR pseudo-spectrum over scan_angles.
        """
        # ── Covariance matrix R (N × N) with diagonal loading ────────────
        x = np.vstack([x1, x2])
        r = estimate_covariance(x, self.config.diagonal_loading)

        # ── R⁻¹ ──────────────────────────────────────────────────────────
        try:
            r_inv = np.linalg.inv(r)
        except np.linalg.LinAlgError:
            logger.warning("MVDR: R inversion failed; falling back to DAS peak.")
            # Graceful fallback: flat spectrum, return broadside
            spectrum = np.ones(len(self._scan))
            return 0.0, 0.0, spectrum

        # ── MVDR pseudo-spectrum ──────────────────────────────────────────
        # P_MVDR(θ_m) = 1 / real( a^H · R⁻¹ · a )
        #
        # Vectorised:
        #   denominator_m = real( diag(A^H · R⁻¹ · A) )
        #   P_MVDR_m      = 1 / denominator_m
        #
        ri_a = r_inv @ self._A                               # (N, M)
        denom = np.real(np.einsum('nm,nm->m', self._A.conj(), ri_a))
        # Guard against numerical zeros in denominator
        denom = np.clip(denom, 1e-30, None)
        spectrum = 1.0 / denom
        spectrum = np.clip(spectrum, 0.0, None)

        # ── Peak detection ────────────────────────────────────────────────
        peak_idx = int(np.argmax(spectrum))
        angle_deg = float(self._scan[peak_idx])

        # ── Confidence ────────────────────────────────────────────────────
        confidence = spectrum_confidence(spectrum, self._scan, quality)

        return angle_deg, confidence, spectrum
