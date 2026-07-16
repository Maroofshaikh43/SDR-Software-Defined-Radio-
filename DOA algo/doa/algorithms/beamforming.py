"""
doa/algorithms/beamforming.py
==============================
Algorithm 5 — Delay-and-Sum (Conventional) Beamformer

Theory
------
The delay-and-sum beamformer steers a virtual "look direction" θ by
phase-shifting each channel to compensate for the inter-element delay,
then summing.  The output power at each steering angle is:

    P_DAS(θ) = a^H(θ) · R · a(θ)

where:
    a(θ) ∈ ℂ^N   — steering vector (unit-magnitude per element)
    R    ∈ ℂ^{N×N} — sample covariance matrix
    N              — number of array elements (2 here)

Dividing by N² normalises the output to [0, 1] for unit-power signals:

    P_DAS(θ) = a^H(θ) · R · a(θ) / N²

The angle θ̂ that maximises P_DAS(θ) is the DOA estimate:

    θ̂ = argmax_θ  P_DAS(θ)

Properties
----------
• Resolution: the DAS mainlobe width is approximately λ/d (rad), which
  equals 1/d_λ in normalised frequency.  For d/λ = 0.52 this is ~110°
  (−3 dB beamwidth), providing very coarse angular resolution.
• Sidelobes: for N=2, the first sidelobe is only ~13 dB below the peak
  (classical uniform linear array behaviour).
• Robustness: DAS works at low SNR; no matrix inversion required.
• No ambiguity handling needed: the DAS spectrum has a single locus of
  peaks (no grating lobes for d/λ < 1).

Vectorised implementation
--------------------------
The scan over M angles is done in one matrix multiply using the
pre-computed steering matrix A (N×M):

    diag(A^H · R · A)   =   row-wise dot of (R·A)^T with A^*

which avoids the O(N²·M) Python loop.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from . import DOAAlgorithm
from ..confidence import spectrum_confidence
from ..config import DOAEngineConfig
from ..covariance import estimate_covariance
from ..steering_vectors import steering_matrix
from ..utils import SignalQuality


class BeamformingAlgorithm(DOAAlgorithm):
    """Delay-and-Sum conventional beamformer."""

    name: str = "beamforming"

    def __init__(self, config: DOAEngineConfig) -> None:
        super().__init__(config)
        self._scan = config.scan_angles                       # (M,)
        # Pre-compute steering matrix:  A[n, m] = a_n(θ_m)
        self._A = steering_matrix(self._scan, config.array)  # (N, M)
        self._n = config.array.num_elements

    def estimate(
        self,
        x1: np.ndarray,
        x2: np.ndarray,
        quality: SignalQuality,
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        DAS beamformer DOA estimate.

        Parameters
        ----------
        x1, x2  : IQ arrays from left and right channels (L samples each).
        quality  : pre-computed quality metrics.

        Returns
        -------
        angle_deg  : DOA estimate (degrees) — angle of peak beam power.
        confidence : spectrum_confidence(PSLR, quality).
        spectrum   : DAS power spectrum over scan_angles, shape (M,).
        """
        # ── Data matrix X (N × L) ─────────────────────────────────────────
        x = np.vstack([x1, x2])

        # ── Covariance matrix R (N × N) ───────────────────────────────────
        r = estimate_covariance(x, self.config.diagonal_loading)

        # ── DAS spectrum ──────────────────────────────────────────────────
        # P(θ_m) = a^H(θ_m) · R · a(θ_m) / N²
        #
        # Vectorised: compute R·A (N×M), then element-wise multiply with
        # conj(A) and sum over antenna dimension:
        #
        #   P_m = Σ_n  (R·A)_nm * conj(A_nm)   = diag(A^H · R · A)
        #
        ra = r @ self._A                                      # (N, M)
        spectrum = np.real(np.einsum('nm,nm->m', self._A.conj(), ra))
        spectrum = spectrum / (self._n ** 2)
        spectrum = np.clip(spectrum, 0.0, None)

        # ── Peak detection ────────────────────────────────────────────────
        peak_idx = int(np.argmax(spectrum))
        angle_deg = float(self._scan[peak_idx])
        beam_power = float(spectrum[peak_idx])

        # ── Confidence ────────────────────────────────────────────────────
        confidence = spectrum_confidence(spectrum, self._scan, quality)

        return angle_deg, confidence, spectrum

    def beam_power_at(self, angle_deg: float, r: np.ndarray) -> float:
        """
        Evaluate DAS power at a single angle (useful for diagnostics).

        Parameters
        ----------
        angle_deg : float
            Steering angle in degrees.
        r : np.ndarray, shape (N, N)
            Pre-computed covariance matrix.

        Returns
        -------
        power : float
        """
        from ..steering_vectors import steering_vector
        a = steering_vector(angle_deg, self.config.array)
        return float(np.real(a.conj() @ r @ a)) / (self._n ** 2)
