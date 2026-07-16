"""
doa/algorithms/music.py
========================
Algorithm 7 — MUSIC (MUltiple SIgnal Classification)

Theory
------
MUSIC exploits the eigenstructure of the array covariance matrix.
Under the model  R = A·S·A^H + σ_n²·I  (1 source, white noise):

    Eigenvalues:   λ_0 ≥ λ_1   (2×2 matrix, 1 source)

    Signal subspace  E_S ∈ ℂ^{N×1} : eigenvector for λ_0
    Noise subspace   E_N ∈ ℂ^{N×1} : eigenvector for λ_1

In the absence of noise, the true steering vector a(θ_0) lies entirely
in the signal subspace and is orthogonal to the noise subspace:

    E_N^H · a(θ_0) = 0

So the MUSIC pseudo-spectrum

    P_MUSIC(θ) = 1 / |E_N^H · a(θ)|²

peaks sharply at the true DOA θ_0 (denominator → 0) and is small
elsewhere (denominator bounded away from 0).

For N=2, d_sources=1
---------------------
    Noise subspace  = span of the single smallest eigenvector  E_N (2×1)
    MUSIC spectrum  = 1 / (a^H · E_N · E_N^H · a)
                    = 1 / |E_N^H · a|²

This is the simplest MUSIC case: a rank-1 noise subspace.
It works correctly for one drone (one signal source).

Implementation notes
--------------------
• np.linalg.eigh (not eig) is used because R is Hermitian — it guarantees
  real eigenvalues and numerically stable eigenvectors.
• Eigenvalues returned by eigh are in ascending order (smallest first).
• Diagonal loading is applied before decomposition to prevent the noise
  eigenvalue from collapsing to zero at high SNR (which would make the
  null-space numerically ill-conditioned).
• The spectrum is normalised to its maximum so that confidence scoring
  based on PSLR is independent of absolute signal level.

Limitations
-----------
• Designed for 1 source: with 2 sources, the noise subspace collapses to
  zero dimension (N − d_sources = 0) and MUSIC fails.
• Requires ≥ N snapshots for R to be full rank (easily met in practice).
• Sensitive to model mismatch (array calibration errors).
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


class MUSICAlgorithm(DOAAlgorithm):
    """
    MUSIC DOA estimator for a single signal source.

    Produces the sharpest pseudo-spectrum of all implemented algorithms
    but requires high SNR and a well-conditioned covariance matrix.
    """

    name: str = "music"

    def __init__(self, config: DOAEngineConfig, num_sources: int = 1) -> None:
        """
        Parameters
        ----------
        num_sources : int
            Number of signal sources to account for.  Must be < N (num_elements).
            Currently fixed at 1 (one drone at a time).
        """
        super().__init__(config)
        self._num_sources = num_sources
        self._scan = config.scan_angles                       # (M,)
        self._A = steering_matrix(self._scan, config.array)  # (N, M)
        n = config.array.num_elements
        if num_sources >= n:
            raise ValueError(
                f"num_sources ({num_sources}) must be < num_elements ({n}) for MUSIC."
            )

    def estimate(
        self,
        x1: np.ndarray,
        x2: np.ndarray,
        quality: SignalQuality,
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        MUSIC pseudo-spectrum DOA estimate.

        Parameters
        ----------
        x1, x2  : IQ arrays (L samples each).
        quality  : pre-computed metrics (SNR used for confidence weighting).

        Returns
        -------
        angle_deg  : DOA estimate (degrees) — global peak of MUSIC spectrum.
        confidence : spectrum_confidence(PSLR, quality).
        spectrum   : MUSIC pseudo-spectrum (normalised) over scan_angles.
        """
        n_elements = self.config.array.num_elements

        # ── Step 1: Covariance matrix ─────────────────────────────────────
        x = np.vstack([x1, x2])
        r = estimate_covariance(x, self.config.diagonal_loading)

        # ── Step 2: Eigendecomposition (ascending order from eigh) ────────
        # eigh is numerically stable for Hermitian matrices and guarantees
        # real eigenvalues.
        eigenvalues, eigenvectors = np.linalg.eigh(r)
        # eigenvalues[0] ≤ eigenvalues[1]  (ascending)
        # eigenvectors[:, k] is the eigenvector for eigenvalues[k]

        # ── Step 3: Noise subspace ─────────────────────────────────────────
        # Signal subspace:  eigenvectors for the (num_sources) LARGEST eigenvalues
        # Noise subspace :  eigenvectors for the (N − num_sources) SMALLEST eigenvalues
        #
        # For N=2, num_sources=1:  noise subspace = first eigenvector (index 0)
        n_noise = n_elements - self._num_sources
        # E_N shape: (N, n_noise)
        E_N = eigenvectors[:, :n_noise]

        # ── Step 4: MUSIC pseudo-spectrum ─────────────────────────────────
        # P_MUSIC(θ_m) = 1 / |E_N^H · a(θ_m)|²
        #              = 1 / || E_N^H · A ||² (per column)
        #
        # Projection matrix onto noise subspace:  Π_N = E_N · E_N^H
        # Then:  P = 1 / real( a^H · Π_N · a ) = 1 / || E_N^H · a ||²_F
        #
        # Vectorised:  E_N^H · A  shape (n_noise, M)
        En_A = E_N.conj().T @ self._A                        # (n_noise, M)
        # Sum of squared magnitudes over noise eigenvectors (per angle)
        denom = np.real(np.einsum('km,km->m', En_A.conj(), En_A))
        denom = np.clip(denom, 1e-30, None)
        spectrum = 1.0 / denom

        # ── Normalise spectrum to [0, 1] ──────────────────────────────────
        s_max = float(np.max(spectrum))
        if s_max > 0:
            spectrum = spectrum / s_max

        # ── Step 5: Peak detection ────────────────────────────────────────
        peak_idx = int(np.argmax(spectrum))
        angle_deg = float(self._scan[peak_idx])

        # ── Step 6: Confidence ────────────────────────────────────────────
        # Scale confidence by the SNR relative to the MUSIC threshold:
        # at or above threshold we fully trust the algorithm.
        confidence = spectrum_confidence(spectrum, self._scan, quality)

        # Additional penalty if dominant eigenvalue barely exceeds the
        # noise floor (poor signal subspace separation)
        lambda_ratio = float(eigenvalues[-1] / (eigenvalues[0] + 1e-30))
        separation_score = float(np.clip((lambda_ratio - 1.0) / 20.0, 0.0, 1.0))
        confidence = float(np.clip(0.7 * confidence + 0.3 * separation_score, 0.0, 1.0))

        return angle_deg, confidence, spectrum
