"""
doa/covariance.py
=================
Sample covariance matrix estimation and eigenvalue-based power splitting.

Sample Covariance Matrix
------------------------
Given a data matrix  X  of shape (N, L)  (N elements, L snapshots):

    R̂ = (1/L) · X · X^H        [N × N, Hermitian]

This is the maximum-likelihood estimate of the true spatial covariance
matrix under a Gaussian signal model.

Diagonal Loading
----------------
In practice, finite snapshots and quantisation noise make R̂ ill-conditioned.
We add a scaled identity to stabilise the matrix before inversion (used by
MVDR and MUSIC):

    R_reg = R̂ + δ · I

where  δ = loading_fraction · trace(R̂) / N  (scales with total power).

Signal / Noise Power Splitting
------------------------------
Under the signal + noise model  R = σ_s² · a·a^H + σ_n² · I  (1 source):

    eigenvalues:  λ_0 ≥ λ_1   (sorted descending)

    • Largest eigenvalue λ_0 = σ_n² + σ_s²·‖a‖²
    • Remaining eigenvalues = σ_n²  (noise floor)

So:
    noise_power = mean(λ_1, …, λ_{N-1})
    signal_power = λ_0 − noise_power
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def estimate_covariance(
    x: np.ndarray,
    diagonal_loading: float = 1e-4,
) -> np.ndarray:
    """
    Compute the sample covariance matrix with diagonal loading.

    Parameters
    ----------
    x : np.ndarray, shape (N, L), dtype complex
        Data matrix — N antenna channels, L time samples.
    diagonal_loading : float
        Fraction of average diagonal power added to each diagonal element
        for numerical conditioning.  Typical range: 1e-5 … 1e-3.

    Returns
    -------
    R : np.ndarray, shape (N, N), dtype complex128
        Regularised Hermitian covariance matrix.
    """
    n, l = x.shape
    # Sample covariance:  R = X · X^H / L
    r: np.ndarray = (x @ x.conj().T) / l
    # Diagonal loading:  δ = loading · trace(R) / N
    delta = diagonal_loading * np.real(np.trace(r)) / n
    r = r + delta * np.eye(n, dtype=complex)
    return r


def signal_noise_power(r: np.ndarray) -> Tuple[float, float]:
    """
    Decompose the covariance matrix into signal and noise power.

    Uses eigenvalue decomposition of the Hermitian matrix (eigh guarantees
    real eigenvalues and numerical stability).

    Parameters
    ----------
    r : np.ndarray, shape (N, N)
        Covariance matrix (Hermitian).

    Returns
    -------
    (signal_power, noise_power) : Tuple[float, float]
        Both in linear (not dB) scale.  signal_power ≥ 0.
    """
    # eigh returns eigenvalues in ascending order
    eigenvalues = np.linalg.eigvalsh(r).real
    eigenvalues = np.sort(eigenvalues)[::-1]  # descending

    # Noise floor: average of the N−1 smallest eigenvalues
    noise_power = float(np.mean(eigenvalues[1:])) if len(eigenvalues) > 1 else float(eigenvalues[0])
    # Signal power: excess of the dominant eigenvalue above the noise floor
    signal_power = max(float(eigenvalues[0]) - noise_power, 0.0)
    noise_power = max(noise_power, 1e-30)

    return signal_power, noise_power
