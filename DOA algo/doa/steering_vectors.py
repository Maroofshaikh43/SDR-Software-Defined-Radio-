"""
doa/steering_vectors.py
=======================
Steering vector computation for a linear two-element array.

Theory
------
For a far-field plane wave arriving at angle θ (measured from broadside),
the phase delay at element n (position p_n along the array axis) relative
to the phase reference at the origin is:

    ψ_n(θ) = 2π · p_n · sin(θ) / λ

The steering vector is the column vector of complex exponentials:

    a(θ) = [exp(j·ψ_0), exp(j·ψ_1), …, exp(j·ψ_{N-1})]^T

For our two-element array with positions [0, d]:

    a(θ) = [1,  exp(j · 2π · d · sin(θ) / λ)]^T

The full steering matrix A collects one vector per scan angle:

    A = [a(θ_1) | a(θ_2) | … | a(θ_M)]    shape: (N, M)

This is the manifold of the array and is the foundation of all
spectral DOA algorithms (DAS, MVDR, MUSIC).
"""
from __future__ import annotations

import numpy as np

from .config import ArrayConfig


def steering_vector(theta_deg: float, cfg: ArrayConfig) -> np.ndarray:
    """
    Compute the steering vector for a single angle.

    Parameters
    ----------
    theta_deg : float
        Angle of arrival in degrees (−90° … +90° from broadside).
    cfg : ArrayConfig
        Array geometry (spacing, wavelength derived from frequency).

    Returns
    -------
    a : np.ndarray, shape (N,), dtype complex128
        Unit-magnitude steering vector, one entry per element.
    """
    sin_theta = np.sin(np.radians(theta_deg))
    # Phase shift for each element:  2π · p_n · sin(θ) / λ
    phase = (2.0 * np.pi / cfg.wavelength) * cfg.positions * sin_theta
    return np.exp(1j * phase)


def steering_matrix(angles_deg: np.ndarray, cfg: ArrayConfig) -> np.ndarray:
    """
    Compute the steering matrix for an array of scan angles.

    Vectorised over all angles simultaneously to avoid a Python loop.

    Parameters
    ----------
    angles_deg : np.ndarray, shape (M,)
        Scan angles in degrees.
    cfg : ArrayConfig
        Array geometry.

    Returns
    -------
    A : np.ndarray, shape (N, M), dtype complex128
        Column k is the steering vector a(angles_deg[k]).
    """
    sin_theta = np.sin(np.radians(angles_deg))           # (M,)
    # Outer product:  positions (N,) × sin_theta (M,)  →  (N, M)
    phase_matrix = (2.0 * np.pi / cfg.wavelength) * np.outer(cfg.positions, sin_theta)
    return np.exp(1j * phase_matrix)
