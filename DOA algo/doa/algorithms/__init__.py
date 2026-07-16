"""
doa/algorithms/__init__.py
==========================
Abstract base class shared by all DOA algorithm implementations.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np

from ..config import DOAEngineConfig
from ..utils import SignalQuality


class DOAAlgorithm(ABC):
    """
    Abstract base for all DOA algorithm implementations.

    Every algorithm accepts the same two-channel IQ data and pre-computed
    quality metrics, and returns a (angle, confidence, spectrum) triple so
    the engine can handle all algorithms uniformly.
    """

    #: Human-readable name used in DOAResult.algorithm_used
    name: str = "base"

    def __init__(self, config: DOAEngineConfig) -> None:
        self.config = config

    @abstractmethod
    def estimate(
        self,
        x1: np.ndarray,
        x2: np.ndarray,
        quality: SignalQuality,
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        Estimate DOA from two-channel IQ data.

        Parameters
        ----------
        x1 : np.ndarray, shape (L,), complex
            IQ samples from the Left antenna (RX1).
        x2 : np.ndarray, shape (L,), complex
            IQ samples from the Right antenna (RX2), after calibration correction.
        quality : SignalQuality
            Pre-computed quality metrics (SNR, phase variance, correlation …).

        Returns
        -------
        angle_deg : float
            DOA estimate in degrees (−90° … +90°).
        confidence : float
            Algorithm-specific confidence value in [0, 1].
        spectrum : np.ndarray or None
            Pseudo-spectrum over config.scan_angles, or None if the
            algorithm does not produce one.
        """
