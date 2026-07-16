"""
doa/utils.py
============
Shared output dataclasses for the DOA engine.

NOTE: This is NOT the same as RF_Classifier/utils.py.  The classifier
helper lives in the project root; this module is DOA-engine-internal.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


# ── Signal quality metrics ─────────────────────────────────────────────────────
@dataclass
class SignalQuality:
    """
    Per-processing-cycle signal quality metrics.

    All values are computed before the algorithm runs so the adaptive
    selector can choose the best method for current conditions.
    """
    rssi_left: float = -150.0         # dBFS, left channel (RX1)
    rssi_right: float = -150.0        # dBFS, right channel (RX2)
    signal_power: float = 0.0         # linear (dominant eigenvalue − noise)
    noise_floor: float = 1e-10        # linear (average of minor eigenvalues)
    snr_db: float = -30.0             # 10·log10(signal/noise)
    phase_difference: float = 0.0     # circular mean of Δφ (radians)
    phase_variance: float = 1.0       # circular variance: 0=coherent, 1=random
    correlation: float = 0.0          # |E[x1·x2*]| / sqrt(P1·P2), range 0–1
    channel_coherence: float = 0.0    # alias for correlation (kept separate for
                                      # future multi-tap coherence estimates)
    signal_entropy: float = 8.0       # Shannon entropy of amplitude hist. (bits)
    quality_score: float = 0.0        # composite 0–1 quality index


# ── Per-cycle DOA result ───────────────────────────────────────────────────────
@dataclass
class DOAResult:
    """
    Complete output from one DOA processing cycle.

    Covers every field in the required output JSON so the caller only
    needs to call result.to_dict() to get a serialisable record.
    """
    timestamp: float = field(default_factory=time.time)
    algorithm_used: str = "none"
    raw_angle: float = 0.0             # degrees, before Kalman smoothing
    filtered_angle: float = 0.0        # degrees, after Kalman smoothing
    confidence: float = 0.0            # algorithm confidence 0–1
    quality: SignalQuality = field(default_factory=SignalQuality)

    # Spectral results from beamforming/MVDR/MUSIC (None if not computed)
    beam_power: float = 0.0            # peak power from beamformer
    beam_spectrum: Optional[Any] = None    # DAS spectrum array
    music_spectrum: Optional[Any] = None   # MUSIC pseudo-spectrum array
    mvdr_spectrum: Optional[Any] = None    # MVDR pseudo-spectrum array

    calibration_status: str = "uncalibrated"
    target_detected: bool = False
    classifier: str = "unknown"
    classifier_confidence: float = 0.0
    ambiguous: bool = False             # phase-ambiguity flag (|argument| > 1)

    # ── Property aliases for the requested JSON key names ─────────────────
    @property
    def phase_difference(self) -> float:
        return self.quality.phase_difference

    @property
    def phase_variance(self) -> float:
        return self.quality.phase_variance

    @property
    def correlation(self) -> float:
        return self.quality.correlation

    @property
    def RSSI_left(self) -> float:
        return self.quality.rssi_left

    @property
    def RSSI_right(self) -> float:
        return self.quality.rssi_right

    @property
    def SNR(self) -> float:
        return self.quality.snr_db

    @property
    def noise_floor(self) -> float:
        return self.quality.noise_floor

    @property
    def signal_power(self) -> float:
        return self.quality.signal_power

    @property
    def quality_score(self) -> float:
        return self.quality.quality_score

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to the required output JSON schema."""
        return {
            "timestamp": self.timestamp,
            "algorithm_used": self.algorithm_used,
            "raw_angle": round(self.raw_angle, 3),
            "filtered_angle": round(self.filtered_angle, 3),
            "confidence": round(self.confidence, 4),
            "phase_difference": round(self.phase_difference, 6),
            "phase_variance": round(self.phase_variance, 6),
            "correlation": round(self.correlation, 4),
            "RSSI_left": round(self.RSSI_left, 2),
            "RSSI_right": round(self.RSSI_right, 2),
            "SNR": round(self.SNR, 2),
            "beam_power": round(self.beam_power, 6),
            "signal_power": round(self.signal_power, 6),
            "noise_floor": round(self.noise_floor, 6),
            "calibration_status": self.calibration_status,
            "target_detected": self.target_detected,
            "classifier": self.classifier,
            "quality_score": round(self.quality_score, 4),
        }
