"""
doa/confidence.py
=================
Signal quality assessment and algorithm confidence scoring.

Quality score
-------------
A composite [0, 1] quality index from four sub-scores:

    Q = 0.35·Q_snr + 0.30·Q_phase + 0.20·Q_corr + 0.15·Q_spread

Where:
    Q_snr   = clip(SNR_dB / 30, 0, 1)             — scales 0→0 dB to 1→30 dB
    Q_phase = 1 − phase_variance                   — 1=coherent, 0=random
    Q_corr  = cross_correlation_magnitude           — 1=coherent channels
    Q_spread= clip(|RSSI_L − RSSI_R| / 20, 0, 1)  — higher = more directional

Algorithm confidence
--------------------
Combines the composite quality score with a spectrum-derived
peak-to-sidelobe ratio (PSLR):

    PSLR_dB = 10·log10( P_peak / P_sidelobe )
    PSLR_score = clip(PSLR_dB / 20, 0, 1)

    confidence = 0.5·PSLR_score + 0.5·Q

A narrow isolated spectrum peak (high PSLR) at high SNR (high Q)
gives confidence ≈ 1.  A flat or multi-peaked spectrum at low SNR gives
confidence ≈ 0.

Signal entropy
--------------
Shannon entropy of the amplitude histogram (bits).  A deterministic
modulated signal has a structured amplitude PDF (low entropy), while
Gaussian noise fills the histogram uniformly (maximum entropy ≈ log2(N_bins)).
Used only as a diagnostic metric; not in the quality score directly.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .utils import SignalQuality


def compute_snr_db(signal_power: float, noise_power: float) -> float:
    """
    SNR in dB.

        SNR = 10 · log10( P_signal / P_noise )

    Returns −30 dB when signal_power ≤ 0 or noise_power ≈ 0.
    """
    if noise_power < 1e-30 or signal_power <= 0.0:
        return -30.0
    return float(10.0 * np.log10(signal_power / noise_power))


def signal_entropy(iq: np.ndarray, num_bins: int = 64) -> float:
    """
    Shannon entropy of the amplitude histogram (bits).

    H = − Σ_i  p_i · log2(p_i)

    Parameters
    ----------
    iq : np.ndarray, complex
        IQ samples (amplitude = |iq|).
    num_bins : int
        Number of histogram bins.

    Returns
    -------
    H : float
        Entropy in bits.  Range [0, log2(num_bins)].
    """
    amplitudes = np.abs(iq)
    counts, _ = np.histogram(amplitudes, bins=num_bins)
    counts = counts[counts > 0].astype(float)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def compute_quality_metrics(
    x1: np.ndarray,
    x2: np.ndarray,
    signal_power: float,
    noise_power: float,
    phase_difference: float,
    phase_variance: float,
    correlation: float,
) -> SignalQuality:
    """
    Build a SignalQuality struct from raw measurements.

    Parameters
    ----------
    x1, x2 : np.ndarray, complex
        IQ data from left and right channels.
    signal_power : float
        Estimated signal power (dominant eigenvalue − noise, linear).
    noise_power : float
        Estimated noise floor (average minor eigenvalue, linear).
    phase_difference : float
        Circular-mean phase difference Δφ in radians.
    phase_variance : float
        Circular variance of Δφ (0=coherent, 1=random).
    correlation : float
        Normalised cross-correlation magnitude (0–1).

    Returns
    -------
    quality : SignalQuality
    """
    # Per-channel RSSI in dBFS
    rssi_left = float(10.0 * np.log10(np.mean(np.abs(x1) ** 2) + 1e-30))
    rssi_right = float(10.0 * np.log10(np.mean(np.abs(x2) ** 2) + 1e-30))
    snr_db = compute_snr_db(signal_power, noise_power)
    entropy = signal_entropy(x1)

    # Sub-scores (all normalised to [0, 1])
    # SNR: 0 dB→0, 30 dB→1
    snr_score = float(np.clip(snr_db / 30.0, 0.0, 1.0))
    # Phase stability: lower variance = higher score
    phase_score = float(np.clip(1.0 - phase_variance, 0.0, 1.0))
    # Cross-channel coherence
    corr_score = float(np.clip(correlation, 0.0, 1.0))
    # RSSI spread: larger spread = more directional = more reliable RSSI estimate
    rssi_spread_db = abs(rssi_right - rssi_left)
    spread_score = float(np.clip(rssi_spread_db / 20.0, 0.0, 1.0))

    quality_score = float(
        0.35 * snr_score
        + 0.30 * phase_score
        + 0.20 * corr_score
        + 0.15 * spread_score
    )

    return SignalQuality(
        rssi_left=rssi_left,
        rssi_right=rssi_right,
        signal_power=signal_power,
        noise_floor=noise_power,
        snr_db=snr_db,
        phase_difference=phase_difference,
        phase_variance=phase_variance,
        correlation=correlation,
        channel_coherence=correlation,
        signal_entropy=entropy,
        quality_score=float(np.clip(quality_score, 0.0, 1.0)),
    )


def spectrum_confidence(
    spectrum: Optional[np.ndarray],
    scan_angles: np.ndarray,
    quality: SignalQuality,
    sidelobe_exclusion_deg: float = 10.0,
) -> float:
    """
    Estimate algorithm confidence from spectrum sharpness and signal quality.

    Peak-to-sidelobe ratio (PSLR)
    ------------------------------
    The sidelobe level is the maximum of the spectrum *outside* a
    ±sidelobe_exclusion_deg window around the detected peak.

    PSLR_dB = 10·log10( P_peak / P_max_sidelobe )

    A sharp, isolated peak (PSLR ≈ 20+ dB) gives PSLR_score ≈ 1.
    A flat or multi-peaked spectrum (PSLR ≈ 0 dB) gives PSLR_score ≈ 0.

    Parameters
    ----------
    spectrum : np.ndarray or None
        Pseudo-spectrum values (DAS/MVDR/MUSIC).  If None, falls back to
        quality.quality_score only.
    scan_angles : np.ndarray
        Scan angles corresponding to spectrum (degrees).
    quality : SignalQuality
        Pre-computed quality metrics.
    sidelobe_exclusion_deg : float
        Half-width of the main-lobe exclusion zone for sidelobe measurement.

    Returns
    -------
    confidence : float in [0, 1]
    """
    if spectrum is None or len(spectrum) == 0:
        return float(quality.quality_score)

    spectrum = np.asarray(spectrum, dtype=float)
    peak_idx = int(np.argmax(spectrum))
    peak_val = float(spectrum[peak_idx])

    # Build sidelobe mask: exclude ±sidelobe_exclusion_deg around peak
    angle_res = (scan_angles[-1] - scan_angles[0]) / max(len(scan_angles) - 1, 1)
    half_width_idx = max(1, int(sidelobe_exclusion_deg / angle_res))
    mask = np.ones(len(spectrum), dtype=bool)
    lo = max(0, peak_idx - half_width_idx)
    hi = min(len(spectrum), peak_idx + half_width_idx + 1)
    mask[lo:hi] = False

    if mask.any():
        sidelobe_val = float(np.max(spectrum[mask]))
    else:
        sidelobe_val = float(np.min(spectrum)) + 1e-30

    if sidelobe_val < 1e-30:
        pslr_score = 1.0
    else:
        pslr_db = 10.0 * np.log10(max(peak_val, 1e-30) / sidelobe_val)
        pslr_score = float(np.clip(pslr_db / 20.0, 0.0, 1.0))

    confidence = 0.5 * pslr_score + 0.5 * quality.quality_score
    return float(np.clip(confidence, 0.0, 1.0))
