"""
feature_extractor.py

Turns a raw RF waveform (5,000,000 int16 samples) into a compact feature
vector (~20-30 features) suitable for classical ML models (Random Forest,
XGBoost, SVM, etc.).

Feature groups implemented:
    Time domain:
        mean, median, variance, std, rms, peak, peak-to-peak, energy,
        zero-crossing rate, skewness, kurtosis
    Frequency domain (via FFT / PSD):
        fft peak magnitude, fft mean magnitude, fft energy,
        spectral centroid, spectral bandwidth, dominant frequency,
        spectral entropy, PSD mean / max

Call extract_features(signal) to get a fixed-order feature vector, and
FEATURE_NAMES for the corresponding column names (handy for turning a
feature matrix into a labeled DataFrame).
"""

from typing import List

import numpy as np
from scipy import stats
from scipy.fft import rfft, rfftfreq
from scipy.signal import welch

from utils import normalize

# --------------------------------------------------------------------------
# Feature name ordering — extract_features() must return values in this
# exact order.
# --------------------------------------------------------------------------

FEATURE_NAMES: List[str] = [
    # Time domain
    "mean",
    "median",
    "variance",
    "std",
    "rms",
    "peak",
    "peak_to_peak",
    "energy",
    "zero_crossing_rate",
    "skewness",
    "kurtosis",
    # Frequency domain
    "fft_peak",
    "fft_mean",
    "fft_energy",
    "spectral_centroid",
    "spectral_bandwidth",
    "dominant_frequency",
    "spectral_entropy",
    "psd_mean",
    "psd_max",
]


def _time_domain_features(signal: np.ndarray) -> List[float]:
    mean = float(np.mean(signal))
    median = float(np.median(signal))
    variance = float(np.var(signal))
    std = float(np.std(signal))
    rms = float(np.sqrt(np.mean(signal ** 2)))
    peak = float(np.max(np.abs(signal)))
    peak_to_peak = float(np.max(signal) - np.min(signal))
    energy = float(np.sum(signal ** 2))
    zero_crossings = np.sum(np.diff(np.sign(signal)) != 0)
    zero_crossing_rate = float(zero_crossings / len(signal))
    skewness = float(stats.skew(signal))
    kurtosis = float(stats.kurtosis(signal))

    return [
        mean,
        median,
        variance,
        std,
        rms,
        peak,
        peak_to_peak,
        energy,
        zero_crossing_rate,
        skewness,
        kurtosis,
    ]


def _frequency_domain_features(signal: np.ndarray, sample_rate: float) -> List[float]:
    n = len(signal)

    # FFT magnitude spectrum (single-sided).
    spectrum = np.abs(rfft(signal))
    freqs = rfftfreq(n, d=1.0 / sample_rate)

    fft_peak = float(np.max(spectrum))
    fft_mean = float(np.mean(spectrum))
    fft_energy = float(np.sum(spectrum ** 2))

    # Spectral centroid / bandwidth (magnitude-weighted frequency stats).
    spectrum_sum = np.sum(spectrum) + 1e-12
    spectral_centroid = float(np.sum(freqs * spectrum) / spectrum_sum)
    spectral_bandwidth = float(
        np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * spectrum) / spectrum_sum)
    )

    dominant_frequency = float(freqs[np.argmax(spectrum)])

    # Spectral entropy: normalize magnitude spectrum into a probability
    # distribution, then compute Shannon entropy.
    psd_prob = spectrum / spectrum_sum
    spectral_entropy = float(stats.entropy(psd_prob + 1e-12))

    # Welch's method PSD estimate (smoother than raw FFT bins).
    _, psd = welch(signal, fs=sample_rate, nperseg=min(4096, n))
    psd_mean = float(np.mean(psd))
    psd_max = float(np.max(psd))

    return [
        fft_peak,
        fft_mean,
        fft_energy,
        spectral_centroid,
        spectral_bandwidth,
        dominant_frequency,
        spectral_entropy,
        psd_mean,
        psd_max,
    ]


def extract_features(
    signal: np.ndarray,
    sample_rate: float = 1.0,
    apply_normalization: bool = True,
) -> np.ndarray:
    """
    Compute the full feature vector for one raw waveform.

    Parameters
    ----------
    signal : np.ndarray
        1D raw waveform samples (e.g. Channel_1/Data from a CARDRF file).
    sample_rate : float
        Sampling rate in Hz. TODO: set this from the recording's XInc
        metadata (sample_rate = 1 / XInc) once you wire that through from
        dataset_loader.py for accurate frequency-domain features.
    apply_normalization : bool
        If True, remove DC offset and scale to unit peak before computing
        features (recommended so devices/recordings with different gain
        settings are comparable).

    Returns
    -------
    np.ndarray
        1D feature vector, length == len(FEATURE_NAMES).
    """
    if apply_normalization:
        signal = normalize(signal)

    time_feats = _time_domain_features(signal)
    freq_feats = _frequency_domain_features(signal, sample_rate)

    return np.array(time_feats + freq_feats, dtype=np.float64)


if __name__ == "__main__":
    # Quick manual sanity check with synthetic data.
    rng = np.random.default_rng(0)
    fake_signal = rng.normal(size=100_000).astype(np.float64)
    feats = extract_features(fake_signal)
    for name, val in zip(FEATURE_NAMES, feats):
        print(f"{name:22s} {val:.4f}")
