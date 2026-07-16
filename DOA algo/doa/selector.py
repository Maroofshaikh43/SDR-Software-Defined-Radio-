"""
doa/selector.py
================
Adaptive algorithm selector.

Selection logic
---------------
The selector ranks the available algorithms from most to least accurate and
picks the highest-ranked one whose conditions are met:

    SNR ≥ 15 dB  AND coherence ≥ 0.55  →  MUSIC
    SNR ≥  8 dB  AND coherence ≥ 0.55  →  MVDR
    SNR ≥  3 dB                         →  Delay-and-Sum Beamforming
    SNR ≥  0 dB  AND coherence ≥ 0.55  →  Phase Interferometry
    SNR ≥ −5 dB                         →  Gaussian Fit (on DAS spectrum)
    otherwise                            →  RSSI Weighted Centroid
    last resort                          →  RSSI Maximum

Rationale
---------
MUSIC    : requires a well-defined noise subspace; needs high SNR and
           coherent channels to avoid signal-subspace contamination.
MVDR     : more robust than MUSIC at medium SNR; still needs matrix
           inversion, so coherence matters.
DAS      : no matrix inversion; works down to low SNR but coarse resolution.
Phase    : single-measurement estimator; needs coherent signal (correct Δφ),
           independent of absolute SNR level once coherence is established.
Gaussian : fits a Gaussian to the DAS spectrum; slightly more accurate than
           raw DAS peak for moderate SNR.
Centroid : pure RSSI; no phase information; reliable at any SNR but coarse.
Max      : binary left/right; ultimate fallback.
"""
from __future__ import annotations

import logging

from .config import DOAEngineConfig
from .utils import SignalQuality

logger = logging.getLogger(__name__)

# Algorithm names in preference order (most → least accurate)
ALGORITHM_PRIORITY = [
    "music",
    "mvdr",
    "beamforming",
    "phase_interferometry",
    "gaussian_fit",
    "weighted_centroid",
    "rssi_max",
]


def select_algorithm(quality: SignalQuality, config: DOAEngineConfig) -> str:
    """
    Choose the most accurate DOA algorithm suitable for current conditions.

    Parameters
    ----------
    quality : SignalQuality
        Current signal quality metrics (SNR, coherence/correlation, etc.).
    config  : DOAEngineConfig
        Thresholds and configuration.

    Returns
    -------
    algorithm_name : str
        One of the algorithm name strings from ALGORITHM_PRIORITY.
    """
    snr = quality.snr_db
    coh = quality.correlation         # cross-channel coherence [0, 1]
    min_coh = config.min_coherence_for_phase

    # MUSIC: highest SNR + coherent channels
    if snr >= config.snr_music_threshold and coh >= min_coh:
        logger.debug("Selector → MUSIC  (SNR=%.1f dB, coherence=%.2f)", snr, coh)
        return "music"

    # MVDR: medium-high SNR + coherent channels
    if snr >= config.snr_mvdr_threshold and coh >= min_coh:
        logger.debug("Selector → MVDR  (SNR=%.1f dB, coherence=%.2f)", snr, coh)
        return "mvdr"

    # DAS beamforming: medium SNR, no coherence requirement
    if snr >= config.snr_beamform_threshold:
        logger.debug("Selector → Beamforming  (SNR=%.1f dB)", snr)
        return "beamforming"

    # Phase interferometry: low SNR but coherent signal
    if snr >= config.snr_phase_threshold and coh >= min_coh:
        logger.debug("Selector → Phase  (SNR=%.1f dB, coherence=%.2f)", snr, coh)
        return "phase_interferometry"

    # Gaussian fit: very weak signal, no coherence requirement
    if snr >= config.snr_gaussian_threshold:
        logger.debug("Selector → Gaussian  (SNR=%.1f dB)", snr)
        return "gaussian_fit"

    # RSSI weighted centroid: no SNR or coherence floor
    if quality.quality_score > 0.0:
        logger.debug("Selector → WeightedCentroid  (quality=%.2f)", quality.quality_score)
        return "weighted_centroid"

    # Last resort
    logger.debug("Selector → RSSI Max  (all thresholds failed)")
    return "rssi_max"
