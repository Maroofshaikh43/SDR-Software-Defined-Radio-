"""
doa/calibration.py
==================
Calibration module for the two-channel B210 DOA system.

What is calibrated
------------------
1. Phase offset  (cable + connector + PCB trace length mismatch)
   Even though both RX channels share the same TCXO, the signal path
   from the SMA connector to the ADC is not identical on the two channels.
   Any systematic Δφ measured when the source is at broadside (θ=0°)
   is a hardware offset, not a true DOA.

2. RSSI bias  (gain mismatch between RX1 and RX2)
   Each channel has a separate LNA, mixer, and IF chain.  Their gains
   can differ by a few dB, which biases the RSSI-weighted centroid.

3. IQ phase imbalance  (optional, per channel)
   Quadrature mixer imperfections produce a slight rotation of the IQ
   constellation.  Corrected by multiplying x2 by exp(j·δ_phase).

Calibration procedure
---------------------
1. Place the signal source directly in front of the array (θ = 0°, broadside).
2. Capture several blocks of IQ data from both channels simultaneously.
3. The measured Δφ is entirely due to hardware offsets; record it.
4. The measured RSSI difference between channels is gain mismatch; record it.
5. Save to JSON — loaded automatically at startup.

Format of doa_calibration.json
-------------------------------
{
  "phase_offset_rad": 0.0,
  "rssi_offset_left_db": 0.0,
  "rssi_offset_right_db": 0.0,
  "iq_phase_imbalance_rad": 0.0,
  "calibration_timestamp": 1720000000.0,
  "num_blocks_used": 20,
  "status": "calibrated"
}
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from typing import List

import numpy as np

from .phase_processing import averaged_phase_difference

logger = logging.getLogger(__name__)


@dataclass
class CalibrationData:
    """Stored calibration coefficients."""
    phase_offset_rad: float = 0.0          # subtract from measured Δφ
    rssi_offset_left_db: float = 0.0       # add to left RSSI to equalise
    rssi_offset_right_db: float = 0.0      # add to right RSSI to equalise
    iq_phase_imbalance_rad: float = 0.0    # multiply x2 by exp(j·this)
    calibration_timestamp: float = 0.0
    num_blocks_used: int = 0
    status: str = "uncalibrated"           # "uncalibrated" | "calibrated" | "stale"

    def is_valid(self) -> bool:
        return self.status in ("calibrated", "stale")


class CalibrationManager:
    """
    Load, persist, and apply calibration corrections.

    Usage
    -----
    mgr = CalibrationManager("doa_calibration.json")
    # Correct right-channel IQ before further processing:
    x2_corrected = mgr.correct_x2(x2_raw)
    # Correct RSSI for gain mismatch:
    rssi_l, rssi_r = mgr.correct_rssi(rssi_raw_left, rssi_raw_right)
    # Phase offset to pass to phase_to_doa():
    offset = mgr.phase_offset
    """

    def __init__(self, path: str = "doa_calibration.json") -> None:
        self.path = path
        self.data = CalibrationData()
        self._load()

    # ── Persistence ───────────────────────────────────────────────────────
    def _load(self) -> None:
        if not os.path.isfile(self.path):
            logger.info("No calibration file found; running uncalibrated.")
            return
        try:
            with open(self.path) as fh:
                raw = json.load(fh)
            self.data = CalibrationData(**raw)
            age_h = (time.time() - self.data.calibration_timestamp) / 3600.0
            if age_h > 24.0:
                self.data.status = "stale"
                logger.warning(
                    "Calibration file is %.1f h old (>24 h). "
                    "Consider re-running --calibrate.", age_h
                )
            else:
                logger.info(
                    "Calibration loaded: phase_offset=%.4f rad, age=%.1f h",
                    self.data.phase_offset_rad, age_h,
                )
        except Exception as exc:
            logger.warning("Could not load calibration: %s", exc)

    def save(self) -> None:
        try:
            with open(self.path, "w") as fh:
                json.dump(asdict(self.data), fh, indent=2)
            logger.info("Calibration saved to %s", self.path)
        except Exception as exc:
            logger.error("Could not save calibration: %s", exc)

    # ── Broadside calibration routine ─────────────────────────────────────
    def run_broadside_calibration(
        self,
        x1_blocks: List[np.ndarray],
        x2_blocks: List[np.ndarray],
    ) -> CalibrationData:
        """
        Calibrate using IQ blocks captured with the source at θ = 0°.

        At broadside the true Δφ = 0, so any measured phase difference is
        a systematic hardware offset.  We average it over all blocks via
        circular mean (robust to the ±π boundary).

        Parameters
        ----------
        x1_blocks, x2_blocks : list of np.ndarray
            Paired IQ blocks from RX1 and RX2.  Should cover ≥ 10 blocks
            (≥ 2 s at typical update rates) for a stable estimate.
        """
        phase_phasors: List[complex] = []
        rssi_lefts: List[float] = []
        rssi_rights: List[float] = []

        for x1, x2 in zip(x1_blocks, x2_blocks):
            phi, _ = averaged_phase_difference(x1, x2)
            phase_phasors.append(complex(np.exp(1j * phi)))
            # RSSI in dBFS
            rssi_lefts.append(10.0 * np.log10(float(np.mean(np.abs(x1) ** 2)) + 1e-30))
            rssi_rights.append(10.0 * np.log10(float(np.mean(np.abs(x2) ** 2)) + 1e-30))

        # Circular mean of phase offsets
        mean_phase_offset = float(np.angle(np.mean(phase_phasors)))

        # Gain mismatch: offset each channel towards a common mean
        mean_l = float(np.mean(rssi_lefts))
        mean_r = float(np.mean(rssi_rights))
        common = (mean_l + mean_r) / 2.0
        rssi_off_l = common - mean_l
        rssi_off_r = common - mean_r

        self.data = CalibrationData(
            phase_offset_rad=mean_phase_offset,
            rssi_offset_left_db=rssi_off_l,
            rssi_offset_right_db=rssi_off_r,
            iq_phase_imbalance_rad=0.0,
            calibration_timestamp=time.time(),
            num_blocks_used=len(x1_blocks),
            status="calibrated",
        )
        self.save()
        logger.info(
            "Calibration complete: phase_offset=%.4f rad  "
            "rssi_off_L=%.2f dB  rssi_off_R=%.2f dB  (from %d blocks)",
            mean_phase_offset, rssi_off_l, rssi_off_r, len(x1_blocks),
        )
        return self.data

    # ── Correction helpers ────────────────────────────────────────────────
    def correct_x2(self, x2: np.ndarray) -> np.ndarray:
        """Apply IQ phase-imbalance correction to the right channel."""
        if abs(self.data.iq_phase_imbalance_rad) < 1e-9:
            return x2
        return x2 * np.exp(1j * self.data.iq_phase_imbalance_rad)

    def correct_rssi(
        self, rssi_left: float, rssi_right: float
    ) -> tuple[float, float]:
        """Apply gain-mismatch corrections to both RSSI readings."""
        return (
            rssi_left + self.data.rssi_offset_left_db,
            rssi_right + self.data.rssi_offset_right_db,
        )

    @property
    def phase_offset(self) -> float:
        """Phase calibration offset to be subtracted from raw Δφ."""
        return self.data.phase_offset_rad

    @property
    def status(self) -> str:
        return self.data.status
