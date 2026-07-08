"""
dataset_loader.py

Discovers CARDRF .mat recordings on disk and reads the raw RF waveform out
of each file.

CARDRF files are MATLAB v7.3 (i.e. HDF5) so they MUST be read with h5py,
NOT scipy.io.loadmat().

Expected on-disk layout (Stage 1, LOS only):

    CARDRF/LOS/Train/WIFI/<device>/*.mat
    CARDRF/LOS/Train/BLUETOOTH/<device>/*.mat
    CARDRF/LOS/Train/UAV/<device>/*.mat
    CARDRF/LOS/Train/UAV_Controller/<device>/*.mat
    CARDRF/LOS/Test/...                (same sub-structure)

Each .mat file contains:

    Channel_1/Data   -> shape (1, 5_000_000), dtype int16   (the waveform)
    Channel_1/NumPoints, XInc, XOrg, YInc, YOrg, ...        (metadata)
"""

import os
from dataclasses import dataclass
from typing import List

import h5py
import numpy as np
from tqdm import tqdm

from utils import CLASS_MAP, IGNORE_DIRS, IGNORE_FILES, TEST_DIR, TRAIN_DIR, get_logger

logger = get_logger(__name__)


@dataclass
class Recording:
    """A single dataset entry: path to a .mat file plus its label."""

    filepath: str
    label: str          # top-level class, e.g. "WiFi"
    device: str         # device sub-folder, e.g. "DJI_MAVICPRO" (Stage 2 use)


def _is_ignored(name: str) -> bool:
    return name in IGNORE_DIRS or name in IGNORE_FILES or name.startswith(".")


def discover_recordings(split_dir: str) -> List[Recording]:
    """
    Walk a Train/ or Test/ directory and build a list of Recording entries.

    split_dir layout: split_dir/<CLASS_FOLDER>/<DEVICE>/*.mat
    """
    recordings: List[Recording] = []

    if not os.path.isdir(split_dir):
        logger.warning("Directory does not exist: %s", split_dir)
        return recordings

    for class_folder in sorted(os.listdir(split_dir)):
        if _is_ignored(class_folder):
            continue
        class_path = os.path.join(split_dir, class_folder)
        if not os.path.isdir(class_path):
            continue

        label = CLASS_MAP.get(class_folder)
        if label is None:
            logger.warning("Unrecognized class folder '%s', skipping.", class_folder)
            continue

        for device_folder in sorted(os.listdir(class_path)):
            if _is_ignored(device_folder):
                continue
            device_path = os.path.join(class_path, device_folder)
            if not os.path.isdir(device_path):
                continue

            for fname in sorted(os.listdir(device_path)):
                if _is_ignored(fname) or not fname.lower().endswith(".mat"):
                    continue
                recordings.append(
                    Recording(
                        filepath=os.path.join(device_path, fname),
                        label=label,
                        device=device_folder,
                    )
                )

    logger.info("Discovered %d recordings in %s", len(recordings), split_dir)
    return recordings


def load_train_recordings() -> List[Recording]:
    return discover_recordings(TRAIN_DIR)


def load_test_recordings() -> List[Recording]:
    return discover_recordings(TEST_DIR)


def read_signal(filepath: str) -> np.ndarray:
    """
    Read the raw waveform from a CARDRF .mat (HDF5) file.

    Returns
    -------
    np.ndarray
        1D float64 array of length NumPoints (typically 5,000,000).
    """
    with h5py.File(filepath, "r") as f:
        data = f["Channel_1"]["Data"][()]
    # Stored as shape (1, N); flatten to 1D.
    signal = np.asarray(data).reshape(-1).astype(np.float64)
    return signal


def iter_signals(recordings: List[Recording], show_progress: bool = True):
    """
    Generator yielding (signal, label) pairs for a list of Recording entries.

    Skips files that fail to read (corrupt / unexpected structure) with a
    logged warning rather than crashing the whole pipeline.
    """
    iterator = tqdm(recordings, desc="Reading recordings") if show_progress else recordings
    for rec in iterator:
        try:
            signal = read_signal(rec.filepath)
        except Exception as exc:  # noqa: BLE001 - log and continue on any read failure
            logger.warning("Failed to read %s: %s", rec.filepath, exc)
            continue
        yield signal, rec.label


if __name__ == "__main__":
    # Quick manual sanity check: python dataset_loader.py
    train_recs = load_train_recordings()
    test_recs = load_test_recordings()
    print(f"Train recordings: {len(train_recs)}")
    print(f"Test recordings:  {len(test_recs)}")
    if train_recs:
        sig, label = next(iter_signals(train_recs[:1], show_progress=False))
        print(f"Example signal shape: {sig.shape}, label: {label}")
