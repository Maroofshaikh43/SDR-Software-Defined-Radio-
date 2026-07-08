"""
utils.py

Shared configuration and helper utilities for the RF Signal Classifier project.

Contains:
    - Project-wide constants (paths, class names, dataset layout)
    - Signal preprocessing helpers (DC removal, normalization)
    - Model persistence helpers (save / load with joblib)
    - Simple logging setup

NOTE: This is a skeleton. TODO markers indicate places you will likely want
to adjust for your own machine / dataset location.
"""

import logging
import os

import joblib
import numpy as np

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

# TODO: update to match your local CARDRF location if different.
DATASET_ROOT = os.path.expanduser("~/Downloads/CARDRF/CARDRF")

LOS_DIR = os.path.join(DATASET_ROOT, "LOS")
NLOS_DIR = os.path.join(DATASET_ROOT, "NLOS")

TRAIN_DIR = os.path.join(LOS_DIR, "Train")
TEST_DIR = os.path.join(LOS_DIR, "Test")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")

# Paths / files to ignore when walking the dataset.
IGNORE_DIRS = {"__MACOSX"}
IGNORE_FILES = {".DS_Store"}

# --------------------------------------------------------------------------
# Class definitions (Stage 1: top-level classes only)
# --------------------------------------------------------------------------

# Directory name -> class label. Matches the CARDRF folder layout described
# in the project summary (WIFI, BLUETOOTH, UAV, UAV_Controller).
CLASS_MAP = {
    "WIFI": "WiFi",
    "BLUETOOTH": "Bluetooth",
    "UAV": "UAV",
    "UAV_Controller": "UAV_Controller",
}

CLASSES = list(CLASS_MAP.values())

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger that prints to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# --------------------------------------------------------------------------
# Signal preprocessing
# --------------------------------------------------------------------------


def remove_dc(signal: np.ndarray) -> np.ndarray:
    """Remove the DC offset (mean) from a 1D signal."""
    return signal - np.mean(signal)


def normalize(signal: np.ndarray) -> np.ndarray:
    """
    Remove DC offset and scale amplitude to unit peak (max abs value = 1).

    A tiny epsilon avoids division-by-zero on an all-zero signal.
    """
    signal = remove_dc(signal.astype(np.float64))
    peak = np.max(np.abs(signal))
    if peak < 1e-12:
        return signal
    return signal / peak


# --------------------------------------------------------------------------
# Model persistence
# --------------------------------------------------------------------------


def save_model(model, path: str = MODEL_PATH) -> None:
    """Save a trained model (and any bundled metadata) to disk with joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str = MODEL_PATH):
    """Load a previously saved model from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No model found at {path}. Run train.py first.")
    return joblib.load(path)


def ensure_dirs() -> None:
    """Create model/report output directories if they don't already exist."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
