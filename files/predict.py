"""
predict.py

Load the trained model bundle (model.pkl) and classify one or more CARDRF
.mat recordings, or (in the future) a live windowed signal captured from a
USRP B210.

Usage:
    python predict.py path/to/recording.mat
    python predict.py path/to/recording1.mat path/to/recording2.mat
"""

import argparse
import sys

import numpy as np

import utils
from dataset_loader import read_signal
from feature_extractor import extract_features

logger = utils.get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify RF recordings.")
    parser.add_argument(
        "mat_files",
        nargs="+",
        help="One or more CARDRF .mat files to classify.",
    )
    parser.add_argument(
        "--model-path",
        default=utils.MODEL_PATH,
        help="Path to the saved model bundle (default: models/model.pkl).",
    )
    return parser.parse_args()


def predict_file(bundle, filepath: str):
    """Run the full read -> normalize -> feature-extract -> predict pipeline on one file."""
    signal = read_signal(filepath)
    features = extract_features(signal).reshape(1, -1)

    model = bundle["model"]
    label_encoder = bundle["label_encoder"]

    pred_idx = model.predict(features)[0]
    pred_label = label_encoder.inverse_transform([pred_idx])[0]

    probs = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        probs = dict(zip(label_encoder.classes_, proba))

    return pred_label, probs


def predict_signal(bundle, signal: np.ndarray):
    """
    Same as predict_file, but for an in-memory signal array — this is the
    entry point the future real-time USRP B210 pipeline will call once
    windowing/streaming is implemented.
    """
    features = extract_features(signal).reshape(1, -1)
    model = bundle["model"]
    label_encoder = bundle["label_encoder"]
    pred_idx = model.predict(features)[0]
    return label_encoder.inverse_transform([pred_idx])[0]


def main():
    args = parse_args()

    try:
        bundle = utils.load_model(args.model_path)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        sys.exit(1)

    for filepath in args.mat_files:
        try:
            label, probs = predict_file(bundle, filepath)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to classify %s: %s", filepath, exc)
            continue

        logger.info("%s -> %s", filepath, label)
        if probs:
            ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            probs_str = ", ".join(f"{name}={p:.2f}" for name, p in ranked)
            logger.info("   class probabilities: %s", probs_str)


if __name__ == "__main__":
    main()
