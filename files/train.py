"""
train.py
 
End-to-end training pipeline for the Stage 1 RF signal classifier
(WiFi / Bluetooth / UAV / UAV_Controller).
 
Pipeline:
    Read Dataset -> Read .mat -> Read Channel_1/Data -> Normalize
    -> Extract Features -> Build Feature Matrix -> Random Forest
    -> Accuracy / Precision / Recall / F1 / Confusion Matrix -> Save Model
 
Usage:
    python train.py
    python train.py --dataset-root /path/to/CARDRF/CARDRF --n-estimators 300
"""
 
import argparse
import os
 
import joblib
import matplotlib
 
matplotlib.use("Agg")  # headless-safe backend for saving figures to disk
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
 
import utils
from dataset_loader import iter_signals, load_test_recordings, load_train_recordings
from feature_extractor import FEATURE_NAMES, extract_features
 
logger = utils.get_logger(__name__)
 
 
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the RF signal classifier.")
    parser.add_argument(
        "--dataset-root",
        default=utils.DATASET_ROOT,
        help="Path to CARDRF/CARDRF root directory.",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=200,
        help="Number of trees for the Random Forest.",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of the (LOS/Train) data held out for validation. "
        "The CARDRF Test/ split is also evaluated separately if present.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional cap on number of files processed per split, for quick smoke tests.",
    )
    return parser.parse_args()
 
 
def build_feature_matrix(recordings, max_files=None):
    """
    Read each recording, extract its feature vector, and stack everything
    into (X, y).
    """
    if max_files is not None:
        recordings = recordings[:max_files]
 
    features, labels = [], []
    for signal, label in iter_signals(recordings):
        try:
            feats = extract_features(signal)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Feature extraction failed for a %s recording: %s", label, exc)
            continue
        features.append(feats)
        labels.append(label)
 
    if not features:
        raise RuntimeError(
            "No features could be extracted. Check --dataset-root and that "
            "CARDRF is laid out as described in the project summary."
        )
 
    X = np.vstack(features)
    y = np.array(labels)
    return X, y
 
 
def main():
    args = parse_args()
    utils.ensure_dirs()
 
    # Point the loader at the requested dataset root.
    utils.DATASET_ROOT = args.dataset_root
    utils.TRAIN_DIR = os.path.join(args.dataset_root, "LOS", "Train")
    utils.TEST_DIR = os.path.join(args.dataset_root, "LOS", "Test")
 
    logger.info("Loading training recordings from %s", utils.TRAIN_DIR)
    train_recordings = load_train_recordings()
    test_recordings = load_test_recordings()
 
    if not train_recordings:
        logger.error(
            "No training recordings found. Verify --dataset-root points at "
            "the CARDRF/CARDRF folder and the LOS/Train/<CLASS>/<DEVICE>/*.mat layout."
        )
        return
 
    logger.info("Extracting features for %d training recordings...", len(train_recordings))
    X, y = build_feature_matrix(train_recordings, max_files=args.max_files)
    logger.info("Feature matrix: %s, labels: %s", X.shape, y.shape)
 
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
 
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y_encoded,
        test_size=args.val_split,
        random_state=args.random_state,
        stratify=y_encoded,
    )
 
    logger.info("Training RandomForestClassifier (n_estimators=%d)...", args.n_estimators)
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        random_state=args.random_state,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
 
    logger.info("Evaluating on held-out validation split...")
    y_pred = model.predict(X_val)
    _report_and_plot(y_val, y_pred, label_encoder, split_name="validation")
 
    # Optionally evaluate against CARDRF's own Test/ split, if present.
    if test_recordings:
        logger.info("Extracting features for %d test recordings...", len(test_recordings))
        X_test, y_test_raw = build_feature_matrix(test_recordings, max_files=args.max_files)
 
        # The Test/ split can legitimately contain classes the model never
        # saw during training (e.g. Train/ is missing/incomplete for some
        # class on this machine). Rather than crashing on an unseen label,
        # drop those rows, warn loudly, and evaluate on the rest so a
        # partial/incomplete Train download doesn't lose 15+ minutes of
        # feature-extraction work.
        known_classes = set(label_encoder.classes_)
        seen_mask = np.array([label in known_classes for label in y_test_raw])
        unseen_labels = sorted(set(y_test_raw[~seen_mask]))
 
        if unseen_labels:
            logger.warning(
                "Test/ contains %d recordings with labels not present in Train/ "
                "(%s). These classes were never trained on -- check that "
                "LOS/Train has data for every class. Skipping them for this report.",
                int((~seen_mask).sum()),
                ", ".join(unseen_labels),
            )
 
        if seen_mask.any():
            X_test_known = X_test[seen_mask]
            y_test = label_encoder.transform(y_test_raw[seen_mask])
            y_test_pred = model.predict(X_test_known)
            _report_and_plot(y_test, y_test_pred, label_encoder, split_name="test")
        else:
            logger.error(
                "None of the Test/ labels match classes seen during training -- "
                "skipping test-split report entirely."
            )
 
    # Bundle model + label encoder + feature names together so predict.py
    # doesn't need to guess at preprocessing details.
    bundle = {
        "model": model,
        "label_encoder": label_encoder,
        "feature_names": FEATURE_NAMES,
    }
    utils.save_model(bundle)
    logger.info("Saved model bundle to %s", utils.MODEL_PATH)
 
 
def _report_and_plot(y_true, y_pred, label_encoder, split_name: str):
    target_names = label_encoder.classes_
 
    report_text = classification_report(y_true, y_pred, target_names=target_names)
    logger.info("Classification report (%s):\n%s", split_name, report_text)
 
    report_path = os.path.join(utils.REPORTS_DIR, f"classification_report_{split_name}.txt")
    with open(report_path, "w") as f:
        f.write(report_text)
 
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    ax.set_title(f"Confusion Matrix ({split_name})")
    fig.tight_layout()
 
    cm_path = os.path.join(utils.REPORTS_DIR, f"confusion_matrix_{split_name}.png")
    fig.savefig(cm_path)
    plt.close(fig)
    logger.info("Saved confusion matrix to %s", cm_path)
 
 
if __name__ == "__main__":
    main()