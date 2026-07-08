#!/usr/bin/env python3
"""
detect24_classify.py
USRP B210 2.4 GHz RF Classifier (live) - classifies captured windows as
WiFi / Bluetooth / UAV / UAV_Controller using the model trained by
train.py (models/model.pkl).

Requires: numpy, scipy, uhd (UHD Python bindings), joblib, scikit-learn
Must be run from (or with PYTHONPATH pointing at) your RF_Classifier
project folder, since it imports feature_extractor.py and utils.py from it.

*** IMPORTANT CAVEAT ***
CARDRF's .mat recordings are real-valued voltage waveforms captured off a
scope/spectrum analyzer (Channel_1/Data, dtype int16). A USRP B210 instead
streams complex baseband IQ samples. Those are not the same kind of signal.
This script bridges the gap by taking the instantaneous amplitude
(np.abs(iq)) as a stand-in for the "real waveform" your model was trained
on. This is a reasonable approximation but NOT guaranteed to match CARDRF's
capture characteristics - validate against known WiFi/RC transmissions
before trusting field results, and re-train if accuracy is poor.
"""

import os
import sys
import time

import numpy as np

if np.__version__.startswith('2.'):
    print("NumPy 2.x detected! Please downgrade:")
    print("   pip install 'numpy<2.0'")
    sys.exit(1)

import uhd

# Make sure we can import the project's own modules regardless of cwd.
PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RF_Classifier")
if os.path.isdir(PROJECT_DIR):
    sys.path.insert(0, PROJECT_DIR)
else:
    # Fallback: assume this script lives alongside utils.py / feature_extractor.py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import utils                                # noqa: E402
from feature_extractor import extract_features   # noqa: E402

# --- Configuration ---
CENTER_FREQ = 2.44e9        # Center of 2.4 GHz ISM band (Hz)
SAMPLE_RATE = 20e6          # 20 MHz - wide enough to capture a full WiFi channel
GAIN = 30                   # dB, tune to your antenna/environment
WINDOW_SAMPLES = 200_000    # samples per classification window (~10 ms at 20 MHz)
CAPTURE_DURATION = 15       # seconds, for timed mode
CHANNEL = 0
MIN_CONFIDENCE = 0.5        # below this, report "Uncertain" instead of the top label


def init_usrp():
    """Initialize USRP B210 receiver."""
    try:
        usrp = uhd.usrp.MultiUSRP("")
        if usrp.get_num_mboards() == 0:
            raise RuntimeError("No USRP found")

        usrp.set_rx_rate(SAMPLE_RATE, CHANNEL)
        usrp.set_rx_freq(uhd.libpyuhd.types.tune_request(CENTER_FREQ), CHANNEL)
        usrp.set_rx_gain(GAIN, CHANNEL)
        usrp.set_rx_antenna('RX2', CHANNEL)

        print(f"USRP B210 initialized at {CENTER_FREQ/1e6:.2f} MHz, "
              f"{SAMPLE_RATE/1e6:.1f} Msps.")
        return usrp
    except Exception as e:
        print("Hardware Connection Failed!")
        print("1. Check your USB 3.0 cable connection.")
        print("2. Run `uhd_find_devices` to see if UHD detects your USRP.")
        print(f"Original Error: {e}")
        sys.exit(1)


def make_streamer(usrp):
    stream_args = uhd.usrp.StreamArgs("fc64", "sc16")
    stream_args.channels = [CHANNEL]
    return usrp.get_rx_stream(stream_args)


def start_stream(streamer):
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = True
    streamer.issue_stream_cmd(cmd)
    time.sleep(0.05)


def stop_stream(streamer):
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    streamer.issue_stream_cmd(cmd)
    time.sleep(0.05)


def capture_window(streamer, metadata, num_samples=WINDOW_SAMPLES, retries=50):
    """Capture num_samples complex IQ samples, retrying on dropped chunks."""
    out = np.zeros(num_samples, dtype=np.complex128)
    received = 0
    chunk_size = 4096
    buf = np.zeros((1, chunk_size), dtype=np.complex128)

    attempt = 0
    while received < num_samples and attempt < retries:
        attempt += 1
        try:
            num_rx = streamer.recv(buf, metadata)
        except Exception:
            continue

        if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
            continue
        if num_rx == 0:
            continue

        take = min(num_rx, num_samples - received)
        out[received:received + take] = buf[0][:take]
        received += take

    return out[:received], received


def load_classifier(model_path=None):
    """Load the trained model bundle {model, label_encoder, feature_names}."""
    path = model_path or utils.MODEL_PATH
    try:
        bundle = utils.load_model(path)
    except FileNotFoundError as exc:
        print(str(exc))
        print("Train a model first with train.py, or pass --model-path.")
        sys.exit(1)
    return bundle


def classify_window(bundle, iq_samples: np.ndarray, sample_rate: float):
    """
    Convert a captured IQ window into the amplitude waveform the model
    expects, extract features, and return (label, confidence, all_probs).
    """
    # Amplitude envelope as a stand-in for CARDRF's real-valued waveform.
    amplitude = np.abs(iq_samples)

    features = extract_features(amplitude, sample_rate=sample_rate).reshape(1, -1)

    model = bundle["model"]
    label_encoder = bundle["label_encoder"]

    pred_idx = model.predict(features)[0]
    label = label_encoder.inverse_transform([pred_idx])[0]

    confidence = None
    all_probs = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        all_probs = dict(zip(label_encoder.classes_, proba))
        confidence = float(np.max(proba))

    if confidence is not None and confidence < MIN_CONFIDENCE:
        label = "Uncertain"

    return label, confidence, all_probs


def run_monitor(streamer, metadata, bundle, duration=None):
    """Core live classification loop. If duration is None, runs until Ctrl+C."""
    frame_count = 0
    dropped_frames = 0
    label_counts = {}

    start_time = time.time()
    mode_label = f"for {duration:.1f} seconds" if duration else "LIVE (Ctrl+C to stop)"
    print(f"Classifying 2.4 GHz activity {mode_label}...\n")

    try:
        while True:
            if duration is not None and (time.time() - start_time) >= duration:
                break

            samples, received = capture_window(streamer, metadata)
            if received < WINDOW_SAMPLES // 2:
                dropped_frames += 1
                continue

            frame_count += 1
            label, confidence, all_probs = classify_window(bundle, samples, SAMPLE_RATE)
            label_counts[label] = label_counts.get(label, 0) + 1

            conf_str = f"{confidence:.2f}" if confidence is not None else "n/a"

            if duration is not None:
                print(f"Frame {frame_count:5d} | Elapsed {time.time()-start_time:5.1f}s | "
                      f"Prediction: {label:15s} | Confidence: {conf_str}")
            else:
                print(f"\r[{time.strftime('%H:%M:%S')}] Frame {frame_count:6d} | "
                      f"Prediction: {label:15s} | Confidence: {conf_str}   ",
                      end="", flush=True)

    except KeyboardInterrupt:
        print("\nStopped by user.")

    if duration is None:
        print()

    return label_counts, frame_count, dropped_frames


def print_summary(label_counts, frame_count, dropped_frames):
    print("\n" + "=" * 40)
    print("--- Session Summary ---")
    print(f"Total frames classified: {frame_count}")
    if dropped_frames:
        print(f"Frames dropped/incomplete: {dropped_frames}")

    if not label_counts:
        print("No frames were successfully classified.")
    else:
        print("Prediction breakdown:")
        for label, count in sorted(label_counts.items(), key=lambda kv: kv[1], reverse=True):
            pct = 100.0 * count / frame_count
            print(f"  {label:15s} {count:5d}  ({pct:5.1f}%)")

    print("=" * 40)


def main():
    print("=" * 60)
    print("USRP B210 2.4 GHz RF Classifier (WiFi / Bluetooth / UAV / UAV_Controller)")
    print("=" * 60)

    bundle = load_classifier()

    usrp = init_usrp()
    streamer = make_streamer(usrp)
    metadata = uhd.types.RXMetadata()

    start_stream(streamer)

    print("\nOPTIONS:")
    print(f"  1. Timed capture ({CAPTURE_DURATION:.0f} seconds, then summary)")
    print("  2. Live monitoring (runs until you press Ctrl+C)")
    choice = input("\nSelect option (1-2): ").strip()

    duration = None if choice == '2' else CAPTURE_DURATION

    label_counts, frame_count, dropped_frames = run_monitor(
        streamer, metadata, bundle, duration=duration
    )

    print_summary(label_counts, frame_count, dropped_frames)

    stop_stream(streamer)
    print("USRP hardware released cleanly.")


if __name__ == "__main__":
    main()