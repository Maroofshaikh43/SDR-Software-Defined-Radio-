#!/usr/bin/env python3
"""
doa_drone_tracker.py
====================
Direction‑of‑Arrival (DOA) for drone signals only.
Uses a trained classifier to ignore WiFi/Bluetooth and only show
the bearing when a UAV or UAV_Controller is detected.
The display is a radar‑style gauge with a needle and circular scale.
"""

import argparse
import os
import sys
import time
import traceback
from collections import Counter
import numpy as np

# ---------------------------------------------------------------------------
# Environment sanitisation (to avoid snap‑related glibc crashes)
# ---------------------------------------------------------------------------
def _sanitize_environment_and_reexec():
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if "/snap/" not in ld_path:
        return
    if os.environ.get("_DOA_REEXEC_DONE") == "1":
        return
    cleaned = ":".join(p for p in ld_path.split(":") if p and "/snap/" not in p)
    print("[env-fix] Cleaning LD_LIBRARY_PATH...")
    new_env = os.environ.copy()
    if cleaned:
        new_env["LD_LIBRARY_PATH"] = cleaned
    else:
        new_env.pop("LD_LIBRARY_PATH", None)
    new_env["_DOA_REEXEC_DONE"] = "1"
    os.execve(sys.executable, [sys.executable] + sys.argv, new_env)

_sanitize_environment_and_reexec()

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
# Add RF_Classifier to path
PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RF_Classifier")
if os.path.isdir(PROJECT_DIR):
    sys.path.insert(0, PROJECT_DIR)
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import uhd
except ImportError:
    print("ERROR: UHD Python bindings not found. Install: sudo apt install python3-uhd")
    sys.exit(1)

try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Wedge
    from matplotlib.transforms import Affine2D
    import matplotlib.transforms as mtransforms
    PLOTTING_AVAILABLE = True
except Exception:
    PLOTTING_AVAILABLE = False

import utils
from feature_extractor import extract_features

C = 299792458.0

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DRONE_CLASSES = {"UAV", "UAV_Controller"}   # Class names that count as "drone"
TIMEOUT_CLEAR = 2.0                         # seconds without detection before clearing display
SMOOTH_ALPHA = 0.7                          # smoothing factor (0..1); higher = smoother
MIN_ANGLE_CHANGE = 0.5                      # degrees; deadband to ignore jitter

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="USRP B210 DOA for drone signals (ignores WiFi/Bluetooth)"
    )
    # USRP / DOA settings
    p.add_argument("--freq", type=float, default=2.44e9,
                   help="Center frequency (Hz, default 2.44e9)")
    p.add_argument("--rate", type=float, default=20e6,
                   help="Sample rate (Hz, default 20e6)")
    p.add_argument("--gain", type=float, default=40.0,
                   help="RX gain in dB (default 40)")
    p.add_argument("--bandwidth", type=float, default=None,
                   help="Analog bandwidth (Hz, default = rate)")
    p.add_argument("--baseline", type=float, default=0.0625,
                   help="Antenna baseline (m), default 0.0625 (λ/2 at 2.4 GHz)")
    p.add_argument("--nsamps", type=int, default=200000,
                   help="Samples per DOA/classification block (default 200000)")
    p.add_argument("--avg", type=int, default=5,
                   help="Number of blocks averaged per DOA update (default 5)")
    p.add_argument("--antenna", type=str, default="RX2",
                   help="Antenna port name (default RX2)")
    p.add_argument("--args", type=str, default="",
                   help="Extra USRP device args")
    p.add_argument("--swap-channels", action="store_true",
                   help="Swap the two RX channels (reverses angle sign)")
    p.add_argument("--no-plot", action="store_true",
                   help="Disable live plot")
    p.add_argument("--min-confidence", type=float, default=0.5,
                   help="Minimum confidence to accept a classification (default 0.5)")
    p.add_argument("--classify-samps", type=int, default=None,
                   help="Samples used for classification (default = --nsamps)")

    # Model
    p.add_argument("--model-path", type=str, default=utils.MODEL_PATH,
                   help="Path to trained model bundle (default: RF_Classifier/models/model.pkl)")

    # Utility
    p.add_argument("--list-devices", action="store_true",
                   help="List connected USRP devices and exit")

    return p.parse_args()

# ---------------------------------------------------------------------------
# USRP helpers
# ---------------------------------------------------------------------------
def list_devices():
    print("Probing for USRP devices...")
    try:
        found = uhd.find(uhd.types.DeviceAddr(""))
    except Exception as e:
        print(f"ERROR probing: {e}")
        sys.exit(1)
    if not found:
        print("No USRP found.")
        sys.exit(1)
    for i, dev in enumerate(found):
        print(f"Device {i}: {dict(dev.to_dict())}")

def setup_usrp(args):
    try:
        usrp = uhd.usrp.MultiUSRP(args.args)
    except RuntimeError as e:
        print(f"Could not open USRP: {e}")
        sys.exit(1)
    num_ch = usrp.get_rx_num_channels()
    if num_ch < 2:
        print(f"Device has only {num_ch} RX channels; need 2.")
        sys.exit(1)
    channels = [0, 1]
    bw = args.bandwidth if args.bandwidth else args.rate
    try:
        usrp.set_clock_source("internal")
        usrp.set_time_source("internal")
        for ch in channels:
            usrp.set_rx_rate(args.rate, ch)
            usrp.set_rx_freq(uhd.types.TuneRequest(args.freq), ch)
            usrp.set_rx_gain(args.gain, ch)
            usrp.set_rx_bandwidth(bw, ch)
            usrp.set_rx_antenna(args.antenna, ch)
    except RuntimeError as e:
        print(f"USRP config error: {e}")
        sys.exit(1)
    print(f"USRP: {usrp.get_rx_freq(0)/1e6:.3f} MHz, {usrp.get_rx_rate(0)/1e6:.3f} Msps")
    return usrp, channels

def make_streamer(usrp, channels):
    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    st_args.channels = channels
    return usrp.get_rx_stream(st_args)

def start_continuous_streaming(usrp, rx_streamer, start_delay=0.1):
    usrp.set_time_now(uhd.types.TimeSpec(0.0))
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = False
    cmd.time_spec = uhd.types.TimeSpec(start_delay)
    rx_streamer.issue_stream_cmd(cmd)

def stop_continuous_streaming(rx_streamer):
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    rx_streamer.issue_stream_cmd(cmd)

def capture_block(rx_streamer, nsamps, channels):
    metadata = uhd.types.RXMetadata()
    buf = np.zeros((len(channels), nsamps), dtype=np.complex64)
    recv_buf = np.zeros((len(channels), rx_streamer.get_max_num_samps()), dtype=np.complex64)
    received = 0
    stall = 0
    while received < nsamps:
        n = rx_streamer.recv(recv_buf, metadata, 1.0)
        if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
            stall += 1
            if stall > 50:
                raise RuntimeError(f"Stream error: {metadata.strerror()}")
            continue
        if n == 0:
            continue
        take = min(n, nsamps - received)
        buf[:, received:received+take] = recv_buf[:, :take]
        received += take
    return buf

# ---------------------------------------------------------------------------
# DOA estimation
# ---------------------------------------------------------------------------
def estimate_doa(iq0, iq1, wavelength, baseline, swap=False):
    if swap:
        iq0, iq1 = iq1, iq0
    cross = iq0 * np.conj(iq1)
    mean_cross = np.mean(cross)
    phase_diff = np.angle(mean_cross)
    denom = np.sqrt(np.mean(np.abs(iq0)**2) * np.mean(np.abs(iq1)**2))
    coherence = np.abs(mean_cross) / denom if denom > 0 else 0.0
    ratio = (phase_diff * wavelength) / (2 * np.pi * baseline)
    ratio = np.clip(ratio, -1.0, 1.0)
    angle_deg = np.degrees(np.arcsin(ratio))
    return angle_deg, phase_diff, coherence

# ---------------------------------------------------------------------------
# Classification helper
# ---------------------------------------------------------------------------
def classify_signal(iq_samples, bundle, sample_rate, min_conf=0.5):
    amplitude = np.abs(iq_samples)
    features = extract_features(amplitude, sample_rate=sample_rate).reshape(1, -1)
    model = bundle["model"]
    le = bundle["label_encoder"]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        pred_idx = model.predict(features)[0]
        label = le.inverse_transform([pred_idx])[0]
        confidence = float(np.max(proba))
        if confidence < min_conf:
            return None, None, None
        all_probs = dict(zip(le.classes_, proba))
        return label, confidence, all_probs
    else:
        pred_idx = model.predict(features)[0]
        label = le.inverse_transform([pred_idx])[0]
        return label, None, None

# ---------------------------------------------------------------------------
# Radar gauge setup
# ---------------------------------------------------------------------------
def setup_radar_gauge(fig, ax):
    """Create a radar‑style gauge with a needle, scale, and labels."""
    # Use polar projection, but we want 0° at top, angles increase clockwise.
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetamin(-90)
    ax.set_thetamax(90)
    ax.set_rlim(0, 1)
    ax.set_xticklabels([])   # hide default theta labels

    # Draw the arc scale and ticks manually
    # We'll use a background arc (semi‑circle) with tick marks.
    # Since polar plot's grid is already there, we can add custom ticks.
    # For simplicity, we'll use the existing polar grid and add annotations.

    # Add major tick lines and labels at -90, -60, -30, 0, 30, 60, 90
    tick_angles = np.arange(-90, 91, 30)
    tick_labels = [f"{a}°" for a in tick_angles]
    # Place text at radial distance 1.05
    for a, lab in zip(tick_angles, tick_labels):
        rad = np.radians(a)
        x = 1.08 * np.sin(rad)
        y = 1.08 * np.cos(rad)
        ax.text(x, y, lab, ha='center', va='center', fontsize=9, weight='bold')

    # Add minor ticks (every 10°)
    minor_angles = np.arange(-90, 91, 10)
    for a in minor_angles:
        if a % 30 == 0:
            continue
        rad = np.radians(a)
        x1 = 0.95 * np.sin(rad)
        y1 = 0.95 * np.cos(rad)
        x2 = 1.0 * np.sin(rad)
        y2 = 1.0 * np.cos(rad)
        ax.plot([x1, x2], [y1, y2], color='gray', linewidth=1, transform=ax.transData)

    # Draw a semi‑circular arc (background ring)
    arc = Arc((0,0), 2.0, 2.0, theta1=-90, theta2=90, linewidth=2, color='lightgray', fill=None)
    ax.add_patch(arc)

    # Add a coloured arc to indicate the "active" range (maybe green)
    # We'll skip that for clarity.

    # Create the needle (line) – initially invisible
    needle, = ax.plot([0,0], [0,0], color='red', linewidth=3, solid_capstyle='round')
    needle.set_visible(False)

    # Add a centre dot
    centre_dot = ax.plot(0, 0, 'ko', markersize=6)[0]

    # Add a digital readout text (angle and class) – placed at centre slightly above?
    # We'll update it each frame.
    info_text = ax.text(0, 0.3, "", ha='center', va='center', fontsize=14, weight='bold',
                        transform=ax.transData)

    return needle, info_text

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(args):
    # Wavelength & baseline
    wavelength = C / args.freq
    print(f"λ = {wavelength*100:.2f} cm, baseline = {args.baseline*100:.2f} cm")
    if args.baseline > wavelength/2:
        print("WARNING: baseline > λ/2 → angle ambiguity possible.")

    # Load model
    try:
        bundle = utils.load_model(args.model_path)
        print(f"Loaded model from {args.model_path}")
        print(f"Classes: {bundle['label_encoder'].classes_}")
    except Exception as e:
        print(f"Failed to load model: {e}")
        sys.exit(1)

    # USRP setup
    usrp, channels = setup_usrp(args)
    rx_streamer = make_streamer(usrp, channels)

    # Plotting
    use_plot = (not args.no_plot) and PLOTTING_AVAILABLE
    fig = ax = needle = info_text = None
    if use_plot:
        try:
            plt.ion()
            fig = plt.figure(figsize=(7,7))
            ax = fig.add_subplot(111, projection="polar")
            needle, info_text = setup_radar_gauge(fig, ax)
            fig.canvas.draw_idle()
        except Exception as e:
            print(f"Plot error: {e}, continuing without plot")
            use_plot = False

    # Start streaming
    start_continuous_streaming(usrp, rx_streamer)
    print("\nTracking drone signals only. Press Ctrl+C to stop.\n")

    class_samps = args.classify_samps if args.classify_samps is not None else args.nsamps

    # State variables
    smooth_angle = None
    last_displayed = None
    last_detection_time = 0.0
    display_angle = None
    display_label = None
    display_conf = 0.0
    coh_est = 0.0

    try:
        while True:
            angles = []
            coherences = []
            labels = []
            confs = []

            for _ in range(args.avg):
                block = capture_block(rx_streamer, args.nsamps, channels)
                iq0, iq1 = block[0], block[1]

                # ---- Classification ----
                if len(iq0) >= class_samps:
                    iq_class = iq0[:class_samps]
                else:
                    iq_class = np.pad(iq0, (0, class_samps - len(iq0)))
                label, conf, _ = classify_signal(iq_class, bundle, args.rate,
                                                 args.min_confidence)

                # ---- DOA ----
                a, _, coh = estimate_doa(iq0, iq1, wavelength, args.baseline,
                                         swap=args.swap_channels)

                # ---- Accept only drone classes ----
                if label is not None and label in DRONE_CLASSES:
                    angles.append(a)
                    coherences.append(coh)
                    labels.append(label)
                    confs.append(conf if conf is not None else 0.0)

            if angles:
                raw_angle = float(np.median(angles))
                coh_est = float(np.mean(coherences))
                cnt = Counter(labels)
                main_label, _ = cnt.most_common(1)[0]
                avg_conf = np.mean(confs)

                # ---- Smoothing ----
                if smooth_angle is None:
                    smooth_angle = raw_angle
                else:
                    smooth_angle = SMOOTH_ALPHA * smooth_angle + (1 - SMOOTH_ALPHA) * raw_angle

                # ---- Deadband ----
                if last_displayed is None or abs(smooth_angle - last_displayed) > MIN_ANGLE_CHANGE:
                    last_displayed = smooth_angle

                display_angle = last_displayed
                display_label = main_label
                display_conf = avg_conf
                last_detection_time = time.time()
            else:
                # No drone – leave display unchanged until timeout
                pass

            # ---- Display update ----
            now = time.time()
            if display_angle is not None and (now - last_detection_time) < TIMEOUT_CLEAR:
                # Console output
                msg = (f"DOA: {display_angle:+7.2f}°  Class: {display_label:12s}  "
                       f"Conf: {display_conf:.2f}  Coh: {coh_est:.2f}")
                sys.stdout.write("\r" + msg)
                sys.stdout.flush()

                # Plot update: needle points at angle
                if use_plot and needle is not None:
                    rad_angle = np.radians(display_angle)
                    # Needle from centre to edge at radius 0.95
                    x = [0, 0.95 * np.sin(rad_angle)]
                    y = [0, 0.95 * np.cos(rad_angle)]
                    needle.set_data(x, y)
                    needle.set_visible(True)
                    # Update info text
                    info_text.set_text(f"{display_angle:.1f}°\n{display_label}")
                    ax.set_title(f"Drone DOA – {display_label}")
                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()
            else:
                # Clear console line
                sys.stdout.write("\r" + " " * 80 + "\r")
                sys.stdout.flush()
                # Hide needle and show "No signal"
                if use_plot and needle is not None:
                    needle.set_visible(False)
                    info_text.set_text("No signal")
                    ax.set_title("No drone signal detected")
                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()

            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        stop_continuous_streaming(rx_streamer)
        print("USRP stream stopped.")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    if args.list_devices:
        list_devices()
        return
    try:
        run(args)
    except Exception as e:
        print("\nUnexpected error:")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()