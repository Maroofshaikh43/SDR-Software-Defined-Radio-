#!/usr/bin/env python3
"""
doa_drone_tracker.py
====================
Direction-of-Arrival (DOA) drone tracker — upgraded DOA engine.

Hardware
--------
  1× USRP B210
    RX1 (channel 0)  →  Left  patch antenna
    RX2 (channel 1)  →  Right patch antenna

  Antenna spacing:   6.5 cm  (d = 0.065 m)
  Operating freq:    2.4 GHz  (λ = 12.5 cm,  d/λ = 0.52)
  Unambiguous range: ±74.3°  (for phase-based methods)

DOA algorithms (adaptive, best-first):
  MUSIC > MVDR > Delay-and-Sum > Phase Interferometry >
  Gaussian Fit > RSSI Weighted Centroid > RSSI Maximum

All existing functionality is preserved:
  • Drone / RC-controller detection via ML classifier
  • WiFi / Bluetooth rejection
  • Live radar-gauge matplotlib display
  • Console RSSI + DOA readout
  • Calibration mode (--calibrate, broadside source required)
"""

import argparse
import logging
import os
import sys
import time
import traceback
from collections import Counter, deque
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Environment sanitisation  (prevents snap-related glibc crashes)
# ---------------------------------------------------------------------------
def _sanitize_environment_and_reexec() -> None:
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if "/snap/" not in ld_path:
        return
    if os.environ.get("_DOA_REEXEC_DONE") == "1":
        return
    cleaned = ":".join(p for p in ld_path.split(":") if p and "/snap/" not in p)
    print("[env-fix] Cleaning LD_LIBRARY_PATH and re-exec …")
    new_env = os.environ.copy()
    if cleaned:
        new_env["LD_LIBRARY_PATH"] = cleaned
    else:
        new_env.pop("LD_LIBRARY_PATH", None)
    new_env["_DOA_REEXEC_DONE"] = "1"
    os.execve(sys.executable, [sys.executable] + sys.argv, new_env)


_sanitize_environment_and_reexec()

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Search for RF_Classifier in order of preference:
#   1. RF_Classifier/ next to this script  (original layout)
#   2. ../SDR/RF_Classifier/               (actual layout on this machine)
#   3. Script directory itself             (fallback)
_CANDIDATE_DIRS = [
    os.path.join(_SCRIPT_DIR, "RF_Classifier"),
    os.path.join(os.path.dirname(_SCRIPT_DIR), "SDR", "RF_Classifier"),
    os.path.join(os.path.expanduser("~"), "Desktop", "SDR", "RF_Classifier"),
]
_CLASSIFIER_DIR = next((d for d in _CANDIDATE_DIRS if os.path.isdir(d)), _SCRIPT_DIR)
sys.path.insert(0, _CLASSIFIER_DIR)

# ---------------------------------------------------------------------------
# Mandatory imports
# ---------------------------------------------------------------------------
try:
    import uhd
except ImportError:
    print("ERROR: UHD Python bindings not found.  Install: sudo apt install python3-uhd")
    sys.exit(1)

import utils                         # RF_Classifier/utils.py  (model loader)
from feature_extractor import extract_features

# DOA engine
from doa import DOAEngine, DOAEngineConfig, ArrayConfig, CalibrationManager, DOAVisualizer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("doa_tracker")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
C = 299_792_458.0
DRONE_CLASSES = {"UAV", "UAV_Controller"}
TIMEOUT_CLEAR = 2.0          # seconds without detection → clear display
MIN_ANGLE_CHANGE = 0.5       # degrees deadband for console output

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Single USRP B210 (2-antenna) adaptive DOA drone tracker",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ── USRP / RF ────────────────────────────────────────────────────────
    p.add_argument("--freq", type=float, default=2.4e9,
                   help="Centre frequency (Hz)")
    p.add_argument("--rate", type=float, default=20e6,
                   help="Sample rate (Hz)")
    p.add_argument("--gain", type=float, default=40.0,
                   help="RX gain (dB)")
    p.add_argument("--bandwidth", type=float, default=None,
                   help="Analogue bandwidth (Hz, default=rate)")
    p.add_argument("--antenna", type=str, default="RX2",
                   help="Antenna port name for both RX channels")
    p.add_argument("--args", type=str, default="",
                   help="Extra UHD device args (e.g. 'serial=XXXXXXXX')")
    p.add_argument("--nsamps", type=int, default=200_000,
                   help="IQ samples per processing block")
    p.add_argument("--avg", type=int, default=3,
                   help="Drone-signal blocks to accumulate per DOA update")

    # ── Array geometry ────────────────────────────────────────────────────
    p.add_argument("--spacing", type=float, default=0.065,
                   help="Antenna spacing centre-to-centre (metres)")

    # ── Algorithm tuning ──────────────────────────────────────────────────
    p.add_argument("--force-algo", type=str, default=None,
                   choices=["rssi_max", "weighted_centroid", "gaussian_fit",
                            "phase_interferometry", "beamforming", "mvdr", "music"],
                   help="Override adaptive algorithm selection")
    p.add_argument("--kalman-process-noise", type=float, default=1.0,
                   help="Kalman process noise q (deg²/s).  Larger = more responsive")
    p.add_argument("--kalman-measurement-noise", type=float, default=5.0,
                   help="Kalman measurement noise std (deg).  Larger = smoother")

    # ── Calibration ───────────────────────────────────────────────────────
    p.add_argument("--calibrate", action="store_true",
                   help="Run broadside calibration routine then exit.  "
                        "Place the signal source directly in front of the array "
                        "(θ=0°, broadside) before running.")
    p.add_argument("--calibrate-blocks", type=int, default=20,
                   help="Number of IQ blocks to average during calibration")
    p.add_argument("--calibration-file", type=str, default="doa_calibration.json",
                   help="Path to calibration JSON file")

    # ── Display ───────────────────────────────────────────────────────────
    p.add_argument("--no-plot", action="store_true",
                   help="Disable live matplotlib display")

    # ── Classification ────────────────────────────────────────────────────
    p.add_argument("--min-confidence", type=float, default=0.5,
                   help="Minimum classifier confidence to accept a label")
    p.add_argument("--classify-samps", type=int, default=None,
                   help="IQ samples used for classification (default=nsamps)")
    p.add_argument("--model-path", type=str, default=utils.MODEL_PATH,
                   help="Path to the trained model bundle")

    # ── Utility ───────────────────────────────────────────────────────────
    p.add_argument("--list-devices", action="store_true",
                   help="List connected USRP devices and exit")
    p.add_argument("--debug", action="store_true",
                   help="Print raw per-block classifier output (all classes + probs)")
    p.add_argument("--verbose", action="store_true",
                   help="Enable DEBUG logging from the DOA engine")

    # ── Deprecated backwards-compat args (ignored silently) ──────────────
    p.add_argument("--baseline", type=float, default=None,
                   help=argparse.SUPPRESS)
    p.add_argument("--swap-channels", action="store_true",
                   help=argparse.SUPPRESS)

    return p.parse_args()


# ---------------------------------------------------------------------------
# USRP helpers  (single B210, 2 RX channels)
# ---------------------------------------------------------------------------

def list_devices() -> None:
    print("Probing for USRP devices …")
    try:
        found = uhd.find(uhd.types.DeviceAddr(""))
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    if not found:
        print("No USRP devices found.")
        sys.exit(0)
    for i, dev in enumerate(found):
        print(f"  Device {i}: {dict(dev.to_dict())}")


def _open_usrp_with_retry(
    dev_args: str,
    max_attempts: int = 5,
    retry_delay: float = 1.5,
) -> "uhd.usrp.MultiUSRP":
    """
    Open a MultiUSRP with retry logic.

    The B210 uploads firmware on first connection; the device briefly
    re-enumerates, which causes transient open failures.  Retrying after
    a short pause almost always succeeds.
    """
    last_err: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return uhd.usrp.MultiUSRP(dev_args)
        except (RuntimeError, LookupError) as exc:
            last_err = exc
            print(f"  [WARN] USRP open attempt {attempt}/{max_attempts} failed "
                  f"({exc}); retrying in {retry_delay:.1f}s …")
            time.sleep(retry_delay)
    print(f"ERROR: Could not open USRP after {max_attempts} attempts: {last_err}")
    sys.exit(1)


def setup_usrp(args: argparse.Namespace) -> "uhd.usrp.MultiUSRP":
    """Open and configure the single B210 for 2-channel coherent RX."""
    usrp = _open_usrp_with_retry(args.args)
    if usrp.get_rx_num_channels() < 2:
        print("ERROR: USRP has fewer than 2 RX channels; a B210 is required.")
        sys.exit(1)

    bw = args.bandwidth or args.rate
    for ch in [0, 1]:
        usrp.set_rx_rate(args.rate, ch)
        usrp.set_rx_freq(uhd.types.TuneRequest(args.freq), ch)
        usrp.set_rx_gain(args.gain, ch)
        usrp.set_rx_bandwidth(bw, ch)
        usrp.set_rx_antenna(args.antenna, ch)
    usrp.set_clock_source("internal")
    usrp.set_time_source("internal")

    print(
        f"USRP ready: {usrp.get_rx_freq(0)/1e6:.3f} MHz  "
        f"{usrp.get_rx_rate(0)/1e6:.3f} Msps  "
        f"gain={usrp.get_rx_gain(0):.1f} dB"
    )
    return usrp


def make_streamer(usrp: "uhd.usrp.MultiUSRP") -> "uhd.usrp.RxStreamer":
    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    st_args.channels = [0, 1]
    return usrp.get_rx_stream(st_args)


def start_streaming(usrp: "uhd.usrp.MultiUSRP", streamer: "uhd.usrp.RxStreamer",
                    delay: float = 0.1) -> None:
    usrp.set_time_now(uhd.types.TimeSpec(0.0))
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = False
    cmd.time_spec = uhd.types.TimeSpec(delay)
    streamer.issue_stream_cmd(cmd)


def stop_streaming(streamer: "uhd.usrp.RxStreamer") -> None:
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    streamer.issue_stream_cmd(cmd)


def capture_block(
    streamer: "uhd.usrp.RxStreamer",
    nsamps: int,
) -> np.ndarray:
    """
    Capture `nsamps` samples from both RX channels simultaneously.

    Returns
    -------
    buf : np.ndarray, shape (2, nsamps), complex64
        buf[0] = Left channel (RX1)
        buf[1] = Right channel (RX2)
    """
    metadata = uhd.types.RXMetadata()
    buf = np.zeros((2, nsamps), dtype=np.complex64)
    recv_buf = np.zeros((2, streamer.get_max_num_samps()), dtype=np.complex64)
    received = 0
    stall = 0
    while received < nsamps:
        n = streamer.recv(recv_buf, metadata, 1.0)
        if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
            stall += 1
            if stall > 50:
                raise RuntimeError(f"Stream error: {metadata.strerror()}")
            continue
        if n == 0:
            continue
        take = min(n, nsamps - received)
        buf[:, received:received + take] = recv_buf[:, :take]
        received += take
    return buf


# ---------------------------------------------------------------------------
# Classification helper
# ---------------------------------------------------------------------------

def classify_signal(
    iq_samples: np.ndarray,
    bundle: dict,
    sample_rate: float,
    min_conf: float = 0.5,
    return_raw: bool = False,
):
    """
    Classify one block of IQ samples with the trained RF classifier.

    Parameters
    ----------
    iq_samples : np.ndarray, complex
        Raw IQ block.
    bundle     : dict
        Model bundle from utils.load_model().
    sample_rate: float
        Sample rate in Hz.
    min_conf   : float
        Minimum probability to accept; below this returns (None, None, None).
    return_raw : bool
        If True, always return raw prediction + a 4th `passed` bool element.

    Returns
    -------
    (label, confidence, all_probs)            — normal mode
    (label, confidence, all_probs, passed)    — return_raw=True
    """
    amplitude = np.abs(iq_samples)
    feats = extract_features(amplitude, sample_rate=sample_rate).reshape(1, -1)
    model = bundle["model"]
    le = bundle["label_encoder"]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(feats)[0]
        pred_idx = model.predict(feats)[0]
        label = le.inverse_transform([pred_idx])[0]
        confidence = float(np.max(proba))
        all_probs = dict(zip(le.classes_, proba))
        passed = confidence >= min_conf
        if return_raw:
            return label, confidence, all_probs, passed
        if not passed:
            return None, None, None
        return label, confidence, all_probs
    else:
        pred_idx = model.predict(feats)[0]
        label = le.inverse_transform([pred_idx])[0]
        if return_raw:
            return label, None, None, True
        return label, None, None


# ---------------------------------------------------------------------------
# Calibration routine
# ---------------------------------------------------------------------------

def run_calibration(
    args: argparse.Namespace,
    usrp: "uhd.usrp.MultiUSRP",
    streamer: "uhd.usrp.RxStreamer",
    cal_mgr: CalibrationManager,
) -> None:
    """
    Broadside calibration: capture blocks, measure phase/RSSI offsets, save.

    The signal source must be placed directly in front of the array (θ=0°).
    """
    print(
        "\n[CALIBRATION] Place the signal source at θ=0° (directly in front of the array)."
        f"\nCapturing {args.calibrate_blocks} blocks …"
    )
    time.sleep(2.0)  # give operator time to position source

    x1_blocks = []
    x2_blocks = []
    for i in range(args.calibrate_blocks):
        buf = capture_block(streamer, args.nsamps)
        x1_blocks.append(buf[0].astype(np.complex128))
        x2_blocks.append(buf[1].astype(np.complex128))
        print(f"  Block {i+1}/{args.calibrate_blocks}", end="\r")

    print()
    cal_data = cal_mgr.run_broadside_calibration(x1_blocks, x2_blocks)
    print(
        f"[CALIBRATION] Done.\n"
        f"  phase_offset   = {cal_data.phase_offset_rad:.6f} rad "
        f"({np.degrees(cal_data.phase_offset_rad):.3f}°)\n"
        f"  rssi_off_left  = {cal_data.rssi_offset_left_db:+.3f} dB\n"
        f"  rssi_off_right = {cal_data.rssi_offset_right_db:+.3f} dB\n"
        f"  Saved to: {cal_mgr.path}"
    )


# ---------------------------------------------------------------------------
# Main tracking loop
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    if args.verbose:
        logging.getLogger("doa").setLevel(logging.DEBUG)
        logging.getLogger("doa_tracker").setLevel(logging.DEBUG)

    # ── Load classifier model ─────────────────────────────────────────────
    try:
        bundle = utils.load_model(args.model_path)
        print(f"Model loaded from {args.model_path}")
        print(f"Classes: {bundle['label_encoder'].classes_}")
    except Exception as exc:
        print(f"ERROR loading model: {exc}")
        sys.exit(1)

    # ── DOA engine configuration ──────────────────────────────────────────
    array_cfg = ArrayConfig(
        frequency=args.freq,
        spacing=args.spacing,
    )
    engine_cfg = DOAEngineConfig(
        array=array_cfg,
        calibration_path=args.calibration_file,
        kalman_process_noise=args.kalman_process_noise,
        kalman_measurement_noise=args.kalman_measurement_noise,
    )
    cal_mgr = CalibrationManager(args.calibration_file)
    engine = DOAEngine(config=engine_cfg, calibration=cal_mgr)

    # ── USRP setup ────────────────────────────────────────────────────────
    usrp = setup_usrp(args)
    streamer = make_streamer(usrp)

    # ── Calibration mode: capture, compute, save, exit ────────────────────
    if args.calibrate:
        start_streaming(usrp, streamer)
        try:
            run_calibration(args, usrp, streamer, cal_mgr)
            engine.update_calibration_offset(cal_mgr.phase_offset)
        finally:
            stop_streaming(streamer)
        return

    # ── Visualizer ────────────────────────────────────────────────────────
    use_plot = (not args.no_plot)
    viz = DOAVisualizer(
        antenna_angles=array_cfg.rssi_angles,
        scan_angles=engine_cfg.scan_angles,
    )
    if use_plot:
        if not viz.build():
            print("[WARN] Could not build visualization; continuing without plot.")
            use_plot = False

    # ── Streaming ─────────────────────────────────────────────────────────
    start_streaming(usrp, streamer)
    print(
        f"\nTracking drone signals.  "
        f"Freq={args.freq/1e9:.3f} GHz  "
        f"Rate={args.rate/1e6:.1f} Msps  "
        f"Spacing={args.spacing*100:.1f} cm  "
        f"Cal={cal_mgr.status}"
        f"\nPress Ctrl+C to stop.\n"
    )

    class_samps = args.classify_samps or args.nsamps
    last_detection_time = 0.0
    last_result = None
    last_printed_angle: Optional[float] = None
    consecutive_errors = 0
    MAX_ERRORS = 20

    try:
        while True:
            # ── Accumulate drone-classified blocks ────────────────────────
            x1_blocks = []
            x2_blocks = []
            labels = []
            confs = []

            for _ in range(args.avg):
                # Capture one block from both channels simultaneously
                try:
                    buf = capture_block(streamer, args.nsamps)
                    consecutive_errors = 0
                except RuntimeError as exc:
                    consecutive_errors += 1
                    sys.stdout.write(f"\r[WARN] Stream error ({consecutive_errors}/{MAX_ERRORS}): {exc}  ")
                    if consecutive_errors >= MAX_ERRORS:
                        print("\nToo many consecutive stream failures. Exiting.")
                        raise
                    continue

                x1_raw = buf[0]   # Left  / RX1
                x2_raw = buf[1]   # Right / RX2

                # ── Classify using the stronger-channel IQ ────────────────
                rssi_l = float(10.0 * np.log10(np.mean(np.abs(x1_raw) ** 2) + 1e-30))
                rssi_r = float(10.0 * np.log10(np.mean(np.abs(x2_raw) ** 2) + 1e-30))
                primary = x1_raw if rssi_l >= rssi_r else x2_raw
                class_iq = primary[:class_samps] if len(primary) >= class_samps else np.pad(
                    primary, (0, class_samps - len(primary))
                )

                if args.debug:
                    raw_label, raw_conf, raw_probs, passed = classify_signal(
                        class_iq, bundle, args.rate, args.min_confidence, return_raw=True
                    )
                    prob_str = (
                        ", ".join(f"{k}={v:.2f}" for k, v in raw_probs.items())
                        if raw_probs else "n/a"
                    )
                    print(
                        f"\n[DEBUG] label={raw_label:14s}  conf={raw_conf if raw_conf else float('nan'):.3f}  "
                        f"pass={passed}  drone={raw_label in DRONE_CLASSES}  "
                        f"RSSI=({rssi_l:.1f},{rssi_r:.1f}) dBFS  "
                        f"probs=[{prob_str}]"
                    )
                    label = raw_label if passed else None
                    conf = raw_conf if passed else None
                else:
                    label, conf, _ = classify_signal(
                        class_iq, bundle, args.rate, args.min_confidence
                    )

                # ── Accept only drone-class blocks ────────────────────────
                if label is not None and label in DRONE_CLASSES:
                    x1_blocks.append(x1_raw.astype(np.complex128))
                    x2_blocks.append(x2_raw.astype(np.complex128))
                    labels.append(label)
                    confs.append(conf if conf is not None else 1.0)

            # ── DOA estimation from accumulated drone blocks ───────────────
            if x1_blocks:
                # Stack all accepted blocks for better covariance estimation
                x1_all = np.concatenate(x1_blocks)
                x2_all = np.concatenate(x2_blocks)

                result = engine.process(
                    x1_all, x2_all,
                    force_algorithm=args.force_algo,
                )
                # Attach classifier metadata
                result.target_detected = True
                cnt = Counter(labels)
                result.classifier = cnt.most_common(1)[0][0]
                result.classifier_confidence = float(np.mean(confs))
                last_result = result
                last_detection_time = time.time()

            # ── Display update ─────────────────────────────────────────────
            now = time.time()
            if last_result is not None and (now - last_detection_time) < TIMEOUT_CLEAR:
                r = last_result

                # ── Console output ────────────────────────────────────────
                if (
                    last_printed_angle is None
                    or abs(r.filtered_angle - last_printed_angle) > MIN_ANGLE_CHANGE
                ):
                    msg = (
                        f"  {r.filtered_angle:+7.2f}°  "
                        f"algo={r.algorithm_used:20s}  "
                        f"conf={r.confidence:.2f}  "
                        f"SNR={r.SNR:+6.1f}dB  "
                        f"Δφ={np.degrees(r.phase_difference):+7.2f}°  "
                        f"coh={r.correlation:.2f}  "
                        f"RSSI[L,R]=({r.RSSI_left:.1f},{r.RSSI_right:.1f})dBFS  "
                        f"class={r.classifier}"
                    )
                    sys.stdout.write("\r" + msg + "  ")
                    sys.stdout.flush()
                    last_printed_angle = r.filtered_angle

                # ── Visualization ─────────────────────────────────────────
                if use_plot:
                    # Choose spectrum to display (use 'is not None' — numpy arrays
                    # are truthy/falsy per-element and break bare 'or')
                    spectrum = (
                        r.music_spectrum if r.music_spectrum is not None else
                        r.mvdr_spectrum  if r.mvdr_spectrum  is not None else
                        r.beam_spectrum
                    )
                    spec_label = (
                        "MUSIC Spectrum" if r.music_spectrum is not None else
                        "MVDR Spectrum"  if r.mvdr_spectrum  is not None else
                        "Beam Spectrum"  if r.beam_spectrum  is not None else
                        "Spectrum"
                    )
                    viz.update(
                        angle_deg=r.raw_angle,
                        filtered_angle_deg=r.filtered_angle,
                        confidence=r.confidence,
                        label=r.classifier,
                        algo_name=r.algorithm_used,
                        rssi_left=r.RSSI_left,
                        rssi_right=r.RSSI_right,
                        snr_db=r.SNR,
                        phase_diff_rad=r.phase_difference,
                        phase_var=r.phase_variance,
                        correlation=r.correlation,
                        quality_score=r.quality_score,
                        spectrum=spectrum,
                        spectrum_label=spec_label,
                        target_detected=True,
                    )
            else:
                # No recent detection
                sys.stdout.write("\r" + " " * 120 + "\r")
                sys.stdout.flush()
                last_printed_angle = None
                if last_result is not None:
                    engine.reset_tracker()
                    last_result = None
                if use_plot:
                    viz.clear()

            time.sleep(0.02)

    except KeyboardInterrupt:
        print("\n\nStopped by user.")
    finally:
        stop_streaming(streamer)
        print("USRP stream stopped.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.list_devices:
        list_devices()
        return

    try:
        run(args)
    except SystemExit:
        raise
    except Exception:
        print("\nUnexpected error:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
