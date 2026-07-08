#!/usr/bin/env python3
"""
doa_amplitude_switch.py
========================
Amplitude-comparison Direction-of-Arrival (DOA) for RC/UAV-controller
signals, using ONE USRP RX channel fed through an SP6T RF switch that
sequentially selects one of six directional antennas (RF1..RF6),
arranged around a full 360 degree ring.

For each antenna in turn:
  1. Command the switch (via Arduino over serial) to connect that
     antenna to the USRP.
  2. Wait for the switch to settle.
  3. Capture a block of IQ samples.
  4. Classify the block (only "UAV_Controller" counts - everything
     else, including WiFi/Bluetooth/noise/plain UAV body signal, is
     ignored).
  5. If accepted, record that antenna's RSSI.

After a full sweep of all 6 antennas, the antennas that saw an
accepted RC detection are combined into a single bearing using a
power-weighted circular mean, so the displayed angle can land between
two antenna sectors rather than snapping to one of only 6 directions.

Requires: pyserial (`pip install pyserial`), plus the same UHD /
matplotlib / RF_Classifier stack as the original doa_drone_tracker.py.
"""

import argparse
import os
import sys
import time
import traceback
from collections import Counter
import numpy as np

# ---------------------------------------------------------------------------
# Environment sanitisation (to avoid snap-related glibc crashes)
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
    import serial
except ImportError:
    print("ERROR: pyserial not found. Install: pip install pyserial")
    sys.exit(1)

try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    PLOTTING_AVAILABLE = True
except Exception:
    PLOTTING_AVAILABLE = False

import utils
from feature_extractor import extract_features

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DRONE_CLASSES = {"UAV_Controller"}   # Only the RC signal counts - WiFi/BT/UAV-body/noise ignored
TIMEOUT_CLEAR = 2.0                  # seconds without detection before clearing display
SMOOTH_ALPHA = 0.7                   # smoothing factor (0..1) applied to the bearing UNIT VECTOR
MIN_ANGLE_CHANGE = 1.0               # degrees; deadband to ignore jitter
N_ANTENNAS = 6

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Amplitude-comparison DOA using a switched 6-antenna SP6T array"
    )
    p.add_argument("--freq", type=float, default=2.44e9, help="Center frequency (Hz)")
    p.add_argument("--rate", type=float, default=20e6, help="Sample rate (Hz)")
    p.add_argument("--gain", type=float, default=40.0, help="RX gain in dB")
    p.add_argument("--bandwidth", type=float, default=None, help="Analog bandwidth (Hz, default = rate)")
    p.add_argument("--nsamps", type=int, default=100000, help="Samples captured per antenna, per sweep")
    p.add_argument("--channel", type=int, default=0, help="USRP RX channel to use (default 0)")
    p.add_argument("--antenna", type=str, default="RX2", help="USRP antenna port name")
    p.add_argument("--args", type=str, default="", help="Extra USRP device args")
    p.add_argument("--no-plot", action="store_true", help="Disable live plot")
    p.add_argument("--min-confidence", type=float, default=0.7,
                   help="Minimum classifier confidence to accept a detection (default 0.7)")
    p.add_argument("--classify-samps", type=int, default=None,
                   help="Samples used for classification (default = --nsamps)")
    p.add_argument("--model-path", type=str, default=utils.MODEL_PATH,
                   help="Path to trained model bundle")

    # Switch / serial
    p.add_argument("--serial-port", type=str, default=None,
                   help="Serial port the Arduino switch controller is on, e.g. /dev/ttyACM0 or COM5. "
                        "Not required if --no-switch is set.")
    p.add_argument("--baud", type=int, default=9600, help="Serial baud rate (default 9600)")
    p.add_argument("--settle-ms", type=float, default=5.0,
                   help="Extra settle time (ms) after switch ack before capturing (default 5)")
    p.add_argument("--no-switch", action="store_true",
                   help="Test mode: skip the antenna switch entirely and just capture/classify "
                        "continuously on whatever is plugged directly into the USRP RX port. "
                        "No bearing is computed in this mode (single fixed antenna) - use it to "
                        "verify the USRP + classifier + display pipeline before wiring up the switch.")
    p.add_argument("--manual-switch", action="store_true",
                   help="Get a bearing WITHOUT the Arduino: prompts you to connect each antenna "
                        "by hand (one at a time) and press Enter, captures/classifies it, then "
                        "after all 6 computes and shows the bearing. Slower than automated "
                        "switching but works right now with just the SP6T switch/antennas.")

    # Array geometry: which compass/relative angle each antenna (RF1..RF6) points at.
    p.add_argument("--antenna-angles", type=str, default="0,60,120,180,240,300",
                   help="Comma-separated bearing (deg, 0=forward, clockwise) each antenna "
                        "RF1..RF6 points at, in order. Default assumes a symmetric hex ring.")

    p.add_argument("--list-devices", action="store_true", help="List connected USRP devices and exit")

    return p.parse_args()

# ---------------------------------------------------------------------------
# Antenna switch (Arduino over serial)
# ---------------------------------------------------------------------------
class AntennaSwitch:
    """Talks to the Arduino sketch (sp6t_switch_controller.ino). Sends a
    single ASCII digit '1'..'6' to select an antenna and waits for the
    Arduino to echo the same byte back as an acknowledgment before
    returning, so the caller knows it's safe to capture."""

    def __init__(self, port, baud=9600, settle_s=0.005, ack_timeout=1.0):
        self.ser = serial.Serial(port, baud, timeout=ack_timeout)
        time.sleep(2.0)  # allow Arduino's auto-reset-on-connect to finish booting
        self.ser.reset_input_buffer()
        self.settle_s = settle_s

    def select(self, antenna_index):
        if not (1 <= antenna_index <= N_ANTENNAS):
            raise ValueError(f"antenna_index must be 1..{N_ANTENNAS}, got {antenna_index}")
        cmd = str(antenna_index).encode("ascii")
        self.ser.write(cmd)
        self.ser.flush()
        ack = self.ser.read(1)
        if ack != cmd:
            raise RuntimeError(
                f"Switch did not acknowledge antenna {antenna_index} "
                f"(got {ack!r}); check wiring/serial port."
            )
        if self.settle_s > 0:
            time.sleep(self.settle_s)

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass

# ---------------------------------------------------------------------------
# USRP helpers (single RX channel)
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
    ch = args.channel
    bw = args.bandwidth if args.bandwidth else args.rate
    try:
        usrp.set_clock_source("internal")
        usrp.set_time_source("internal")
        usrp.set_rx_rate(args.rate, ch)
        usrp.set_rx_freq(uhd.types.TuneRequest(args.freq), ch)
        usrp.set_rx_gain(args.gain, ch)
        usrp.set_rx_bandwidth(bw, ch)
        usrp.set_rx_antenna(args.antenna, ch)
    except RuntimeError as e:
        print(f"USRP config error: {e}")
        sys.exit(1)
    print(f"USRP: {usrp.get_rx_freq(ch)/1e6:.3f} MHz, {usrp.get_rx_rate(ch)/1e6:.3f} Msps, channel {ch}")
    return usrp

def make_streamer(usrp, channel):
    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    st_args.channels = [channel]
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

def capture_block_single(rx_streamer, nsamps):
    """Capture nsamps of IQ from a single-channel streamer."""
    metadata = uhd.types.RXMetadata()
    buf = np.zeros((1, nsamps), dtype=np.complex64)
    recv_buf = np.zeros((1, rx_streamer.get_max_num_samps()), dtype=np.complex64)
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
        buf[0, received:received+take] = recv_buf[0, :take]
        received += take
    return buf[0]

# ---------------------------------------------------------------------------
# Classification helper (same as original tracker)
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
            return None, None
        return label, confidence
    else:
        pred_idx = model.predict(features)[0]
        label = le.inverse_transform([pred_idx])[0]
        return label, None

def compute_rssi_db(iq_samples):
    power = np.mean(np.abs(iq_samples) ** 2)
    return 10.0 * np.log10(power + 1e-20)

# ---------------------------------------------------------------------------
# Bearing combination: power-weighted circular mean over detected antennas
# ---------------------------------------------------------------------------
def combine_bearing(hit_angles_deg, hit_rssi_db):
    """Given the antenna angles (deg) and RSSI (dB) of antennas that saw an
    accepted RC detection this sweep, return a single interpolated bearing
    (deg, 0..360) plus a 0..1 'sharpness' figure (1.0 = all energy from one
    antenna / very directional read, lower = spread across antennas /
    less certain)."""
    # Convert dB to linear power for weighting so the strongest antenna
    # dominates the weighted average, same idea as an RSSI-weighted centroid.
    ref = max(hit_rssi_db)
    weights = np.array([10 ** ((r - ref) / 10.0) for r in hit_rssi_db])
    angles_rad = np.radians(hit_angles_deg)
    vec = np.sum(weights * np.exp(1j * angles_rad))
    bearing = np.degrees(np.angle(vec)) % 360.0
    sharpness = float(np.abs(vec) / np.sum(weights))  # 1.0 if concentrated, lower if spread out
    return bearing, sharpness

def circular_smooth(prev_vec, new_angle_deg, alpha):
    """Low-pass filter a bearing as a unit vector on the circle, so
    wraparound (e.g. 359 deg <-> 1 deg) doesn't cause a discontinuity."""
    new_vec = np.exp(1j * np.radians(new_angle_deg))
    if prev_vec is None:
        return new_vec
    blended = alpha * prev_vec + (1 - alpha) * new_vec
    if np.abs(blended) < 1e-9:
        return new_vec
    return blended / np.abs(blended)

def angular_diff(a_deg, b_deg):
    """Smallest signed difference a-b, wrapped to [-180, 180]."""
    d = (a_deg - b_deg + 180.0) % 360.0 - 180.0
    return d

# ---------------------------------------------------------------------------
# Full-circle radar gauge
# ---------------------------------------------------------------------------
def setup_radar_gauge(fig, ax, antenna_angles_deg):
    """Full 360 degree gauge (unlike the 2-antenna interferometer version,
    a 6-antenna ring covers the whole circle, so no half-circle limiting
    is applied here)."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, 1)

    tick_angles = np.arange(0, 360, 30)
    ax.set_xticks(np.radians(tick_angles))
    ax.set_xticklabels([])   # hide default labels, we draw our own below
    ax.xaxis.grid(False)     # avoid mismatched default spokes (same fix as before)

    for a in tick_angles:
        rad = np.radians(a)
        x = 1.1 * np.sin(rad)
        y = 1.1 * np.cos(rad)
        ax.text(x, y, f"{a}°", ha='center', va='center', fontsize=9, weight='bold')

    # Mark each physical antenna's boresight direction with a small tick,
    # so the sector layout is visible on the gauge.
    for a in antenna_angles_deg:
        rad = np.radians(a)
        ax.plot([rad, rad], [0.97, 1.0], color='dimgray', linewidth=2, transform=ax.transData)

    needle, = ax.plot([0, 0], [0, 0], color='red', linewidth=3, solid_capstyle='round')
    needle.set_visible(False)
    ax.plot(0, 0, 'ko', markersize=6)

    info_text = ax.text(0, 0.3, "", ha='center', va='center', fontsize=14, weight='bold',
                        transform=ax.transData)

    lobe_ref = [None]
    return needle, info_text, lobe_ref

def update_lobe(ax, lobe_ref, center_angle_deg, sharpness=1.0,
                 color='royalblue', alpha=0.65, r_max=0.95):
    if lobe_ref[0] is not None:
        lobe_ref[0].remove()
        lobe_ref[0] = None
    sharpness = float(np.clip(sharpness, 0.0, 1.0))
    half_width = 12.0 + 28.0 * (1.0 - sharpness)
    theta_deg = np.linspace(center_angle_deg - half_width, center_angle_deg + half_width, 80)
    rel = np.clip((theta_deg - center_angle_deg) / half_width, -1.0, 1.0)
    r = r_max * np.cos(rel * (np.pi / 2)) ** 2
    theta_rad = np.radians(theta_deg)
    theta_closed = np.concatenate(([theta_rad[0]], theta_rad, [theta_rad[-1]]))
    r_closed = np.concatenate(([0.0], r, [0.0]))
    lobe_ref[0] = ax.fill(theta_closed, r_closed, color=color, alpha=alpha, linewidth=0)[0]

def hide_lobe(lobe_ref):
    if lobe_ref[0] is not None:
        lobe_ref[0].remove()
        lobe_ref[0] = None

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(args):
    antenna_angles = [float(x) for x in args.antenna_angles.split(",")]
    if len(antenna_angles) != N_ANTENNAS:
        print(f"ERROR: --antenna-angles must list exactly {N_ANTENNAS} values, "
              f"got {len(antenna_angles)}")
        sys.exit(1)

    if args.no_switch and args.manual_switch:
        print("ERROR: --no-switch and --manual-switch are mutually exclusive.")
        sys.exit(1)

    if not args.no_switch and not args.manual_switch and not args.serial_port:
        print("ERROR: --serial-port is required unless you pass --no-switch or --manual-switch.")
        sys.exit(1)

    try:
        bundle = utils.load_model(args.model_path)
        print(f"Loaded model from {args.model_path}")
        print(f"Classes: {bundle['label_encoder'].classes_}")
    except Exception as e:
        print(f"Failed to load model: {e}")
        sys.exit(1)

    switch = None
    if args.no_switch:
        print("Running in --no-switch TEST MODE: no antenna switching, no bearing output. "
              "Capturing/classifying continuously on the fixed antenna wired to the USRP now.")
    elif args.manual_switch:
        print("Running in --manual-switch MODE: you'll be prompted to connect each antenna "
              "by hand. No Arduino required.")
    else:
        print(f"Connecting to antenna switch on {args.serial_port} @ {args.baud} baud...")
        switch = AntennaSwitch(args.serial_port, args.baud, settle_s=args.settle_ms / 1000.0)
        print("Switch connected.")

    usrp = setup_usrp(args)
    rx_streamer = make_streamer(usrp, args.channel)

    use_plot = (not args.no_plot) and PLOTTING_AVAILABLE and not args.no_switch
    fig = ax = needle = info_text = lobe_ref = None
    if use_plot:
        try:
            plt.ion()
            fig = plt.figure(figsize=(7, 7))
            ax = fig.add_subplot(111, projection="polar")
            needle, info_text, lobe_ref = setup_radar_gauge(fig, ax, antenna_angles)
            fig.canvas.draw_idle()
        except Exception as e:
            print(f"Plot error: {e}, continuing without plot")
            use_plot = False

    start_continuous_streaming(usrp, rx_streamer)
    class_samps = args.classify_samps if args.classify_samps is not None else args.nsamps

    if args.no_switch:
        # ---- Simple test-mode loop: no switch, no bearing, just verify
        # the USRP + classifier chain is alive on whatever antenna is
        # plugged straight into the RX port right now. ----
        print("\nCapturing continuously on the fixed antenna. Press Ctrl+C to stop.\n")
        try:
            while True:
                iq = capture_block_single(rx_streamer, args.nsamps)
                if len(iq) >= class_samps:
                    iq_class = iq[:class_samps]
                else:
                    iq_class = np.pad(iq, (0, class_samps - len(iq)))
                label, conf = classify_signal(iq_class, bundle, args.rate, args.min_confidence)
                rssi = compute_rssi_db(iq)
                if label is not None and label in DRONE_CLASSES:
                    msg = f"RC DETECTED   Conf: {conf:.2f}  RSSI: {rssi:6.1f} dB"
                else:
                    shown_label = label if label is not None else "(below confidence)"
                    msg = f"no RC         Class: {str(shown_label):16s}  RSSI: {rssi:6.1f} dB"
                sys.stdout.write("\r" + msg.ljust(90))
                sys.stdout.flush()
        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            stop_continuous_streaming(rx_streamer)
            print("USRP stream stopped.")
        return

    if args.manual_switch:
        # ---- Manual-switch mode: you move the antenna connection by
        # hand (or manually set the SP6T's A/B/C lines with jumpers),
        # confirm with Enter, and this captures/classifies that antenna.
        # After all 6, a bearing is computed exactly like the automated
        # sweep does - just paced by you instead of the Arduino. ----
        print("\nManual antenna sweep. For each antenna: connect it to the USRP "
              "(or set the switch's A/B/C lines to select it), then press Enter.\n"
              "Press Ctrl+C at any point to stop.\n")
        try:
            while True:
                hit_angles = []
                hit_rssi = []
                hit_confs = []
                sweep_summary = []

                for i in range(N_ANTENNAS):
                    antenna_index = i + 1
                    input(f"  -> Connect ANTENNA {antenna_index} (RF{antenna_index}, "
                          f"boresight {antenna_angles[i]:.0f}°), then press Enter...")
                    iq = capture_block_single(rx_streamer, args.nsamps)
                    if len(iq) >= class_samps:
                        iq_class = iq[:class_samps]
                    else:
                        iq_class = np.pad(iq, (0, class_samps - len(iq)))
                    label, conf = classify_signal(iq_class, bundle, args.rate, args.min_confidence)
                    rssi = compute_rssi_db(iq)

                    if label is not None and label in DRONE_CLASSES:
                        hit_angles.append(antenna_angles[i])
                        hit_rssi.append(rssi)
                        hit_confs.append(conf if conf is not None else 0.0)
                        sweep_summary.append(f"RF{antenna_index}: HIT  conf={conf:.2f}  rssi={rssi:.1f}dB")
                    else:
                        shown_label = label if label is not None else "(below confidence)"
                        sweep_summary.append(f"RF{antenna_index}: --   class={shown_label}  rssi={rssi:.1f}dB")

                print("\n  Sweep results:")
                for line in sweep_summary:
                    print(f"    {line}")

                if hit_angles:
                    bearing, sharpness = combine_bearing(hit_angles, hit_rssi)
                    avg_conf = float(np.mean(hit_confs))
                    print(f"\n  >>> RC BEARING: {bearing:.1f}°  "
                          f"(confidence {avg_conf:.2f}, sharpness {sharpness:.2f}, "
                          f"{len(hit_angles)}/{N_ANTENNAS} antennas hit)\n")
                    if use_plot and needle is not None:
                        rad_angle = np.radians(bearing)
                        needle.set_data([0, 0.95 * np.sin(rad_angle)], [0, 0.95 * np.cos(rad_angle)])
                        needle.set_visible(True)
                        update_lobe(ax, lobe_ref, bearing, sharpness=sharpness)
                        info_text.set_text(f"{bearing:.0f}°\nRC signal")
                        ax.set_title("RC Bearing (manual sweep)")
                        fig.canvas.draw_idle()
                        fig.canvas.flush_events()
                else:
                    print("\n  >>> No RC signal detected on any antenna this sweep.\n")
                    if use_plot and needle is not None:
                        needle.set_visible(False)
                        hide_lobe(lobe_ref)
                        info_text.set_text("No signal")
                        ax.set_title("No RC signal detected")
                        fig.canvas.draw_idle()
                        fig.canvas.flush_events()

                again = input("Press Enter to sweep again, or type 'q' then Enter to quit: ")
                if again.strip().lower() == 'q':
                    break
        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            stop_continuous_streaming(rx_streamer)
            print("USRP stream stopped.")
        return

    print("\nSweeping antennas for RC signal only. Press Ctrl+C to stop.\n")

    smooth_vec = None
    last_displayed = None
    last_detection_time = 0.0
    display_angle = None
    display_conf = 0.0
    display_sharpness = 0.0

    try:
        while True:
            hit_angles = []
            hit_rssi = []
            hit_confs = []

            for i in range(N_ANTENNAS):
                antenna_index = i + 1  # RF1..RF6
                switch.select(antenna_index)
                iq = capture_block_single(rx_streamer, args.nsamps)

                if len(iq) >= class_samps:
                    iq_class = iq[:class_samps]
                else:
                    iq_class = np.pad(iq, (0, class_samps - len(iq)))

                label, conf = classify_signal(iq_class, bundle, args.rate, args.min_confidence)

                if label is not None and label in DRONE_CLASSES:
                    rssi = compute_rssi_db(iq)
                    hit_angles.append(antenna_angles[i])
                    hit_rssi.append(rssi)
                    hit_confs.append(conf if conf is not None else 0.0)

            if hit_angles:
                raw_bearing, sharpness = combine_bearing(hit_angles, hit_rssi)
                avg_conf = float(np.mean(hit_confs))

                smooth_vec = circular_smooth(smooth_vec, raw_bearing, SMOOTH_ALPHA)
                smoothed_bearing = np.degrees(np.angle(smooth_vec)) % 360.0

                if last_displayed is None or abs(angular_diff(smoothed_bearing, last_displayed)) > MIN_ANGLE_CHANGE:
                    last_displayed = smoothed_bearing

                display_angle = last_displayed
                display_conf = avg_conf
                display_sharpness = sharpness
                last_detection_time = time.time()

            now = time.time()
            if display_angle is not None and (now - last_detection_time) < TIMEOUT_CLEAR:
                msg = (f"RC bearing: {display_angle:6.1f}°  "
                       f"Conf: {display_conf:.2f}  Sharpness: {display_sharpness:.2f}  "
                       f"Antennas hit: {len(hit_angles)}/{N_ANTENNAS}")
                sys.stdout.write("\r" + msg.ljust(90))
                sys.stdout.flush()

                if use_plot and needle is not None:
                    rad_angle = np.radians(display_angle)
                    x = [0, 0.95 * np.sin(rad_angle)]
                    y = [0, 0.95 * np.cos(rad_angle)]
                    needle.set_data(x, y)
                    needle.set_visible(True)
                    update_lobe(ax, lobe_ref, display_angle, sharpness=display_sharpness)
                    info_text.set_text(f"{display_angle:.0f}°\nRC signal")
                    ax.set_title("RC Bearing")
                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()
            else:
                sys.stdout.write("\r" + " " * 90 + "\r")
                sys.stdout.flush()
                if use_plot and needle is not None:
                    needle.set_visible(False)
                    hide_lobe(lobe_ref)
                    info_text.set_text("No signal")
                    ax.set_title("No RC signal detected")
                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        stop_continuous_streaming(rx_streamer)
        switch.close()
        print("USRP stream stopped, switch connection closed.")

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