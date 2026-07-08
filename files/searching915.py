#!/usr/bin/env python3
"""
detect915_telemetry.py
USRP B210 915 MHz Telemetry Burst Detector (Python/UHD port of detect433_telemetry.m)
 
Requires: numpy, scipy, uhd (UHD Python bindings)
"""
 
import sys
import time
import numpy as np
from scipy.signal import welch, find_peaks
 
if np.__version__.startswith('2.'):
    print("❌ NumPy 2.x detected! Please downgrade:")
    print("   pip install 'numpy<2.0'")
    sys.exit(1)
 
import uhd
 
# --- Configuration ---
CENTER_FREQ = 915.0e6       # Center frequency (Hz) - US 902-928 MHz ISM band
SAMPLE_RATE = 4e6           # 4 MHz bandwidth
GAIN = 20                   # dB
FRAME_LENGTH = 4096         # samples per capture, good balance for burst detection
CAPTURE_DURATION = 15       # total monitoring time (seconds)
CHANNEL = 0
 
# Welch PSD params (matches pwelch(rxData, hamming(256), 128, 512, SampleRate))
NPERSEG = 256
NOVERLAP = 128
NFFT = 512
 
 
def init_usrp():
    """Initialize USRP B210 receiver"""
    try:
        usrp = uhd.usrp.MultiUSRP("")
        if usrp.get_num_mboards() == 0:
            raise RuntimeError("No USRP found")
 
        usrp.set_rx_rate(SAMPLE_RATE, CHANNEL)
        usrp.set_rx_freq(uhd.libpyuhd.types.tune_request(CENTER_FREQ), CHANNEL)
        usrp.set_rx_gain(GAIN, CHANNEL)
        usrp.set_rx_antenna('RX2', CHANNEL)
 
        print(f"USRP B210 initialized successfully at {CENTER_FREQ/1e6:.2f} MHz.")
        return usrp
    except Exception as e:
        print("Hardware Connection Failed!")
        print("1. Check your USB 3.0 cable connection.")
        print("2. Run `uhd_find_devices` to see if UHD detects your USRP.")
        print(f"Original Error: {e}")
        sys.exit(1)
 
 
def make_streamer(usrp):
    stream_args = uhd.usrp.StreamArgs("fc64", "sc16")  # double/complex128 to mirror MATLAB 'double'
    stream_args.channels = [CHANNEL]
    streamer = usrp.get_rx_stream(stream_args)
    return streamer
 
 
def start_stream(streamer):
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = True
    streamer.issue_stream_cmd(cmd)
    time.sleep(0.05)
 
 
def stop_stream(streamer):
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    streamer.issue_stream_cmd(cmd)
    time.sleep(0.05)
 
 
def capture_frame(streamer, metadata, frame_length=FRAME_LENGTH, retries=20):
    """Capture one frame of frame_length samples, skipping overflowed chunks.
    Returns (samples, num_received)."""
    out = np.zeros(frame_length, dtype=np.complex128)
    received = 0
    buf = np.zeros((1, frame_length), dtype=np.complex128)
 
    attempt = 0
    while received < frame_length and attempt < retries:
        attempt += 1
        try:
            num_rx = streamer.recv(buf, metadata)
        except Exception:
            continue
 
        if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
            # overflow/late/timeout - discard this chunk, don't fabricate data
            continue
 
        if num_rx == 0:
            continue
 
        chunk = min(num_rx, frame_length - received)
        out[received:received + chunk] = buf[0][:chunk]
        received += chunk
 
    return out[:received], received
 
 
def welch_psd(x, fs):
    """Equivalent of pwelch(x, hamming(256), 128, 512, fs) -> two-sided, centered."""
    f, pxx = welch(
        x,
        fs=fs,
        window='hamming',
        nperseg=NPERSEG,
        noverlap=NOVERLAP,
        nfft=NFFT,
        return_onesided=False,
        scaling='density',
    )
    # shift so frequency axis runs -fs/2 .. fs/2, matching MATLAB's f - fs/2 remap
    f = np.fft.fftshift(f)
    pxx = np.fft.fftshift(pxx)
    return f, pxx
 
 
def calibrate_noise_floor(usrp, streamer, metadata, num_frames=20):
    print("Calibrating background noise... Keep telemetry transmitter off for a moment.")
    noise_floor_db = []
 
    for _ in range(num_frames):
        samples, received = capture_frame(streamer, metadata)
        if received < NPERSEG:
            continue
        _, pxx = welch_psd(samples, SAMPLE_RATE)
        pxx_db = 10 * np.log10(pxx + np.finfo(float).eps)
        noise_floor_db.append(np.mean(pxx_db))
 
    if not noise_floor_db:
        print("⚠️ Could not collect calibration samples - check antenna/connection")
        return -100.0, -90.0
 
    noise_floor = float(np.mean(noise_floor_db))
    threshold = noise_floor + 10  # 10 dB above noise floor, matching MATLAB script
 
    print(f"Noise floor: {noise_floor:.2f} dBm/Hz")
    print(f"Detection threshold: {threshold:.2f} dBm/Hz")
    return noise_floor, threshold
 
 
def run_monitor(streamer, metadata, threshold_db, duration=None):
    """Core monitoring loop. If duration is None, runs live until Ctrl+C."""
    detected_freqs = []
    detected_powers = []
    frame_count = 0
    dropped_frames = 0
 
    start_time = time.time()
    mode_label = f"for {duration:.1f} seconds" if duration else "LIVE (Ctrl+C to stop)"
    print(f"Listening for 915 MHz telemetry bursts {mode_label}...\n")
 
    try:
        while True:
            if duration is not None and (time.time() - start_time) >= duration:
                break
 
            samples, received = capture_frame(streamer, metadata)
 
            if received < NPERSEG:
                dropped_frames += 1
                print("⚠️ SDR stream lag: frame dropped or incomplete.")
                continue
 
            frame_count += 1
 
            f, pxx = welch_psd(samples, SAMPLE_RATE)
            pxx_db = 10 * np.log10(pxx + np.finfo(float).eps)
            f_abs = f + CENTER_FREQ
 
            peak_idx, props = find_peaks(
                pxx_db,
                height=threshold_db,
                prominence=5,
                distance=10,
            )
 
            burst_this_frame = False
            for idx in peak_idx:
                freq_detected = f_abs[idx]
                power_detected = pxx_db[idx]
 
                if abs(freq_detected - CENTER_FREQ) < 500e3:
                    burst_this_frame = True
                    print(f"[ALERT] Telemetry Burst: {freq_detected/1e6:.6f} MHz "
                          f"(Power: {power_detected:.2f} dBm/Hz, Frame: {frame_count})")
                    detected_freqs.append(freq_detected)
                    detected_powers.append(power_detected)
 
            if duration is not None:
                if frame_count % 100 == 0:
                    status = "DETECTED" if detected_freqs else "monitoring, no signal yet"
                    print(f"Frame {frame_count}, Elapsed {time.time()-start_time:.1f}s - status: {status}")
            else:
                # Live mode: constant single-line status so you can watch it in real time
                status = "🔴 BURST" if burst_this_frame else "⚪ quiet"
                print(f"\r[{time.strftime('%H:%M:%S')}] Frame {frame_count:6d} | {status} | "
                      f"Bursts so far: {len(detected_freqs)}   ", end="", flush=True)
 
    except KeyboardInterrupt:
        print("\nStopped by user.")
 
    if duration is None:
        print()  # newline after the live status line
 
    return detected_freqs, detected_powers, frame_count, dropped_frames
 
 
def print_summary(detected_freqs, detected_powers, frame_count, dropped_frames, threshold_db):
    print("\n" + "=" * 40)
    print("--- Session Summary ---")
    print(f"Total frames processed: {frame_count}")
    if dropped_frames:
        print(f"Frames dropped/incomplete: {dropped_frames}")
 
    if not detected_freqs:
        print(f"❌ No telemetry bursts detected above {threshold_db:.2f} dBm/Hz threshold.")
        print("Possible issues:")
        print("  1. Telemetry transmitter is not active")
        print("  2. Antenna connection is loose")
        print("  3. Frequency offset (try adjusting CENTER_FREQ)")
        print(f"  4. Gain setting is too low (currently {GAIN} dB)")
        print()
        print("RESULT: NOT DETECTED")
    else:
        detected_freqs = np.array(detected_freqs)
        detected_powers = np.array(detected_powers)
 
        avg_freq = np.mean(detected_freqs)
        freq_spread = np.max(detected_freqs) - np.min(detected_freqs)
        avg_power = np.mean(detected_powers)
 
        print(f"✅ Successfully detected {len(detected_freqs)} bursts!")
        print(f"Center frequency: {avg_freq/1e6:.6f} MHz")
        print(f"Frequency spread: {freq_spread/1e3:.2f} kHz")
        print(f"Average power: {avg_power:.2f} dBm/Hz")
        print(f"Peak power: {np.max(detected_powers):.2f} dBm/Hz")
 
        offset = avg_freq - CENTER_FREQ
        if abs(offset) > 10e3:
            print(f"⚠️  Frequency offset detected: {offset/1e3:.2f} kHz")
            print("   Try adjusting CENTER_FREQ to compensate")
 
        print()
        print("RESULT: DETECTED")
 
    print("=" * 40)
 
 
def main():
    print("=" * 60)
    print("USRP B210 915 MHz Telemetry Burst Detector")
    print("=" * 60)
 
    usrp = init_usrp()
    streamer = make_streamer(usrp)
    metadata = uhd.types.RXMetadata()
 
    start_stream(streamer)
 
    noise_floor_db, threshold_db = calibrate_noise_floor(usrp, streamer, metadata)
 
    print("\nOPTIONS:")
    print(f"  1. Timed capture ({CAPTURE_DURATION:.0f} seconds, then summary)")
    print("  2. Live monitoring (runs until you press Ctrl+C)")
    choice = input("\nSelect option (1-2): ").strip()
 
    duration = None if choice == '2' else CAPTURE_DURATION
 
    detected_freqs, detected_powers, frame_count, dropped_frames = run_monitor(
        streamer, metadata, threshold_db, duration=duration
    )
 
    print_summary(detected_freqs, detected_powers, frame_count, dropped_frames, threshold_db)
 
    # --- Cleanup ---
    stop_stream(streamer)
    print("USRP hardware released cleanly.")
 
 
if __name__ == "__main__":
    main()