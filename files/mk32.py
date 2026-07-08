#!/usr/bin/env python3
"""
match_rc_signature.py

Compares a captured RF signal against known RC-controller signature
templates (DJI, FlySky, MK15, MK32, Boxer) and reports which protocol
it best matches, using template correlation (no ML training required).

This is a companion to detect24_classify.py: that script uses a trained
sklearn model (model.pkl); this one instead does direct spectrogram
matching against multi_signatures.npy. Use whichever fits your workflow -
or run both and compare results.

Requires: numpy, scipy   (uhd is only needed for --live mode)

USAGE
-----
Live capture from a USRP B210:
    python match_rc_signature.py --live --duration 0.5

Offline test against a previously saved IQ capture (a .npy file of
complex64/complex128 IQ samples):
    python match_rc_signature.py --iq-file capture.npy --sample-rate 20e6

Both modes need multi_signatures.npy in the same folder (or point to it
with --signatures).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import zoom

SIGNATURES_PATH = "multi_signatures.npy"
TARGET_SHAPE = (224, 224)  # matches the per-protocol template resolution
SPECTROGRAM_NPERSEG = 512
SPECTROGRAM_NOVERLAP = 256
KNOWN_LABELS = {
    "boxersig": "BOXER",
    "boxer_signature": "BOXER",
    "boxer": "BOXER",
    "dji_signature": "DJI",
    "dji": "DJI",
    "flysky_signature": "FLYSKY",
    "flysky": "FLYSKY",
    "mk15_signature": "MK15",
    "mk15": "MK15",
    "mk32_signature": "MK32",
    "mk32": "MK32",
}


# =============================================================================
# LOADING & STANDARDIZING THE REFERENCE TEMPLATES
# =============================================================================

def load_signatures(path=SIGNATURES_PATH, target_shape=TARGET_SHAPE):
    """Load multi_signatures.npy and resize/renormalize every entry to a
    common shape so they can all be compared on equal footing.
    (DJI ships at a different resolution than the other four templates.)
    """
    raw = np.load(path, allow_pickle=True).item()
    signatures = {}
    for name, arr in raw.items():
        arr = np.asarray(arr, dtype=np.float32)
        if arr.shape != target_shape:
            zoom_y = target_shape[0] / arr.shape[0]
            zoom_x = target_shape[1] / arr.shape[1]
            arr = zoom(arr, (zoom_y, zoom_x), order=1)
        # Re-standardize after resizing so magnitudes stay comparable
        # across templates that were originally normalized differently.
        arr = (arr - arr.mean()) / (arr.std() + 1e-8)
        signatures[name] = arr.astype(np.float32)
    return signatures


def standardize_template(arr, target_shape=TARGET_SHAPE):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D template, got shape {arr.shape}")
    if arr.shape != target_shape:
        zoom_y = target_shape[0] / arr.shape[0]
        zoom_x = target_shape[1] / arr.shape[1]
        arr = zoom(arr, (zoom_y, zoom_x), order=1)
    arr = (arr - arr.mean()) / (arr.std() + 1e-8)
    return arr.astype(np.float32)


def label_from_filename(path):
    stem = path.stem.lower()
    return KNOWN_LABELS.get(stem, path.stem.upper())


def load_all_reference_signatures(reference_path=SIGNATURES_PATH, target_shape=TARGET_SHAPE):
    """Load every template-like .npy file in the reference folder.

    - multi_signatures.npy is expanded into its per-RC entries
    - standalone .npy files are mapped from filename to RC name
    - duplicates are kept by source so we can compare everything and then
      report the best RC label
    """
    reference_path = Path(reference_path)
    reference_dir = reference_path if reference_path.is_dir() else reference_path.parent
    if not str(reference_dir):
        reference_dir = Path(".")

    templates = []
    for npy_path in sorted(reference_dir.glob("*.npy")):
        try:
            loaded = np.load(npy_path, allow_pickle=True)
        except Exception as exc:
            print(f"[warning] skipping {npy_path.name}: {exc}")
            continue

        if loaded.shape == () and loaded.dtype == object:
            try:
                obj = loaded.item()
            except Exception as exc:
                print(f"[warning] skipping {npy_path.name}: {exc}")
                continue
            if isinstance(obj, dict):
                for label, template in obj.items():
                    try:
                        templates.append({
                            "label": str(label).upper(),
                            "source": f"{npy_path.name}:{label}",
                            "template": standardize_template(template, target_shape),
                        })
                    except Exception as exc:
                        print(f"[warning] skipping {npy_path.name}:{label}: {exc}")
                continue

        if loaded.ndim != 2:
            print(f"[warning] skipping {npy_path.name}: unsupported shape {loaded.shape}")
            continue

        try:
            templates.append({
                "label": label_from_filename(npy_path),
                "source": npy_path.name,
                "template": standardize_template(loaded, target_shape),
            })
        except Exception as exc:
            print(f"[warning] skipping {npy_path.name}: {exc}")

    return templates


# =============================================================================
# TURNING A RAW IQ CAPTURE INTO A COMPARABLE SIGNATURE
# =============================================================================

def iq_to_signature(iq_samples, sample_rate, target_shape=TARGET_SHAPE):
    """Convert raw complex IQ samples into a normalized spectrogram.

    This mirrors the other detector more closely:
      1. spectrogram magnitude
      2. log (dB) scale
      3. resize to target_shape
      4. z-score normalize
    """
    if len(iq_samples) < 1024:
        raise ValueError(f"expected at least 1024 IQ samples, got {len(iq_samples)}")

    _, _, spec = signal.spectrogram(
        iq_samples,
        fs=sample_rate,
        nperseg=SPECTROGRAM_NPERSEG,
        noverlap=SPECTROGRAM_NOVERLAP,
        scaling="spectrum",
        mode="magnitude",
    )
    spec_db = 20 * np.log10(spec + 1e-12)

    zoom_y = target_shape[0] / spec_db.shape[0]
    zoom_x = target_shape[1] / spec_db.shape[1]
    spec_resized = zoom(spec_db, (zoom_y, zoom_x), order=1)

    spec_norm = (spec_resized - spec_resized.mean()) / (spec_resized.std() + 1e-8)
    return spec_norm.astype(np.float32)


# =============================================================================
# MATCHING
# =============================================================================

def cosine_similarity(a, b):
    a_flat, b_flat = a.flatten(), b.flatten()
    denom = np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-8
    return float(np.dot(a_flat, b_flat) / denom)


def match_signature(live_spec, signatures):
    """Return every protocol ranked by similarity, best first."""
    scores = [(name, cosine_similarity(live_spec, tmpl)) for name, tmpl in signatures.items()]
    scores.sort(key=lambda pair: pair[1], reverse=True)
    return scores


def match_against_all_templates(live_spec, templates):
    """Return every loaded template ranked by similarity, best first.

    Scores are also aggregated by RC label so that the final answer prints
    the best RC name even if multiple files represent the same protocol.
    """
    ranked_templates = []
    for item in templates:
        score = cosine_similarity(live_spec, item["template"])
        ranked_templates.append((item["label"], item["source"], score))

    ranked_templates.sort(key=lambda item: item[2], reverse=True)

    label_scores = {}
    for label, source, score in ranked_templates:
        current = label_scores.get(label)
        if current is None or score > current["score"]:
            label_scores[label] = {"score": score, "source": source}

    ranked_labels = sorted(
        ((label, info["score"], info["source"]) for label, info in label_scores.items()),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked_templates, ranked_labels


def top_k_labels(ranked_labels, top_k=3):
    return ranked_labels[:top_k]


def format_ranked_labels(ranked_labels, top_k=3):
    parts = []
    for label, score, _source in top_k_labels(ranked_labels, top_k=top_k):
        parts.append(f"{label}={score:+.4f}")
    return ", ".join(parts)


def get_label_score(ranked_labels, label_name):
    for label, score, source in ranked_labels:
        if label == label_name:
            return score, source
    return None, None


def print_ranking(scores, min_confidence=0.3):
    print("\nProtocol match ranking (cosine similarity, 1.0 = perfect match):")
    for name, score in scores:
        bar = "#" * int(max(score, 0) * 40)
        print(f"  {name:10s} {score:+.4f}  {bar}")

    best_name, best_score = scores[0]
    if best_score < min_confidence:
        print(f"\n>>> No confident match (best was {best_name} at {best_score:.4f}). "
              f"Signal may not be one of the known protocols, or capture quality is poor.")
    else:
        print(f"\n>>> Matched RC: {best_name}  (score={best_score:.4f})")


def print_template_ranking(ranked_templates, ranked_labels, min_confidence=0.3):
    print("\nTemplate match ranking (all .npy files in the folder):")
    for label, source, score in ranked_templates:
        bar = "#" * int(max(score, 0) * 40)
        print(f"  {label:10s} {score:+.4f}  {bar}  [{source}]")

    print("\nBest RC labels:")
    for label, score, source in top_k_labels(ranked_labels, top_k=3):
        print(f"  {label:10s} {score:+.4f}  [{source}]")

    best_label, best_score, best_source = ranked_labels[0]
    if best_score < min_confidence:
        print(f"\n>>> No confident RC match (best was {best_label} at {best_score:.4f} from {best_source}).")
        return

    similar = [label for label, score, _ in ranked_labels if score >= min_confidence]
    if len(similar) == 1:
        print(f"\n>>> Matched RC: {best_label}  (score={best_score:.4f})")
    else:
        print(f"\n>>> Matched RC: {best_label}  (score={best_score:.4f})")
        print(f"    Similar RCs above threshold: {', '.join(similar)}")


# =============================================================================
# OPTIONAL LIVE CAPTURE (USRP B210) - only imports uhd if --live is used
# =============================================================================

def init_usrp_streamer(center_freq=2.44e9, sample_rate=20e6, gain=30):
    """Open the USRP once and return (usrp, streamer, metadata) so the caller
    can pull many capture windows from a single persistent stream instead of
    reopening the radio every time."""
    import uhd  # imported here so offline (--iq-file) use doesn't need UHD installed

    usrp = uhd.usrp.MultiUSRP("")
    if usrp.get_num_mboards() == 0:
        sys.exit("No USRP found. Check the USB connection and run uhd_find_devices.")

    usrp.set_rx_rate(sample_rate, 0)
    usrp.set_rx_freq(uhd.libpyuhd.types.tune_request(center_freq), 0)
    usrp.set_rx_gain(gain, 0)
    usrp.set_rx_antenna("RX2", 0)

    stream_args = uhd.usrp.StreamArgs("fc64", "sc16")
    stream_args.channels = [0]
    streamer = usrp.get_rx_stream(stream_args)
    metadata = uhd.types.RXMetadata()

    print(f"USRP B210 initialized at {center_freq/1e6:.2f} MHz, {sample_rate/1e6:.1f} Msps.")
    return usrp, streamer, metadata


def start_stream(streamer):
    import uhd
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = True
    streamer.issue_stream_cmd(cmd)
    time.sleep(0.05)


def stop_stream(streamer):
    import uhd
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    streamer.issue_stream_cmd(cmd)
    time.sleep(0.05)


def capture_window(streamer, metadata, num_samples, timeout=5.0):
    """Pull one window of num_samples complex IQ samples off an already
    streaming USRP. Keeps retrying dropped/empty chunks until either the
    window is full or `timeout` wall-clock seconds have elapsed (NOT a
    fixed attempt count - a low attempt cap was the earlier bug: at 20 Msps
    a 0.5s window needs ~2400+ successful 4096-sample reads, so a 200-try
    cap always failed before finishing)."""
    import uhd

    out = np.zeros(num_samples, dtype=np.complex128)
    received = 0
    chunk_size = 16384
    chunk = np.zeros((1, chunk_size), dtype=np.complex128)

    start_time = time.time()
    while received < num_samples:
        if time.time() - start_time > timeout:
            break
        try:
            num_rx = streamer.recv(chunk, metadata)
        except Exception:
            continue
        if num_rx == 0 or metadata.error_code != uhd.types.RXMetadataErrorCode.none:
            continue
        take = min(num_rx, num_samples - received)
        out[received:received + take] = chunk[0][:take]
        received += take

    return out[:received], received


def run_continuous_monitor(streamer, metadata, templates, sample_rate,
                            window_duration=0.5, min_confidence=0.3, total_duration=None,
                            top_k=3):
    """Classify repeated capture windows in a loop, printing a live-updating
    line, until Ctrl+C (or until total_duration seconds have elapsed, if
    given). Returns per-protocol counts/score totals for a final summary."""
    window_samples = int(window_duration * sample_rate)
    frame_count = 0
    match_counts = {}
    score_sums = {}

    mode_label = f"for {total_duration:.1f}s" if total_duration else "(Ctrl+C to stop)"
    print(f"\nLive monitoring {mode_label}...\n")
    start_time = time.time()
    capture_timeout = window_duration * 4 + 2.0  # generous margin over real-time rate

    try:
        while True:
            if total_duration is not None and (time.time() - start_time) >= total_duration:
                break

            samples, received = capture_window(streamer, metadata, window_samples,
                                                 timeout=capture_timeout)
            if received < window_samples // 2:
                print(f"\r[warning] short capture ({received}/{window_samples} samples) - "
                      f"skipping frame, check USB bandwidth/antenna    ", end="", flush=True)
                continue

            frame_count += 1
            live_spec = iq_to_signature(samples, sample_rate)
            ranked_templates, ranked_labels = match_against_all_templates(live_spec, templates)
            best_name, best_score, best_source = ranked_labels[0]
            label = best_name if best_score >= min_confidence else "Uncertain"
            match_counts[label] = match_counts.get(label, 0) + 1
            for name, score, _source in ranked_labels:
                score_sums[name] = score_sums.get(name, 0.0) + score

            flysky_score, flysky_source = get_label_score(ranked_labels, "FLYSKY")
            flysky_text = "FLYSKY=n/a"
            if flysky_score is not None:
                flysky_text = f"FLYSKY={flysky_score:+.4f}"

            top_text = format_ranked_labels(ranked_labels, top_k=top_k)
            print(f"\r[{time.strftime('%H:%M:%S')}] Frame {frame_count:5d} | "
                  f"Best: {label:10s} | Score: {best_score:+.4f} | "
                  f"{flysky_text} | Top: {top_text}   ",
                  end="", flush=True)
    except KeyboardInterrupt:
        print("\n\nStopped by user.")

    print()
    return match_counts, score_sums, frame_count


def print_session_summary(match_counts, score_sums, frame_count, min_confidence=0.3):
    print("=" * 50)
    print("SESSION SUMMARY")
    print("=" * 50)
    print(f"Total frames classified: {frame_count}")

    if frame_count == 0:
        print("No frames were successfully captured/classified.")
        print("=" * 50)
        return

    print("\nPer-frame best-guess breakdown:")
    for label, count in sorted(match_counts.items(), key=lambda kv: kv[1], reverse=True):
        pct = 100.0 * count / frame_count
        print(f"  {label:10s} {count:5d}  ({pct:5.1f}%)")

    print("\nAverage similarity score per protocol (across the whole session):")
    avg_scores = sorted(
        ((name, total / frame_count) for name, total in score_sums.items()),
        key=lambda pair: pair[1], reverse=True,
    )
    for name, avg in avg_scores:
        bar = "#" * int(max(avg, 0) * 40)
        print(f"  {name:10s} {avg:+.4f}  {bar}")

    overall_best, overall_score = avg_scores[0]
    print(f"\n>>> Overall result: {overall_best}  (avg score={overall_score:.4f})")
    if overall_score < min_confidence:
        print("    (Low confidence overall - signal may not match any known template)")
    print("=" * 50)


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Match captured RF signal(s) against known RC-protocol signature templates."
    )
    parser.add_argument("--signatures", default=SIGNATURES_PATH,
                         help="Path to multi_signatures.npy (default: %(default)s)")
    parser.add_argument("--iq-file", help="Load IQ samples from a saved .npy file and "
                                           "classify once, instead of capturing live")
    parser.add_argument("--live", action="store_true", help="Capture live from a USRP B210")
    parser.add_argument("--window", type=float, default=0.5,
                         help="Duration of each classification window in seconds, for --live "
                              "(default: %(default)s)")
    parser.add_argument("--duration", type=float, default=None,
                         help="Optional total capture duration in seconds for --live. "
                              "If omitted, runs continuously until you press Ctrl+C.")
    parser.add_argument("--center-freq", type=float, default=2.44e9,
                         help="Center frequency in Hz for --live (default: %(default)s)")
    parser.add_argument("--sample-rate", type=float, default=20e6,
                         help="Sample rate in Hz - must match --live capture rate, or the "
                              "rate the --iq-file was originally recorded at (default: %(default)s)")
    parser.add_argument("--gain", type=float, default=30, help="RX gain in dB for --live")
    parser.add_argument("--min-confidence", type=float, default=0.3,
                         help="Similarity score below which a match is reported as low-confidence")
    parser.add_argument("--top-k", type=int, default=3,
                         help="How many top RC labels to print in live/offline output (default: %(default)s)")
    args = parser.parse_args()

    if not args.live and not args.iq_file:
        sys.exit("Specify either --live (capture from USRP B210) or --iq-file <path>")

    print("Loading reference signatures...")
    templates = load_all_reference_signatures(args.signatures)
    if not templates:
        sys.exit("No usable .npy reference templates were found.")
    print(f"Loaded {len(templates)} template entries from .npy files.")
    print("Loaded RC labels:", sorted({item["label"] for item in templates}))

    if args.iq_file:
        # --- One-shot offline classification against a saved capture ---
        print(f"Loading IQ samples from {args.iq_file}...")
        iq_samples = np.load(args.iq_file)
        print("Converting capture to a comparable spectrogram signature...")
        live_spec = iq_to_signature(iq_samples, args.sample_rate)
        ranked_templates, ranked_labels = match_against_all_templates(live_spec, templates)
        print_template_ranking(ranked_templates, ranked_labels, min_confidence=args.min_confidence)
        return

    # --- Live mode: open the radio once, classify continuously, summarize on stop ---
    usrp, streamer, metadata = init_usrp_streamer(
        center_freq=args.center_freq, sample_rate=args.sample_rate, gain=args.gain
    )
    start_stream(streamer)

    match_counts, score_sums, frame_count = run_continuous_monitor(
        streamer, metadata, templates, args.sample_rate,
        window_duration=args.window, min_confidence=args.min_confidence,
        total_duration=args.duration, top_k=args.top_k,
    )

    stop_stream(streamer)
    print("USRP hardware released cleanly.\n")

    print_session_summary(match_counts, score_sums, frame_count, min_confidence=args.min_confidence)


if __name__ == "__main__":
    main()
