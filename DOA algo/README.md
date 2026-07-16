# DOA Drone Tracker

Direction-of-Arrival (DOA) tracker for drone and RC-controller signals using a single USRP B210 with two phase-coherent receive channels and a modular, adaptive DOA engine.

---

## Hardware

| Component | Detail |
|---|---|
| SDR | USRP B210 (1 unit) |
| RX1 (channel 0) | Left patch antenna |
| RX2 (channel 1) | Right patch antenna |
| Antenna spacing | **6.5 cm** (centre-to-centre) |
| Operating frequency | **2.4 GHz** |
| Wavelength (λ) | 12.5 cm |
| d / λ | 0.52 |
| Unambiguous phase range | ±74.1° |

Both RX channels share the B210's single TCXO reference, making them inherently phase-coherent. No antenna switch, no Arduino, no SP6T switch.

---

## Features

- **7 DOA algorithms** with automatic adaptive selection based on signal quality
- **Kalman filter** for smooth, jitter-free angle tracking
- **ML classifier** rejects WiFi/Bluetooth, triggers DOA only on UAV/UAV_Controller signals
- **Broadside calibration** measures and removes hardware phase offset and RSSI gain mismatch
- **Live radar gauge** with confidence cone, spectrum plot, and metrics panel
- **Full output JSON** per cycle: angle, confidence, SNR, phase difference, correlation, RSSI, and more

---

## DOA Algorithms

Algorithms are selected automatically from most to least accurate based on current SNR and channel coherence. You can also force a specific one with `--force-algo`.

### 1. RSSI Maximum
The simplest fallback. Compares received signal strength on both channels and returns the nominal angle of the stronger side (±45°). Binary left/right only — no interpolation.

- **When selected:** All other methods fail (SNR below all thresholds)
- **Accuracy:** Coarse (binary)

### 2. RSSI Weighted Centroid *(upgraded from original)*
Converts RSSI to linear power, subtracts the noise floor, then computes the power-weighted average of the nominal antenna angles. Includes a minimum-spread check: if both antennas are within 1 dB of each other, the signal is too isotropic to estimate direction and the algorithm returns 0° with zero confidence.

- **When selected:** SNR below Gaussian threshold, low coherence
- **Accuracy:** Coarse (proportional to RSSI difference)

### 3. Gaussian Curve Fit
Runs a Delay-and-Sum beam scan over −90° to +90°, then fits a Gaussian function to the main lobe region of the resulting spectrum using `scipy.optimize.curve_fit`. The fitted mean (μ) refines the coarse DAS peak to sub-grid precision.

```
G(θ) = A · exp(−(θ − μ)² / 2σ²) + B
```

- **When selected:** SNR ≥ −5 dB
- **Accuracy:** Sub-degree (limited by DAS beamwidth at d/λ = 0.52)

### 4. Phase Difference Interferometry
Exploits the B210's phase-coherent dual-channel operation. Computes the circular mean of the per-sample cross-product phasors, then converts phase difference to angle:

```
Δφ = ∠[ x2 · x1* ]   (circular mean over L samples)

θ = arcsin( λ · Δφ / (2π · d) )
```

Includes calibration offset subtraction, ambiguity detection (flags |argument| > 1), and phase variance reporting. At d/λ = 0.52 the unambiguous range is ±74.1°.

- **When selected:** SNR ≥ 0 dB AND coherence ≥ 0.55
- **Accuracy:** Excellent (< 1° error at 20 dB SNR)

### 5. Delay-and-Sum Beamformer
Conventional beamformer. Steers a virtual receive beam across −90° to +90° in 0.5° steps by phase-shifting each channel, then sums. The steering angle with maximum output power is the DOA estimate.

```
P_DAS(θ) = a^H(θ) · R · a(θ) / N²

a(θ) = [1,  exp(j · 2π · d · sin(θ) / λ)]
```

Fully vectorised — one matrix multiply over all 361 scan angles.

- **When selected:** SNR ≥ 3 dB
- **Accuracy:** Good (limited by ~110° −3 dB beamwidth for N=2)

### 6. MVDR (Capon / Minimum Variance Distortionless Response)
Adaptive beamformer. Minimises output power while maintaining unit gain in the look direction, effectively placing nulls towards interference. Produces a sharper pseudo-spectrum than DAS.

```
P_MVDR(θ) = 1 / ( a^H(θ) · R⁻¹ · a(θ) )
```

Diagonal loading is applied before inversion for numerical stability at low SNR.

- **When selected:** SNR ≥ 8 dB AND coherence ≥ 0.55
- **Accuracy:** Better than DAS; sharper nulls

### 7. MUSIC (MUltiple SIgnal Classification)
Eigenstructure method. Decomposes the covariance matrix into signal and noise subspaces. The noise subspace eigenvector is orthogonal to the true steering vector, so the MUSIC spectrum peaks sharply at the true DOA.

```
R = Eₛ Λₛ Eₛ^H + Eₙ Λₙ Eₙ^H       (eigendecomposition)

P_MUSIC(θ) = 1 / |Eₙ^H · a(θ)|²    (noise subspace orthogonality)
```

For 2 elements and 1 source: noise subspace is a single eigenvector (smallest eigenvalue of R). Designed for one drone at a time.

- **When selected:** SNR ≥ 15 dB AND coherence ≥ 0.55
- **Accuracy:** Highest (near-exact at sufficient SNR)

---

## Adaptive Selection Logic

```
SNR ≥ 15 dB  AND  coherence ≥ 0.55  →  MUSIC
SNR ≥  8 dB  AND  coherence ≥ 0.55  →  MVDR
SNR ≥  3 dB                          →  Delay-and-Sum Beamforming
SNR ≥  0 dB  AND  coherence ≥ 0.55  →  Phase Interferometry
SNR ≥ −5 dB                          →  Gaussian Fit
otherwise                             →  RSSI Weighted Centroid
last resort                           →  RSSI Maximum
```

Override with `--force-algo <name>` for testing or fixed-mode operation.

---

## Signal Quality Metrics

Computed every cycle and available in the output JSON:

| Metric | Description |
|---|---|
| `SNR` | 10·log10(signal eigenvalue / noise eigenvalue), dB |
| `correlation` | Normalised cross-correlation magnitude \|E[x1·x2\*]\| / √(P1·P2), range 0–1 |
| `phase_difference` | Circular mean of per-sample Δφ, radians |
| `phase_variance` | Circular variance of Δφ: 0=coherent, 1=random |
| `RSSI_left` | Mean power of left channel, dBFS |
| `RSSI_right` | Mean power of right channel, dBFS |
| `signal_power` | Dominant eigenvalue − noise floor (linear) |
| `noise_floor` | Average of minor eigenvalues (linear) |
| `quality_score` | Composite 0–1: 0.35·SNR + 0.30·phase_stability + 0.20·correlation + 0.15·RSSI_spread |

---

## Output JSON (per cycle)

```json
{
  "timestamp":          1720000000.123,
  "algorithm_used":     "music",
  "raw_angle":          29.995,
  "filtered_angle":     29.998,
  "confidence":         0.918,
  "phase_difference":   0.5236,
  "phase_variance":     0.0041,
  "correlation":        0.990,
  "RSSI_left":         -42.1,
  "RSSI_right":        -41.8,
  "SNR":                23.0,
  "beam_power":         0.0,
  "signal_power":       0.00312,
  "noise_floor":        0.00001,
  "calibration_status": "calibrated",
  "target_detected":    true,
  "classifier":         "UAV",
  "quality_score":      0.847
}
```

---

## Kalman Filter

A constant-velocity Kalman filter smooths the raw per-cycle DOA estimates:

```
State:  x = [θ (deg),  θ̇ (deg/s)]

Process:  x[k+1] = [[1, dt], [0, 1]] · x[k]  +  noise

Observation:  z[k] = θ[k]  +  noise
```

Tunable via:
- `--kalman-process-noise` (default 1.0 deg²/s) — larger = tracks faster motion, noisier output
- `--kalman-measurement-noise` (default 5.0 deg) — larger = smoother output, slower response

The filter resets automatically when a target is lost and reacquired.

---

## Calibration

Calibration removes two systematic hardware errors:
1. **Phase offset** — cable and PCB trace length mismatch between RX1 and RX2
2. **RSSI bias** — gain mismatch between the two LNA/IF chains

### Procedure

1. Place a 2.4 GHz signal source **directly in front of the array** (θ = 0°, broadside).
2. Run:
   ```bash
   python3 doa_drone_tracker.py --calibrate
   ```
3. The tool captures 20 blocks, computes the mean phase offset and RSSI mismatch, and saves to `doa_calibration.json`.

### What gets stored

```json
{
  "phase_offset_rad":       0.0412,
  "rssi_offset_left_db":   -0.34,
  "rssi_offset_right_db":   0.34,
  "iq_phase_imbalance_rad": 0.0,
  "calibration_timestamp":  1720000000.0,
  "num_blocks_used":        20,
  "status":                 "calibrated"
}
```

Calibration is loaded automatically at startup. After 24 hours the status changes to `"stale"` and a warning is printed, but the offsets remain active until a fresh calibration is run.

---

## Project Structure

```
DOA algo/
├── doa_drone_tracker.py          # Main entry point (run this)
├── doa_calibration.json          # Created after --calibrate
├── RF_Classifier/                # Unchanged ML classifier
│   ├── utils.py
│   ├── feature_extractor.py
│   └── models/
└── doa/                          # DOA engine package
    ├── __init__.py               # Public API exports
    ├── config.py                 # ArrayConfig, DOAEngineConfig
    ├── utils.py                  # DOAResult, SignalQuality dataclasses
    ├── engine.py                 # DOAEngine — main orchestrator
    ├── selector.py               # Adaptive algorithm selector
    ├── steering_vectors.py       # Array manifold computation
    ├── covariance.py             # Sample covariance + eigenvalue split
    ├── phase_processing.py       # Phase difference, interferometry math
    ├── confidence.py             # Quality metrics + PSLR confidence
    ├── calibration.py            # CalibrationManager (load/save/apply)
    ├── kalman_tracker.py         # 1-D Kalman angle tracker
    ├── visualization.py          # DOAVisualizer (radar gauge + spectrum)
    └── algorithms/
        ├── __init__.py           # DOAAlgorithm abstract base class
        ├── rssi_max.py           # Algorithm 1: RSSI Maximum
        ├── weighted_centroid.py  # Algorithm 2: RSSI Weighted Centroid
        ├── gaussian_fit.py       # Algorithm 3: Gaussian Curve Fit
        ├── phase_interferometry.py # Algorithm 4: Phase Interferometry
        ├── beamforming.py        # Algorithm 5: Delay-and-Sum
        ├── mvdr.py               # Algorithm 6: MVDR (Capon)
        └── music.py              # Algorithm 7: MUSIC
```

---

## Installation

```bash
# System dependencies
sudo apt install python3-uhd python3-numpy python3-scipy python3-matplotlib

# Optional (for Gaussian fit — usually already present with scipy)
pip3 install scipy
```

---

## Usage

```bash
# Standard operation — adaptive algorithm, live plot
python3 doa_drone_tracker.py

# Custom frequency and gain
python3 doa_drone_tracker.py --freq 2.44e9 --gain 50

# Run broadside calibration (source at θ=0° required)
python3 doa_drone_tracker.py --calibrate

# Force a specific algorithm
python3 doa_drone_tracker.py --force-algo music
python3 doa_drone_tracker.py --force-algo mvdr
python3 doa_drone_tracker.py --force-algo phase_interferometry

# Faster Kalman response (track faster drones)
python3 doa_drone_tracker.py --kalman-process-noise 5.0 --kalman-measurement-noise 2.0

# No plot (headless / SSH)
python3 doa_drone_tracker.py --no-plot

# Debug: show raw classifier output for every block
python3 doa_drone_tracker.py --debug

# List detected USRP devices
python3 doa_drone_tracker.py --list-devices

# Target a specific B210 by serial number
python3 doa_drone_tracker.py --args "serial=XXXXXXXX"
```

### Full argument reference

| Argument | Default | Description |
|---|---|---|
| `--freq` | 2.4e9 | Centre frequency (Hz) |
| `--rate` | 20e6 | Sample rate (Hz) |
| `--gain` | 40.0 | RX gain (dB) |
| `--bandwidth` | = rate | Analogue bandwidth (Hz) |
| `--antenna` | RX2 | Antenna port name |
| `--args` | | Extra UHD device args |
| `--nsamps` | 200000 | Samples per block |
| `--avg` | 3 | Blocks to accumulate per DOA update |
| `--spacing` | 0.065 | Antenna spacing (metres) |
| `--force-algo` | | Override algorithm selection |
| `--kalman-process-noise` | 1.0 | Kalman q (deg²/s) |
| `--kalman-measurement-noise` | 5.0 | Kalman R std (deg) |
| `--calibrate` | | Run broadside calibration and exit |
| `--calibrate-blocks` | 20 | Blocks used during calibration |
| `--calibration-file` | doa_calibration.json | Calibration file path |
| `--no-plot` | | Disable matplotlib display |
| `--min-confidence` | 0.5 | Minimum classifier confidence |
| `--classify-samps` | = nsamps | Samples used for classification |
| `--model-path` | RF_Classifier/... | Path to model bundle |
| `--list-devices` | | List USRPs and exit |
| `--debug` | | Print all classifier outputs |
| `--verbose` | | Enable DOA engine DEBUG logging |

---

## Display

### Console output (per update)
```
  +29.99°  algo=music                   conf=0.92  SNR=+23.0dB  Δφ=+93.62°  coh=0.990  RSSI[L,R]=(-42.1,-41.8)dBFS  class=UAV
```

### Matplotlib window
- **Left panel** — polar radar gauge with needle, confidence cone, angle readout, and algorithm label
- **Top-right** — live metrics: algorithm, confidence, raw/Kalman angle, Δφ, SNR, coherence, quality score, RSSI
- **Bottom-right** — pseudo-spectrum (MUSIC / MVDR / DAS) with DOA marker line

---

## Notes

- The RSSI-based algorithms (RSSI Max, Weighted Centroid) are fallbacks for very weak or incoherent signals. For co-boresighted patch antennas, the RSSI difference between channels is small and these methods give coarse left/right indication only.
- At d/λ = 0.52 (slightly above the half-wavelength criterion), phase-based methods are unambiguous within ±74.1°. Signals beyond this range are clamped and flagged with `ambiguous=True` in the result.
- For best performance, run the broadside calibration before first use and after any physical adjustment of the antenna array.
- The classifier runs on the stronger of the two channels per block and is unchanged from the original implementation.





# DOA Algo — Direction-of-Arrival Drone/RC-Controller Tracker

A complete technical reference for the `DOA algo/` package: a two-channel, phase-coherent
Direction-of-Arrival (DOA) estimation system built around a single USRP B210, with seven
selectable DOA algorithms, adaptive algorithm selection, Kalman-filtered angle tracking,
and an ML signal classifier that gates DOA processing to drone/RC-controller signals only.

This document is written so that someone with no prior DOA background can read it start to
finish and understand both the theory and exactly how this specific codebase implements it.
Every formula, threshold, and default value below was taken directly from the source files in
`DOA algo/` (and the classifier files it imports at the repository root) — nothing here is
invented or extrapolated from a different hardware design.

> **Important note on hardware architecture.** Some DOA literature (and earlier drafts of this
> project) describe a *switched, six-element directional antenna array* (angles such as
> `[-75°, -45°, -15°, +15°, +45°, +75°]`) fed through an RF switch (e.g. an SP6T) and an
> Arduino. **That is not what this code implements.** The current `DOA algo/` package uses a
> **single USRP B210 with two simultaneous, phase-coherent RX channels** feeding two fixed
> patch antennas — no RF switch, no Arduino, no six-way antenna selection. Section 3 explains
> this distinction in detail, because it fundamentally changes which DOA algorithms are even
> possible.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Actual System Architecture](#2-actual-system-architecture)
3. [Hardware Configuration](#3-hardware-configuration)
4. [RF and IQ Fundamentals](#4-rf-and-iq-fundamentals)
5. [RSSI / Power Estimation](#5-rssi--power-estimation)
6. [Noise Floor and SNR](#6-noise-floor-and-snr)
7. [Signal Quality Metrics (Filtering / Smoothing Analogue)](#7-signal-quality-metrics-filtering--smoothing-analogue)
8. [Antenna / Channel RSSI Model](#8-antenna--channel-rssi-model)
9. [All DOA Algorithms](#9-all-doa-algorithms)
10. [Direction Confirmation and Temporal Stability](#10-direction-confirmation-and-temporal-stability)
11. [Signal Classification](#11-signal-classification)
12. [Complete Mathematical Pipeline](#12-complete-mathematical-pipeline)
13. [Worked Numerical Example](#13-worked-numerical-example)
14. [Configuration Parameters](#14-configuration-parameters)
15. [How to Run](#15-how-to-run)
16. [Troubleshooting](#16-troubleshooting)
17. [Indoor / Office Environment Limitations](#17-indoor--office-environment-limitations)
18. [Algorithm Comparison](#18-algorithm-comparison)
19. [Future Improvements](#19-future-improvements)
20. [Documentation Notes and Source Inspection Summary](#20-documentation-notes-and-source-inspection-summary)

---

## 1. Project Overview

### What this system does

`DOA algo/` continuously receives RF energy on two phase-coherent channels of a USRP B210,
decides — using a trained machine-learning classifier — whether the currently received energy
looks like a drone (UAV) or an RC/UAV controller, and if so, estimates the angle (−90° to +90°
from the array's broadside) that the signal is arriving from. The estimate is smoothed over
time with a Kalman filter and displayed on a live polar "radar" gauge together with a
pseudo-spectrum plot and a text panel of signal-quality metrics.

### The RF/SDR problem being solved

An RC controller or a drone's control/telemetry link radiates RF energy from an unknown
location. An operator (e.g. security personnel scanning an area for unauthorized drone
activity) wants to know: *is there such a signal present, and if so, which way should I point
a directional antenna, camera, or personnel to investigate?* This package answers the second
half of that question — direction — once the classifier has answered the first half — *is
this signal drone-related at all?*

### Detection vs. Classification vs. DOA vs. Localization

These four concepts are related but answer different questions, and this codebase only
implements the middle two:

| Question | Term | Implemented here? |
|---|---|---|
| "Is there an RF signal present at all?" | **Detection** | Implicit — the classifier only accepts blocks whose SNR/features resemble a learned class; there is no separate energy-detector/threshold stage documented as such. |
| "What type of signal is it?" | **Classification** | **Yes** — a trained `RandomForestClassifier` (see §11) labels each block; only `UAV` / `UAV_Controller` labels are passed on to DOA processing. |
| "From which direction is the signal arriving?" | **DOA (Direction of Arrival)** | **Yes** — this is the core of the package (§9). |
| "Where is the transmitter located (geographic position)?" | **Localization** | **Not implemented.** A single two-element array can only produce a *bearing* (a line/cone), not a fixed geographic point. Turning a bearing into a location requires either (a) multiple spatially-separated arrays and triangulation, (b) range/TDOA information, or (c) moving the array and combining bearings from different positions over time. None of that exists in this code — see §19. |

**In short:** DOA tells you *which way to look*; it does not by itself tell you *how far away*
or *at what GPS coordinate* the transmitter is. A single stationary two-antenna array like the
one here provides an angle, not a fix.

---

## 2. Actual System Architecture

The pipeline implemented by `doa_drone_tracker.py` and the `doa/` package is:

```
RF transmitter (UAV / UAV controller)
        |
        v
Two co-located patch antennas (6.5 cm apart), each on its own USRP B210 RX chain
        |
        v
USRP B210 -- 2 simultaneous, phase-coherent RX channels (RX1=Left/ch0, RX2=Right/ch1)
        |
        v
IQ sample acquisition  (capture_block(): nsamps per channel per block, complex64)
        |
        v
Signal classification  (feature_extractor.py -> RandomForestClassifier)
        |  (only blocks labelled UAV / UAV_Controller with confidence >= --min-confidence proceed)
        v
Block accumulation  (--avg blocks concatenated for a longer, more stable snapshot)
        |
        v
Calibration correction  (CalibrationManager: IQ-imbalance correction on RX2)
        |
        v
Signal-quality metrics  (covariance -> eigen split -> SNR; phase mean/variance; cross-correlation)
        |
        v
Adaptive DOA-algorithm selection  (selector.py, thresholds on SNR + coherence)
        |
        v
Selected DOA algorithm  (RSSI Max, Weighted Centroid, Gaussian Fit, Phase Interferometry,
                          Delay-and-Sum, MVDR, or MUSIC -- see Section 9)
        |
        v
Kalman filter  (1-D constant-velocity smoothing of the raw angle)
        |
        v
DOAResult  (angle, confidence, all quality metrics, spectrum) -> console + JSON-serialisable dict
        |
        v
Live radar-gauge / spectrum visualization (matplotlib, DOAVisualizer)
```

There is **no separate "RSSI comparison across many antennas" or "antenna switching" stage** —
that pipeline concept from the six-antenna design does not apply here, because there are only
two, simultaneously-sampled channels.

### Stage-by-stage detail

| Stage | Input | Processing | Output | Why needed |
|---|---|---|---|---|
| IQ acquisition | RF at antennas | B210 dual-channel synchronous capture (`capture_block`) | Two complex arrays `x1` (Left/RX1), `x2` (Right/RX2), `nsamps` long each | Raw data for everything downstream; simultaneity is what makes phase-based DOA possible |
| Classification | `x1`/`x2` amplitude of one block | `extract_features()` -> 20-feature vector -> RandomForest `predict_proba` | Label (`UAV`, `UAV_Controller`, `WiFi`, ...) + confidence | DOA should only run on drone-related energy, not WiFi/Bluetooth/noise |
| Block accumulation | `--avg` accepted blocks | `np.concatenate` of `x1`/`x2` arrays | Longer combined `x1_all`, `x2_all` | More snapshots -> lower-variance covariance/phase estimates |
| Calibration correction | `x2` | Multiply by `exp(j*iq_phase_imbalance_rad)` (currently always 0 unless manually edited -- see Section 13/20) | Corrected `x2_cal` | Removes IQ-mixer imbalance before it biases phase/SNR estimates |
| Quality metrics | `x1`, `x2_cal` | Covariance matrix -> eigen split (signal/noise power); circular-mean phase difference + variance; cross-correlation magnitude | `SignalQuality` struct (RSSI, SNR, phase diff/var, correlation, quality_score) | Single expensive computation shared by the selector and every algorithm |
| Algorithm selection | `SignalQuality`, thresholds | Ordered `if` chain from best to worst algorithm (Section 9) | Algorithm name string | Uses the most accurate method the current signal conditions actually support |
| DOA algorithm | `x1`, `x2_cal`, quality | Algorithm-specific math (Section 9) | `(raw_angle_deg, confidence, spectrum_or_None)` | The core angle estimate |
| Kalman filter | `raw_angle_deg` | 1-D constant-velocity Kalman update | `filtered_angle_deg` | Suppresses cycle-to-cycle jitter from finite-snapshot noise |
| Result assembly | everything above | `DOAResult` dataclass, `.to_dict()` | Console line + structured result (see Section 12) | Uniform output regardless of which algorithm ran |
| Visualization | `DOAResult` fields | matplotlib polar gauge + metrics text + spectrum plot | Live window | Human-readable situational awareness |

---

## 3. Hardware Configuration

### What is actually in the code

| Item | Value | Source |
|---|---|---|
| SDR | 1 x USRP B210 | `doa_drone_tracker.py::setup_usrp` requires `get_rx_num_channels() >= 2` |
| RX channels used | 2 (channel 0 = RX1 = "Left", channel 1 = RX2 = "Right") | `make_streamer`, `capture_block` |
| Antenna spacing (d) | **0.065 m** (6.5 cm) default, `--spacing` | `ArrayConfig.spacing` |
| Centre frequency | **2.4 GHz** default, `--freq` | `ArrayConfig.frequency` |
| Sample rate | **20 Msps** default, `--rate` | `parse_args` |
| RX gain | **40 dB** default, `--gain` | `parse_args` |
| Analog bandwidth | = sample rate unless `--bandwidth` given | `setup_usrp` |
| Antenna port name | `"RX2"` for **both** logical channels, `--antenna` | `parse_args` default |
| Samples per block | **200,000**, `--nsamps` | `parse_args` |
| Blocks averaged per DOA update | **3**, `--avg` | `parse_args` |
| Clock/time source | `"internal"` (B210's own TCXO) for both | `setup_usrp` |
| RF switch / Arduino / SP6T | **Not present in this code.** No serial port, no Arduino library import, no switch-control logic anywhere in `DOA algo/`. | confirmed absent from all files inspected |
| Number of "antenna angle" bins | 2 nominal directions, **(−45°, +45°)**, used only by the RSSI-only algorithms | `ArrayConfig.rssi_angles` |

### Why "±45°" and not six angles like "[-75°, -45°, -15°, +15°, +45°, +75°]"

The six-angle scheme belongs to a *switched, multi-element directional-antenna* design (see
below) where each discrete antenna physically points in a different direction and you compare
RSSI across all of them. **This codebase has exactly two antennas**, both roughly boresight
(forward-facing), spaced 6.5 cm apart on the same B210. The `(−45°, +45°)` pair are **not**
antenna *pointing* directions — they are placeholder "which side is stronger" nominal angles
used only by the two coarsest, phase-blind fallback algorithms (`rssi_max`,
`weighted_centroid`; see §9A–B). All of the higher-accuracy algorithms (Gaussian fit,
phase interferometry, DAS, MVDR, MUSIC) instead use the true **array manifold**: a continuous
`steering_vector(θ)` computed from element spacing and wavelength, scanned over 361 angles from
−90° to +90° in 0.5° steps (`config.py::scan_angles`).

### Switched array vs. simultaneous multi-channel array vs. phased array — where this system sits

| Type | Description | Is this that? |
|---|---|---|
| **1. Switched directional antenna array** | N physically-different-pointing antennas connected through an RF switch to a *single* receiver; only one antenna is "listened to" at a time; direction is inferred from *which antenna, switched in sequence,* reports the highest RSSI. | **No.** No switch, no sequential sampling, no six discrete beams exist in this code. |
| **2. Simultaneous multi-channel array** | Multiple antennas, each with its own receiver chain, sampled **at the same instant** so that relative *phase* (not just amplitude) between channels is preserved and usable. | **Yes — this is what the code implements.** Both B210 RX channels are captured together in one `streamer.recv()` call per block (`capture_block`), sharing one LO/TCXO, so phase is coherent between them. |
| **3. Phased array** | A simultaneous multi-channel array (as in #2) that additionally applies real-time phase weighting/steering in hardware or DSP to physically or algorithmically steer a beam, typically with ≥3–4 elements to control sidelobes and resolve ambiguity. | **Partially.** The DAS/MVDR/MUSIC algorithms *do* perform DSP-domain beamforming/steering (a "digital phased array" in software), but with only **2 elements** the achievable beamwidth and sidelobe control are limited (~110° −3 dB DAS beamwidth, first sidelobe only ~13 dB down). It is a genuine 2-element coherent array, just not a large one. |

### Limitations of a switched system (for context — not applicable to this codebase directly, but useful contrast)

A switched array can only ever report *which discrete antenna* saw the most energy, giving
coarse, quantized direction (limited by the number and spacing of antennas) and being
fundamentally sensitive to switching transients, antenna gain mismatch, and only ever seeing
one direction's signal at a time. **This project avoids all of that by capturing both channels
simultaneously**, at the cost of only having two spatial samples instead of six — meaning it
gets *continuous* angle resolution (from phase) instead of discrete steps, but has a coarser
noise floor / sidelobe performance than a larger array would.

---

## 4. RF and IQ Fundamentals

- **Carrier / centre frequency**: the RF frequency the receiver is tuned to (`--freq`,
  default 2.4 GHz — the ISM band commonly used by drone control links and WiFi).
- **Sample rate**: how many complex IQ samples per second the ADC produces (`--rate`,
  default 20 Msps).
- **Bandwidth**: the analog front-end filter width; defaults to the sample rate.
- **IQ samples / complex baseband**: each sample is a complex number `x[n] = I[n] + jQ[n]`,
  where `I` (in-phase) and `Q` (quadrature) are the two outputs of a quadrature down-converter
  that shifts the RF signal to baseband (0 Hz-centred) while preserving both amplitude and
  phase information — a real-only sample stream could not encode phase.
- **Magnitude**: `|x[n]| = sqrt(I[n]^2 + Q[n]^2)` — the instantaneous envelope amplitude.
- **Phase**: `angle(x[n]) = atan2(Q[n], I[n])` — the instantaneous carrier phase relative to the
  receiver's LO reference.
- **Power**: `Power[n] = |x[n]|^2` — proportional to received signal energy at that instant.

### How this implementation actually derives signal strength

Every place in this codebase that needs "signal strength" computes it the same way — the
**mean power** of a block, converted to dB:

```python
rssi_dB = 10.0 * log10( mean(|x[n]|**2) + 1e-30 )
```

This appears verbatim (with the same `1e-30` numerical floor to avoid `log10(0)`) in
`doa/confidence.py::compute_quality_metrics`, `doa_drone_tracker.py` (per-block classification
RSSI), and `doa/calibration.py::run_broadside_calibration`. The unit is **dBFS** (dB relative
to full-scale ADC range), *not* calibrated dBm — there is no absolute-power calibration step
anywhere in the code (see §5).

---

## 5. RSSI / Power Estimation

### Exact formula used everywhere in this code

```
P      = mean( |x[n]|^2 )                 (linear mean power over the block)
RSSI   = 10 . log10( P + 1e-30 )          (dBFS)
```

This is a **mean-power-in-dB** metric (equivalent to `10*log10(mean(amplitude^2))`), **not**
`20*log10(mean(amplitude))`. The two are mathematically different unless the signal has zero
amplitude variance (`mean(A^2) != mean(A)^2` in general, by Jensen's inequality) — this codebase
consistently uses the *mean-of-squares* form, which is the correct way to estimate average
power for a fluctuating (e.g. modulated) signal.

There is **no dBm conversion and no calibration offset applied to the raw RSSI values** at the
point of measurement. A relative **gain-mismatch offset** (`rssi_offset_left_db`,
`rssi_offset_right_db`) *is* applied afterward, but only to equalize the two channels relative
to each other, not to convert dBFS into an absolute dBm figure (`doa/calibration.py::correct_rssi`,
applied in `engine.py::process`).

### Amplitude vs. Power vs. RSSI vs. dB vs. dBm — definitions

| Term | Meaning | Used in this code? |
|---|---|---|
| Amplitude | `\|x[n]\|`, instantaneous envelope magnitude | Used internally (e.g. for entropy, §7) but not reported directly |
| Power | `\|x[n]\|^2`, proportional to energy | Computed and averaged as the basis of RSSI and SNR |
| RSSI | `10*log10(mean power)`, a *relative* strength indicator in dB, here in dBFS | **Yes** — the primary strength metric everywhere (`quality.rssi_left`, `quality.rssi_right`) |
| dB | A logarithmic ratio; here always relative to full-scale ADC, i.e. dBFS | Used throughout |
| dBm | An *absolute* power unit (dB relative to 1 milliwatt) | **Not implemented.** Would require a per-gain-setting calibration table mapping ADC counts to RF input power, which does not exist in this code. |

---

## 6. Noise Floor and SNR

Because this is a two-element **coherent** array (not a single-channel RSSI-only system), the
noise floor and SNR are **not** computed from a separate "no-signal" reference measurement.
Instead they come from the **eigenvalue decomposition of the 2x2 spatial covariance matrix**
(`doa/covariance.py`):

```
X = [x1; x2]                       (2 x L data matrix, L = number of IQ samples)
R_hat = (1/L) . X . X^H             (2x2 sample covariance, maximum-likelihood estimate)
R  = R_hat + delta.I                (diagonal loading, delta = diagonal_loading . trace(R_hat)/2)

eigenvalues of R, sorted descending:  lambda_0 >= lambda_1

noise_power  = lambda_1                          (the smaller eigenvalue = noise floor)
signal_power = max(lambda_0 - lambda_1, 0)       (excess of the dominant eigenvalue above noise)

SNR    = signal_power / noise_power
SNR_dB = 10 . log10(SNR)
```

This works because, under the standard array signal model `R = sigma_s^2 . a.a^H + sigma_n^2 . I`
for a single source, the theoretical eigenvalues split cleanly into "signal + noise" (the
larger one) and "pure noise" (the smaller one) — see the docstring in `covariance.py` for the
derivation. `doa/confidence.py::compute_snr_db` implements the `10*log10(...)` step and returns
a **floor value of −30 dB** whenever `signal_power <= 0` or `noise_power` is numerically
negligible, so SNR never becomes `-inf` or `NaN`.

This SNR value (`quality.snr_db`) is the **primary input to the adaptive algorithm selector**
(§9/§10) — it, together with cross-channel coherence, decides which of the seven DOA algorithms
runs on any given cycle.

---

## 7. Signal Quality Metrics (Filtering / Smoothing Analogue)

The original document-1 outline expects a "moving average" / "EMA" RSSI-smoothing stage. **This
codebase does not implement either of those as an explicit RSSI low-pass filter.** Two things
functionally take their place:

1. **Block accumulation** (`--avg`, default 3): several drone-classified IQ blocks are
   concatenated (`np.concatenate`) *before* any quality metric is computed, which is equivalent
   to increasing the number of covariance snapshots `L` — a longer effective averaging window
   for the covariance/phase estimates, computed once rather than smoothed sample-by-sample.
2. **The Kalman filter** (§10) — this *does* perform temporal smoothing, but on the **final DOA
   angle output** of the selected algorithm, not on the raw RSSI or IQ samples. It is
   mathematically a more sophisticated technique than a simple moving average or EMA — it
   is a **model-based (constant-velocity) recursive estimator** that also tracks angular
   velocity and adapts its own gain over time via the error-covariance update.

**No moving-average filter (`y[n] = (1/N) sum x[n-k]`) and no exponential moving average
(`y[n] = alpha*x[n] + (1-alpha)*y[n-1]`) formula exists anywhere in `DOA algo/`.** If document-1's
original moving-average/EMA formulas are being cross-referenced against this codebase, they
should be marked **NOT CURRENTLY IMPLEMENTED** — the Kalman filter is the closest functional
analogue and is documented fully in §10.

---

## 8. Antenna / Channel RSSI Model

For a two-element array with per-channel RSSI `R_L`, `R_R` and nominal angles `theta_L = -45°`,
`theta_R = +45°`, the basic DOA intuition used by the two RSSI-only algorithms is: *the channel
receiving the stronger signal indicates which half-plane (left or right of centre) the signal
is more likely arriving from* — but this only holds reliably when:

- The two antennas have matched gain and cable loss (addressed partially by the calibration's
  RSSI-offset correction, §13).
- The signal is a single dominant source (not two simultaneous emitters).
- Multipath is not dominant (a strong reflection can make the "wrong" antenna appear stronger).
- The signal is well above the noise floor.

**Why RSSI alone is not enough — and why this code doesn't stop there.** A left/right RSSI
comparison can only ever bisect the space into two coarse halves; it cannot resolve a
continuous angle, and with only two roughly-boresight antennas (not six directional ones), the
RSSI *difference* between channels for a given true angle depends heavily on the specific
antenna radiation pattern, which is not modelled at all here (the RSSI-only algorithms
implicitly assume any asymmetry is due to angle, though in practice cable loss, multipath, and
antenna-pattern ripple all also contribute). This is precisely why the code treats
`rssi_max`/`weighted_centroid` as the **lowest-priority fallbacks** (§9, §10) and prefers the
phase- and covariance-based algorithms (interferometry, DAS, MVDR, MUSIC) whenever SNR and
coherence allow — those exploit the *phase* relationship between channels, which is a much more
direct and higher-resolution observable of arrival angle than amplitude alone, and is largely
immune to the gain-mismatch, cable-loss, and RF-switch-loss issues that plague a purely
RSSI-based, switched-antenna design.

---

## 9. All DOA Algorithms

The engine instantiates **exactly seven** algorithm objects (`doa/engine.py::DOAEngine.__init__`),
matching `doa/selector.py::ALGORITHM_PRIORITY`. Every one of the following is implemented and
genuinely runnable — none are theoretical placeholders.

### A. RSSI Maximum (`doa/algorithms/rssi_max.py`)

**Concept.** The simplest possible estimator: whichever channel has higher RSSI "wins", and the
DOA is reported as that channel's nominal angle.

**Formula.**
```
k = argmax(R_L, R_R)
theta_DOA = theta_L = -45deg   if R_L >= R_R
theta_DOA = theta_R = +45deg   otherwise

confidence = clip( |R_L - R_R| / 20.0 dB,  0, 1 )
```

**Step-by-step.** Read `quality.rssi_left`/`quality.rssi_right` (already computed by the
engine); compare; return the corresponding fixed nominal angle; scale confidence by how large
the RSSI gap is (0 dB gap → 0 confidence; ≥20 dB gap → full confidence).

**Worked example** (see full worked example in §13): `R_L = −45.0 dBFS`, `R_R = −38.0 dBFS` →
right is stronger → `theta_DOA = +45.0°`, `confidence = clip(7/20, 0, 1) = 0.35`.

**Advantages.** Trivial to compute, always produces *an* answer, needs no phase coherence at
all — the true last-resort fallback.

**Disadvantages.** Only two possible output angles (−45° or +45°) — **binary, not continuous**.
It cannot express "the source is nearly at broadside (0°)" or "the source is at 80°"; it
collapses the entire hemisphere into two bins. It ignores all phase information, so it cannot
outperform the fundamental resolution limit of "which of 2 coarse regions."

**When used.** Only when the `weighted_centroid` check also fails
(`quality.quality_score <= 0`, meaning the signal is essentially at the noise floor) — see §10.
This is the deepest fallback in the priority list.

---

### B. RSSI Weighted Centroid (`doa/algorithms/weighted_centroid.py`)

**Concept.** Instead of a binary choice, blend the two nominal angles using RSSI-derived
weights, producing a continuous value somewhere between −45° and +45°.

**Formula (exactly as implemented — read carefully, it differs from a naive linear blend):**
```
spread_dB = max(R_L, R_R) - min(R_L, R_R)
if spread_dB < min_spread_db (default 1.0 dB):
    return theta_DOA = 0.0deg, confidence = 0.0        # too isotropic to estimate

floor    = min(R_L, R_R)
lin_i    = 10^((R_i - floor)/10)                  # linear power relative to the weaker channel
lin_i    = max(lin_i - 1.0, 1e-9)                 # floor subtraction: weaker channel -> ~0
w_i      = lin_i / sum(lin_i)
theta_DOA = sum(w_i . theta_i)          where theta = (-45deg, +45deg)

# confidence uses UN-floor-subtracted linear power:
P_i        = 10^(R_i/10)
asymmetry  = |P_L - P_R| / (P_L + P_R)
confidence = clip(asymmetry, 0, 1)
```

**Why raw dB values should not be blindly used as linear weights.** dB is a *logarithmic*
scale; a naive `w_i = R_i / (R_L + R_R)` (mixing negative dB values as if they were positive
linear weights) is mathematically meaningless. The code correctly converts to **linear power**
first (`10^(dB/10)`) before forming any weighted average — this is the "exact transformation"
document-1 asks about.

**Important discovered behaviour (documented, verified numerically in §13).** Because the
floor-subtraction step (`lin_i − 1.0`) drives the *weaker* channel's weight to a near-zero
epsilon (`1e-9`) for **any** spread above the 1 dB threshold — not just large spreads — this
algorithm in practice **saturates almost immediately to one of the two extreme angles (−45° or
+45°)** rather than smoothly sweeping across the full range as RSSI difference grows gradually.
A 2 dB spread and a 20 dB spread both essentially return ≈ ±45°. This is a real, verifiable
property of the current implementation (not a hypothetical edge case) and should be understood
before relying on this algorithm for fine-grained angle estimates — see §13 for the numbers.

**Advantages.** Continuous-valued (unlike RSSI Max) with no phase requirement; robust fallback
when the signal is too weak/incoherent for phase-based methods but still has *some* RSSI
asymmetry; the spread check correctly avoids reporting a fake direction when the signal is
isotropic.

**Disadvantages.** As shown above, "continuous" is theoretical — in practice it behaves close
to binary because of the floor-subtraction weighting scheme; still provides no ability to
resolve angles between the two nominal endpoints in the way a real interpolation scheme would.

**When used.** SNR below the Gaussian-fit threshold (`< −5 dB`) but `quality.quality_score > 0`
— i.e. essentially the deepest fallback before RSSI Max.

---

### C./D. Neighbor / Quadratic Interpolation — **NOT CURRENTLY IMPLEMENTED**

Document-1's outline (§9C/D) describes neighbor-based and quadratic/parabolic peak
interpolation across multiple discrete antenna measurements. **No such algorithm exists in this
codebase.** With only two RSSI-producing "channels" and no six-antenna scan, the concept of
"left neighbor / right neighbor of the peak antenna" does not map onto this hardware. The
closest actual analogue in spirit — refining a coarse peak to sub-grid precision — is the
**Gaussian Curve Fit** algorithm below, which refines the *spectral* peak (from the 361-point
DAS scan), not an antenna-index peak. It is documented next.

---

### E. Gaussian Curve Fit (`doa/algorithms/gaussian_fit.py`)

**Concept.** Run a coarse Delay-and-Sum beam scan (§9F) over the full −90°…+90° grid, then fit
a Gaussian to the region around its peak to recover a sub-grid-resolution estimate of the true
maximum.

**Formula.**
```
G(theta) = A . exp( -(theta - mu)^2 / (2*sigma^2) ) + B
```
where `A` = peak amplitude above baseline, `mu` = the fitted DOA estimate, `sigma` = fitted
angular spread (a proxy for the array's effective beamwidth around the fit), `B` =
baseline/offset.

**Step-by-step (as implemented):**
1. Build the DAS power spectrum `P(theta)` over the 361-point scan grid (`config.scan_angles`)
   using the pre-computed steering matrix (identical computation to §9F).
2. Find the coarse peak index → `coarse_angle`.
3. Select a fitting window of `±30°` (`fit_window_deg`, default) around the coarse peak.
4. Build an initial guess: `A0 = max(window) − min(window)`, `mu0 = coarse_angle`,
   `sigma0 = window/2`, `B0 = min(window)`.
5. Fit with `scipy.optimize.curve_fit`, bounding `mu` within the window and `sigma` to
   `[1°, 90°]`.
6. Confidence combines fit-uncertainty (`std(mu)` from the fit covariance matrix) with the
   overall `quality_score`:
   ```
   fit_score  = clip(1 - std(mu)/window, 0, 1)
   confidence = clip(0.6*fit_score + 0.4*quality_score, 0, 1)
   ```

**Fit-failure handling.** If `scipy` is not importable at all, the algorithm silently falls
back to the coarse DAS peak with `confidence = clip(quality_score × 0.7, 0, 1)`. If the fit
raises `RuntimeError`/`ValueError` (e.g. it fails to converge) or the fitting window contains
fewer than 4 samples, the same DAS-peak fallback with reduced confidence is used
(`try/except` around `curve_fit`).

**Why Gaussian fitting works here.** The docstring in `gaussian_fit.py` explains that the
main-lobe shape of a small (2-element) DAS beamformer is *approximately* Gaussian near its
peak, so fitting a Gaussian captures the true peak location more precisely than the discrete
0.5°-resolution scan grid alone allows.

**Sensitivity.** Like any curve fit, it is sensitive to a noisy or multi-peaked spectrum
(multipath can create a second lobe that pulls the fit off-centre) and to poor antenna/phase
calibration (a phase offset shifts the entire spectrum, and hence the fitted `mu`, by a fixed
amount — corrected upstream by calibration, §13).

**When used.** SNR ≥ −5 dB, and none of the higher-priority algorithms' conditions are met.

---

### F. Delay-and-Sum (DAS) Beamforming (`doa/algorithms/beamforming.py`)

**Concept.** The classic "steer a virtual beam and measure output power" approach. For every
candidate angle in the scan grid, phase-align (steer) the two channels as if the signal were
arriving from that angle, sum them, and measure output power; the angle that maximises output
power is the DOA estimate.

**Formula.**
```
a(theta) = [1,  exp(j . 2*pi . d . sin(theta) / lambda)]^T    (steering vector, 2 elements)
P_DAS(theta) = a^H(theta) . R . a(theta) / N^2                (N = 2 elements)
theta_hat = argmax_theta  P_DAS(theta)
```
`R` is the same sample covariance matrix computed in §6. The implementation vectorises this
over all 361 scan angles in one matrix multiply (`ra = R @ A`, then an einsum for the diagonal
of `A^H . R . A`) rather than looping per-angle.

**Step-by-step.** Build `X = [x1; x2]` → covariance `R` → multiply by the pre-computed steering
matrix `A` (shape 2×361) → take the real part of the per-angle quadratic form → normalise by
`N^2 = 4` → clip negative numerical noise to 0 → `argmax` gives the peak angle; confidence comes
from `spectrum_confidence` (peak-to-sidelobe ratio blended with `quality_score`, formula below).

**Confidence formula used by DAS / MVDR / MUSIC (`doa/confidence.py::spectrum_confidence`):**
```
PSLR_dB    = 10 . log10( P_peak / P_max_sidelobe )     (sidelobe = max spectrum value
                                                          outside +-10deg of the peak)
PSLR_score = clip(PSLR_dB / 20, 0, 1)
confidence = 0.5 . PSLR_score + 0.5 . quality_score
```

**Properties (from the source docstring).** For a 2-element array at `d/lambda = 0.52`, the DAS
mainlobe is roughly **110° wide** (−3 dB), and the first sidelobe is only about **13 dB** below
the peak — this is coarse angular resolution, expected for such a small array, but it works
down to low SNR because it needs no matrix inversion.

**Advantages.** Numerically simple and always well-defined (no matrix inversion, so it can
never fail the way MVDR/MUSIC can at low SNR); no coherence gate required in the selector.

**Disadvantages.** Wide mainlobe means coarse resolution and no interference-nulling ability.

**When used.** SNR ≥ 3 dB (no coherence requirement) — third in priority.

---

### G. MVDR / Capon (`doa/algorithms/mvdr.py`)

**Concept.** An *adaptive* beamformer: instead of a fixed steering weight, MVDR finds the
weight vector that **minimises output power while keeping unit gain in the look direction**,
which has the effect of placing nulls toward interference and sharpening the mainlobe compared
to DAS.

**Formula.**
```
w_MVDR(theta) = R^-1 . a(theta) / ( a^H(theta) . R^-1 . a(theta) )
P_MVDR(theta) = 1 / ( a^H(theta) . R^-1 . a(theta) )
```

**Step-by-step.** Compute the (diagonally-loaded) covariance `R` → invert it (`np.linalg.inv`)
→ for every scan angle, compute `a^H . R^-1 . a` (vectorised via `R^-1 . A` then an einsum) →
take the reciprocal, clip numerical zeros → `argmax` for the peak → same `spectrum_confidence`
as DAS.

**Numerical safeguard.** `covariance.py`'s diagonal loading (`delta = diagonal_loading *
trace(R)/N`, default `diagonal_loading = 1e-4`) stabilises the inversion at low SNR. If
inversion still fails (`np.linalg.LinAlgError`), the algorithm gracefully returns a **flat
spectrum and `theta=0°`, `confidence=0`** rather than crashing.

**Properties.** For only 2 elements and 1 source, the resolution improvement over DAS is
"modest" (per the source docstring), but **sidelobe suppression is significant** — MVDR
actively minimises power everywhere except the look direction, so its pseudo-spectrum is
generally sharper and cleaner than the DAS spectrum even if the −3 dB mainlobe width isn't
dramatically narrower.

**When used.** SNR ≥ 8 dB **and** coherence ≥ 0.55 — second-highest priority.

---

### H. MUSIC (`doa/algorithms/music.py`)

**Concept.** An eigenstructure ("subspace") method. It decomposes the covariance matrix into a
signal subspace and a noise subspace; because the true steering vector is orthogonal to the
noise subspace (in the noiseless limit), a pseudo-spectrum built from that orthogonality
condition has an extremely sharp peak exactly at the true DOA.

**Formula.**
```
R = Vs . Ls . Vs^H + Vn . Ln . Vn^H   (eigendecomposition; here: 2x2, 1 source => 1-dim
                                        signal subspace, 1-dim noise subspace)
P_MUSIC(theta) = 1 / | E_N^H . a(theta) |^2
```

**Step-by-step (as implemented, `N=2`, `num_sources=1`, so `n_noise = N - num_sources = 1`):**
1. Compute covariance `R` (diagonally loaded).
2. `numpy.linalg.eigh(R)` — used specifically because `R` is Hermitian, guaranteeing real
   eigenvalues and numerically stable eigenvectors; `eigh` returns eigenvalues in **ascending**
   order.
3. Noise subspace `E_N` = the eigenvector for the **smallest** eigenvalue (index 0) — a single
   `2x1` column vector, because with `N=2` and 1 source there's only 1 "leftover" dimension.
4. Spectrum: `P(theta_m) = 1 / |E_N^H . a(theta_m)|^2`, computed vectorised across all 361
   angles via `einsum`, then **normalised so the peak value is exactly 1.0** (for consistent
   confidence/PSLR scaling regardless of absolute signal level).
5. Peak angle via `argmax`.
6. **Two-part confidence:**
   ```
   base_confidence   = spectrum_confidence(...)                       # PSLR + quality_score blend
   lambda_ratio      = lambda_largest / lambda_smallest
   separation_score  = clip( (lambda_ratio - 1) / 20, 0, 1 )
   confidence        = clip( 0.7*base_confidence + 0.3*separation_score, 0, 1 )
   ```
   The `separation_score` penalises the case where the dominant eigenvalue barely exceeds the
   noise floor — i.e. even if the spectrum happens to look sharp, if the signal/noise
   eigenvalues are poorly separated the true noise-subspace estimate is unreliable, so
   confidence is reduced.

**Important limitation, explicit in the source docstring.** MUSIC as implemented here is
**strictly single-source**: `num_sources=1` and the class constructor raises `ValueError` if
`num_sources >= num_elements` (`N=2`). With 2 antennas, only 1 simultaneous emitter can be
resolved — MUSIC cannot separate two simultaneous drones with this hardware; that would require
more antenna elements than sources.

**When used.** SNR ≥ 15 dB **and** coherence ≥ 0.55 — the **top priority**, used only when
conditions are excellent.

---

### Summary table of implemented algorithms

| # | Name (code key) | Uses phase? | Produces spectrum? | Angle resolution | Priority rank |
|---|---|---|---|---|---|
| 1 | `rssi_max` | No | No | Binary (±45°) | 7 (lowest) |
| 2 | `weighted_centroid` | No | No | Continuous in theory, near-binary in practice (see §9B) | 6 |
| 3 | `gaussian_fit` | Indirectly (via DAS covariance) | Yes (DAS) | Sub-degree (fitted) | 5 |
| 4 | `phase_interferometry` | Yes (directly) | No (closed-form) | Sub-degree, best <1° at high SNR | 4 |
| 5 | `beamforming` (DAS) | Yes (via covariance) | Yes | ~0.5° grid, wide mainlobe | 3 |
| 6 | `mvdr` | Yes (via covariance) | Yes | ~0.5° grid, sharper than DAS | 2 |
| 7 | `music` | Yes (via covariance) | Yes | ~0.5° grid, sharpest of all | 1 (highest) |

---

## 10. Direction Confirmation and Temporal Stability

There is **no multi-sweep "confirmation" voting scheme, direction-tolerance gate, or explicit
timeout/hold/clear state machine for the *angle* itself** in this codebase (beyond the
detection-timeout described below). Temporal stability is instead achieved through two
mechanisms:

### A. Adaptive algorithm selection (`doa/selector.py`)

Every processing cycle, the engine re-evaluates signal quality and re-selects the algorithm
from scratch — there is no "sticky" preference for whichever algorithm ran last cycle. The
exact ordered logic (`select_algorithm`):

```
if SNR >= 15 dB  AND coherence >= 0.55:  -> MUSIC
elif SNR >=  8 dB  AND coherence >= 0.55:  -> MVDR
elif SNR >=  3 dB:                          -> Delay-and-Sum Beamforming
elif SNR >=  0 dB  AND coherence >= 0.55:  -> Phase Interferometry
elif SNR >= -5 dB:                          -> Gaussian Fit
elif quality_score > 0:                     -> RSSI Weighted Centroid
else:                                        -> RSSI Maximum
```
(`coherence` here is `quality.correlation`, the normalised cross-correlation magnitude between
channels; `min_coherence_for_phase = 0.55` by default.)

**Why a single sweep can be unstable, and how this addresses it.** A single processing block
can have transient dips in SNR or coherence (fading, brief interference) that would make a
high-accuracy algorithm like MUSIC numerically unreliable for that one cycle. Rather than
"confirming" a direction across several sweeps before trusting it, this design instead
**demotes to a more robust (if coarser) algorithm** whenever conditions momentarily degrade,
and promotes back up automatically once conditions improve — a form of *graceful degradation*
rather than *temporal voting*.

### B. Kalman filter (`doa/kalman_tracker.py`)

This is the actual temporal-smoothing element, and it is fully implemented:

```
State:        x = [theta (deg), theta_dot (deg/s)]

Process model (constant velocity):
    x[k+1] = F . x[k] + w[k],   w[k] ~ N(0, Q)
    F = [[1, dt], [0, 1]]
    Q = q . [[dt^3/3, dt^2/2], [dt^2/2, dt]]        (discrete Wiener process noise)

Observation model:
    z[k] = H . x[k] + v[k],   v[k] ~ N(0, R)
    H = [1, 0]
    R = measurement_noise^2

Predict:   x_pred = F.x,     P_pred = F.P.F^T + Q
Update:    S = H.P_pred.H^T + R
           K = P_pred.H^T.S^-1
           innovation = z - H.x_pred
           x = x_pred + K.innovation
           P = (I - K.H).P_pred                  (Joseph-form update, avoids asymmetry drift)
```

- **`q` = `--kalman-process-noise`** (default **1.0 deg²/s**): larger → the filter trusts new
  measurements more and tracks faster angular motion, at the cost of noisier output.
- **`R std` = `--kalman-measurement-noise`** (default **5.0 deg**): larger → the filter trusts
  its own prediction more, giving smoother but slower-responding output.
- **First call** initialises the state directly to the first measurement (no warm-up lag).
- **`engine.reset_tracker()`** resets state to zero and marks the filter uninitialised —
  called by `doa_drone_tracker.py`'s main loop whenever the target has not been re-detected for
  `TIMEOUT_CLEAR = 2.0` seconds, so the filter does not "remember" a stale angle across a gap in
  detections.
- No explicit angle-wrap handling is implemented — unnecessary here because DOA is bounded to
  `[−90°, +90°]`, not a full 360° circle, so there is no wrap-around discontinuity to handle.

### C. Detection timeout / hold / clear (in `doa_drone_tracker.py`, not the `doa` package itself)

```python
TIMEOUT_CLEAR = 2.0           # seconds without a drone-classified block -> clear display
MIN_ANGLE_CHANGE = 0.5        # degrees deadband before the console line is reprinted
```
- If no block has been classified as `UAV`/`UAV_Controller` for `2.0 s`, the last result is
  discarded, the Kalman filter is reset, and the display/console is cleared (`"No signal"`).
- The console line is only rewritten when the filtered angle changes by more than `0.5°` since
  the last printed value, purely to reduce terminal spam — this is a display throttle, not a
  DOA-accuracy gate.

---

## 11. Signal Classification

**DOA does not identify the transmitter type on its own — classification is a fully separate
stage that happens *before* any DOA algorithm runs**, implemented in files that live at the
**repository root**, not inside `DOA algo/`, but that `doa_drone_tracker.py` imports directly:
`feature_extractor.py` and `utils.py` (see §20 for a note on this path/location mismatch).

### Pipeline

```
Raw IQ block (the stronger of RX1/RX2 by RSSI) -> amplitude |x[n]|
        |
        v
extract_features(amplitude, sample_rate)     -- 20-dimensional feature vector
        |
        v
RandomForestClassifier.predict_proba()       -- probability per class
        |
        v
label = argmax class,  confidence = max probability
        |
        v
Accept only if label in {"UAV", "UAV_Controller"}  AND  confidence >= --min-confidence (default 0.5)
```

### Features used (`feature_extractor.py::FEATURE_NAMES`, 20 total)

**Time-domain (11):** `mean`, `median`, `variance`, `std`, `rms`, `peak`, `peak_to_peak`,
`energy`, `zero_crossing_rate`, `skewness`, `kurtosis`.

**Frequency-domain (9), via FFT/PSD:** `fft_peak`, `fft_mean`, `fft_energy`,
`spectral_centroid`, `spectral_bandwidth`, `dominant_frequency`, `spectral_entropy`
(Shannon entropy of the normalised FFT magnitude spectrum), `psd_mean`, `psd_max` (via
`scipy.signal.welch`).

Before feature extraction, the raw amplitude signal is normalised (`utils.py::normalize`):
DC offset removed, then scaled so the peak absolute value is 1 — this makes features comparable
across different gain settings / signal levels.

### Model actually loaded (verified by inspecting `models/model.pkl`)

- **Type:** `sklearn.ensemble.RandomForestClassifier`.
- **Bundle structure:** a dict with keys `{"model", "label_encoder", "feature_names"}`, matching
  exactly what `doa_drone_tracker.py::classify_signal` expects.
- **Classes in the currently-committed model:** `["UAV_Controller", "WiFi"]` — **only two
  classes**, not the four suggested by `utils.py::CLASS_MAP` (`WIFI`, `BLUETOOTH`, `UAV`,
  `UAV_Controller`). This is a property of the *currently trained model file*, not a code
  limitation — the pipeline is written generically to accept however many classes the loaded
  model actually has; it just happens that the shipped model was trained on two classes. See
  §20 for this as a documented inconsistency worth flagging to the project maintainer.

### Clearly separating the four concepts, restated

- **Detection** — not an explicit separate stage; occurs implicitly as "does the classifier
  produce a confident prediction at all."
- **Classification** — the `RandomForestClassifier` step described above; distinguishes UAV/RC
  signals from other RF energy (WiFi, in the currently trained model).
- **DOA Estimation** — §9; runs *only* on blocks the classifier accepted.
- **Localization** — not implemented (§1, §19).

---

## 12. Complete Mathematical Pipeline

Putting every stage's formula together, IQ samples to final smoothed angle:

```
1.  IQ signal (per channel, per block):
        x_i[n] = I_i[n] + j.Q_i[n],   i in {1 (Left/RX1), 2 (Right/RX2)}

2.  Classification feature vector (on the stronger channel):
        f = extract_features(|x_i[n]|)                     (20-dim)
        (label, confidence) = RandomForest.predict_proba(f)
        accept only if label in {UAV, UAV_Controller} and confidence >= min_confidence

3.  Block accumulation (avg accepted blocks concatenated):
        x1_all = concat(x1 blocks),   x2_all = concat(x2 blocks)

4.  Calibration correction:
        x2_cal = x2_all . exp(j . iq_phase_imbalance_rad)

5.  Covariance & eigen split:
        X  = [x1_all; x2_cal]                       (2xL)
        R  = (X.X^H)/L + delta.I,   delta = loading.tr(R_hat)/2
        lambda_0 >= lambda_1  = eigenvalues(R)
        signal_power = max(lambda_0 - lambda_1, 0),  noise_power = lambda_1
        SNR_dB = 10.log10(signal_power / noise_power)

6.  Phase metrics:
        dphi(t) = angle[x2_cal(t) . x1_all*(t)]
        dphi_mean = angle[ (1/L).sum(dphi(t) phasor) ]           (circular mean)
        phase_variance = 1 - |mean phasor|

7.  Coherence:
        gamma = |E[x1_all.x2_cal*]| / sqrt(E[|x1_all|^2].E[|x2_cal|^2])

8.  Quality score:
        Q = 0.35.clip(SNR/30,0,1) + 0.30.clip(1-phase_var,0,1)
          + 0.20.clip(gamma,0,1)  + 0.15.clip(|R_L-R_R|/20,0,1)

9.  Algorithm selection (see Section 10.A):
        algo = select_algorithm(SNR_dB, gamma, Q)

10. DOA (algorithm-specific -- see Section 9 for each):
        theta_raw = f_algo(x1_all, x2_cal, quality)

11. Kalman filter:
        theta_filtered = KalmanUpdate(theta_raw)

12. Output:
        DOAResult(raw_angle=theta_raw, filtered_angle=theta_filtered, confidence, quality, spectrum, ...)
```

---

## 13. Worked Numerical Example

Because the real hardware is a **2-channel phase-coherent array**, not a 6-antenna switched
array, this worked example uses realistic values for *this* system rather than the six-angle
example from generic DOA teaching material. All numbers below were computed with the exact
formulas from the source files (verified with a Python interpreter, not hand-estimated).

**Array parameters:** `f = 2.4 GHz`, `d = 0.065 m`.
```
lambda = c/f = 299,792,458 / 2.4e9 = 0.124914 m  (12.4914 cm)
d/lambda = 0.065 / 0.124914 = 0.5204
unambiguous range = arcsin(lambda / 2d) = arcsin(0.96087) = 73.92deg
```
(Note: source-code comments say "±74.1°"/"±74.3°" in different places — a minor internal
rounding inconsistency; the precise value from the code's own formula is **73.92°**. See §20.)

### 13.1 Phase Interferometry example

Suppose the true DOA is **θ = 25.0°**. The phase difference a coherent receiver would measure:
```
dphi = 2.pi.d.sin(theta)/lambda = 2.pi . 0.065 . sin(25deg) / 0.124914
     = 1.38176 rad  (79.17deg)
```
Recovering the angle (assuming perfect calibration, `calibration_offset = 0`):
```
argument = lambda.dphi / (2.pi.d) = 0.124914 x 1.38176 / (2.pi x 0.065) = 0.42262
theta_hat = arcsin(0.42262) = 25.00deg                    <- exact recovery (noiseless case)
```
With phase stability `phase_variance = 0.02` (`phase_stability = 0.98`) and `SNR = 20 dB`
(`snr_score = clip(20/30,0,1) = 0.667`):
```
confidence = 0.6 x 0.98 + 0.4 x 0.667 = 0.855
```

### 13.2 RSSI Weighted Centroid example — showing the near-binary behaviour from §9B

Take `R_L = −45.0 dBFS`, `R_R = −43.0 dBFS` (only a **2 dB** spread):
```
floor = -45.0
lin_L = 10^((-45-(-45))/10) - 1 = 10^0 - 1        = 0.0            -> clipped to 1e-9
lin_R = 10^((-43-(-45))/10) - 1 = 10^0.2 - 1      = 0.5849
w_L ~ 1.71e-9,   w_R ~ 1.0
theta_DOA = w_L.(-45deg) + w_R.(+45deg) ~ +44.99999998deg   (i.e. effectively +45deg, not
                                                              "slightly right of centre")
```
Even a modest 2 dB RSSI difference saturates the estimate to the extreme nominal angle — this
confirms the behaviour flagged in §9B is not a hypothetical, it's the actual output for any
spread above the 1 dB `min_spread_db` gate.

**Confidence** (uses un-floor-subtracted linear power):
```
P_L = 10^(-45/10) = 3.162e-5,   P_R = 10^(-43/10) = 5.012e-5
asymmetry = |P_L - P_R| / (P_L + P_R) = 0.2265
confidence = 0.2265
```

### 13.3 RSSI Maximum example

Same `R_L = −45.0`, `R_R = −38.0` dBFS:
```
R_R > R_L -> theta_DOA = +45.0deg
confidence = clip(|-45 - (-38)|/20, 0, 1) = clip(7/20, 0, 1) = 0.35
```

### 13.4 Gaussian Fit — conceptual walkthrough (numeric fit omitted; requires a full 361-point spectrum)

1. DAS spectrum computed over −90°…+90° (0.5° steps) from the same covariance matrix as §13.1.
2. Coarse peak located, e.g. at the nearest grid point to 25.0° → `25.0°` (since grid resolution
   is 0.5°, the coarse peak already lands close to the true value in this idealised example).
3. `scipy.optimize.curve_fit` refines `mu` within `±30°` of the coarse peak using the actual
   (non-idealised, noisy) spectrum shape — in a real, noisy dataset this step typically pulls
   the estimate away from the discrete-grid value toward the true continuous peak, improving on
   the raw 0.5° grid resolution.

### 13.5 MUSIC — conceptual walkthrough

With `SNR_dB = 20`, coherence `gamma = 0.98` (both well above the MUSIC thresholds of 15 dB /
0.55), MUSIC is selected. Its spectrum `P(theta) = 1/|E_N^H.a(theta)|^2` has a very sharp
null-based peak at θ=25° in the noiseless case — sharper than DAS or MVDR — because it directly
exploits the noise-subspace orthogonality rather than just steering and comparing power.

---

## 14. Configuration Parameters

All values below are the **actual defaults** from `parse_args()` in `doa_drone_tracker.py` and
`config.py`'s dataclasses.

| Parameter | CLI flag | Default | Meaning | Effect of increasing | Effect of decreasing |
|---|---|---|---|---|---|
| Centre frequency | `--freq` | 2.4e9 Hz | RF tuning frequency | Shorter λ → smaller unambiguous phase range for a fixed `d`; may leave the drone-controller band | Longer λ → larger unambiguous range, but may also leave the intended band |
| Sample rate | `--rate` | 20e6 Sps | ADC sampling rate | More bandwidth captured / more samples per unit time (more data per block, same time) | Less bandwidth, coarser frequency resolution in classifier features |
| RX gain | `--gain` | 40.0 dB | Front-end amplification | Boosts weak-signal SNR but risks ADC saturation/clipping on strong signals | Avoids saturation on strong signals but reduces SNR for weak ones |
| Bandwidth | `--bandwidth` | = rate | Analog filter width | Passes more out-of-band interference | May filter out part of the desired signal if set too low |
| Antenna port | `--antenna` | "RX2" | Physical port name used for both logical channels | N/A (categorical) | N/A |
| Samples/block | `--nsamps` | 200,000 | IQ samples captured per channel per classification block | Longer block → more stable classifier features and covariance estimate, but slower update rate | Shorter block → faster updates, noisier estimates |
| Blocks averaged | `--avg` | 3 | Number of accepted drone-classified blocks concatenated before one DOA update | More snapshots → lower-variance SNR/phase/covariance estimates, slower DOA update rate | Fewer snapshots → faster updates, noisier DOA estimates |
| Antenna spacing | `--spacing` | 0.065 m | Physical element spacing `d` | Narrower main beamwidth / better resolution but smaller unambiguous phase range (`d/λ` grows) | Wider unambiguous range but coarser angular resolution |
| Force algorithm | `--force-algo` | None (adaptive) | Bypass the selector and always use one named algorithm | N/A — used for testing/fixed-mode operation | N/A |
| Kalman process noise `q` | `--kalman-process-noise` | 1.0 deg²/s | How much the filter expects the target to accelerate | Tracks faster motion, noisier output | Smoother, but lags behind fast motion |
| Kalman measurement noise | `--kalman-measurement-noise` | 5.0 deg | Assumed std-dev of raw angle measurement error | Smoother, slower-responding output | Faster response, but noisier output |
| Calibration file | `--calibration-file` | `doa_calibration.json` | Path to load/save calibration coefficients | N/A | N/A |
| Calibration blocks | `--calibrate-blocks` | 20 | Number of blocks averaged during `--calibrate` | More stable offset estimate, slower calibration run | Faster calibration, noisier offset estimate |
| Min classifier confidence | `--min-confidence` | 0.5 | Minimum probability to accept a classifier label | Fewer false positives, may miss weak/ambiguous drone signals | More detections accepted, higher false-positive risk |
| Classification samples | `--classify-samps` | = nsamps | Samples fed to the classifier per block | More stable features, slower per-block classification | Faster classification, noisier features |
| Diagonal loading | *(not a CLI flag; `DOAEngineConfig.diagonal_loading`)* | 1e-4 | Regularisation fraction added to covariance diagonal before inversion | More numerically stable at low SNR, but biases MVDR/MUSIC slightly | Sharper spectra at high SNR, but numerically unstable / can fail inversion at low SNR |
| MUSIC SNR threshold | *(config only)* | 15.0 dB | Minimum SNR to select MUSIC | MUSIC used less often (only very clean signals) | MUSIC used more often, risking unreliable noise-subspace estimates |
| MVDR SNR threshold | *(config only)* | 8.0 dB | Minimum SNR to select MVDR | MVDR used less often | MVDR used more often at lower SNR, risking a poorly conditioned inversion |
| DAS SNR threshold | *(config only)* | 3.0 dB | Minimum SNR to select DAS | DAS used less often | DAS engaged even at lower SNR |
| Phase SNR threshold | *(config only)* | 0.0 dB | Minimum SNR to select Phase Interferometry | Phase method used less often | Phase method used at lower SNR, risking noisier Δφ |
| Gaussian SNR threshold | *(config only)* | −5.0 dB | Minimum SNR to select Gaussian Fit | Gaussian fit used less often | Used even closer to the noise floor |
| Min coherence for phase | *(config only)* | 0.55 | Minimum `γ` to trust phase-based algorithms (Phase, MVDR, MUSIC) | Fewer cycles qualify for phase-based methods → more RSSI/DAS fallback | More cycles allowed to use phase methods even with noisier channel correlation |
| Weighted-centroid min spread | *(algorithm constructor default)* | 1.0 dB | Minimum RSSI difference to attempt a directional estimate | Isotropic-looking signals more often reported as "no direction" (0°, conf 0) | More willing to report a (potentially unreliable) direction from small RSSI differences |
| Weighted-centroid sharpness | *(algorithm constructor default)* | 1.0 | Power-law exponent on floor-subtracted weights | > 1 concentrates the estimate even more strongly toward the dominant channel | < 1 spreads the weighting more evenly (less saturation than described in §9B/§13.2) |
| Gaussian fit window | *(algorithm constructor default)* | 30° | Half-width of the DAS-spectrum region used for the Gaussian fit | Wider window includes more of the beam shape but risks including sidelobes | Narrower window is more sensitive to noise with fewer points to fit |
| Sidelobe exclusion (confidence) | *(function default)* | 10° | Half-width excluded around the peak when measuring sidelobe level for PSLR | Larger exclusion zone → less sensitive confidence penalty for nearby sidelobes | Smaller exclusion zone → confidence more strongly penalised by nearby sidelobes |
| Calibration staleness | *(hard-coded)* | 24 hours | Age after which `status` flips to `"stale"` | N/A (fixed) | N/A (fixed) |

---

## 15. How to Run

All commands below are taken directly from `doa_drone_tracker.py`'s `argparse` definitions and
the `README.md` present in the repository; nothing here is invented.

### Dependencies

```bash
sudo apt install python3-uhd python3-numpy python3-scipy python3-matplotlib
pip3 install scipy   # usually already satisfied by the apt package above
```
Also required (imported by the classifier files at the repository root, not by `DOA algo/`
itself): `scikit-learn`, `joblib` — needed to unpickle and run the `models/model.pkl` bundle.

### Hardware requirements

- A USRP B210 connected via USB 3.0, with **UHD** (USRP Hardware Driver) and its Python
  bindings installed — the script exits immediately with an install hint if `import uhd` fails.
- The device must report **at least 2 RX channels** (`setup_usrp` checks this explicitly and
  exits with an error otherwise) — a single-channel SDR cannot run this pipeline, because
  phase-based algorithms require simultaneous dual-channel capture.
- No Arduino, RF switch, or any other auxiliary hardware is required or supported.

### List connected devices
```bash
python3 doa_drone_tracker.py --list-devices
```

### Standard operation (adaptive algorithm, live plot)
```bash
python3 doa_drone_tracker.py
```

### Custom frequency and gain
```bash
python3 doa_drone_tracker.py --freq 2.44e9 --gain 50
```

### Run broadside calibration (place a 2.4 GHz source directly in front of the array first)
```bash
python3 doa_drone_tracker.py --calibrate
```

### Force a specific algorithm (bypasses the adaptive selector)
```bash
python3 doa_drone_tracker.py --force-algo music
python3 doa_drone_tracker.py --force-algo mvdr
python3 doa_drone_tracker.py --force-algo phase_interferometry
python3 doa_drone_tracker.py --force-algo beamforming
python3 doa_drone_tracker.py --force-algo gaussian_fit
python3 doa_drone_tracker.py --force-algo weighted_centroid
python3 doa_drone_tracker.py --force-algo rssi_max
```

### Faster Kalman response (for a faster-moving drone)
```bash
python3 doa_drone_tracker.py --kalman-process-noise 5.0 --kalman-measurement-noise 2.0
```

### Headless / SSH (no matplotlib window)
```bash
python3 doa_drone_tracker.py --no-plot
```

### Debug mode (print raw classifier probabilities every block)
```bash
python3 doa_drone_tracker.py --debug
```

### Target a specific B210 by serial number
```bash
python3 doa_drone_tracker.py --args "serial=XXXXXXXX"
```

### Fallback mode if hardware is unavailable

**There is no software fallback/simulation mode.** If `uhd` cannot be imported, or a B210 with
≥2 channels cannot be opened after 5 retries, the script prints an error and calls `sys.exit(1)`
— it does not synthesize fake IQ data or run in a "demo" mode. UHD and physical B210 hardware
are hard requirements to run `doa_drone_tracker.py` at all.

---

## 16. Troubleshooting

| Problem | Possible cause | How to diagnose | Recommended solution |
|---|---|---|---|
| **USRP not detected** | Not connected via USB 3.0; UHD not installed; permissions | Run `python3 doa_drone_tracker.py --list-devices` | Check cable/port, reinstall `python3-uhd`, verify with `uhd_find_devices` (a stock UHD tool) |
| **`ImportError: No module named uhd`** | UHD Python bindings not installed | The script prints this exact message and exits | `sudo apt install python3-uhd` |
| **USRP open fails, retries then exits** | B210 still enumerating firmware after first plug-in | Watch the `[WARN] USRP open attempt N/5 failed` messages | Usually resolves itself after the 5 retries (7.5 s); if not, replug the device and retry |
| **`ERROR: USRP has fewer than 2 RX channels`** | Using a single-channel SDR, or a B210 in a 1-channel configuration | `--list-devices` output / UHD device info | This pipeline requires a true B210 (2 RX chains); a different SDR cannot run it |
| **Model load error at startup** | `models/model.pkl` missing or corrupted, or `--model-path` wrong | Read the `ERROR loading model: …` message | Verify the path with `utils.MODEL_PATH`; ensure `joblib`/`scikit-learn` versions are compatible (an `InconsistentVersionWarning` from scikit-learn indicates a version mismatch — not fatal, but worth resolving) |
| **`ModuleNotFoundError: utils` / `feature_extractor`** | Path-resolution mismatch — see §20; the script looks for a `RF_Classifier/` subfolder that does not exist in the currently inspected layout | Check `sys.path` printed at the top of a Python traceback | Run the script from the repository root, or adjust `_CANDIDATE_DIRS` in `doa_drone_tracker.py` / relocate `feature_extractor.py`/`utils.py` to match one of the candidate paths |
| **`scipy not available` warning** | `scipy` not installed | Logged once at import time from `gaussian_fit.py` | `pip3 install scipy`; until then, Gaussian Fit silently degrades to the raw DAS peak |
| **No direction detected / display stays blank** | Classifier never accepts a block as `UAV`/`UAV_Controller` above `--min-confidence` | Run with `--debug` to see raw per-block labels and probabilities | Lower `--min-confidence`, verify the signal source is actually in-band, check antenna connections |
| **Direction jumping rapidly** | Genuinely low SNR/coherence causing the selector to bounce between algorithms; or Kalman `process_noise` too high | Watch the printed `algo=` field — does it change every cycle? Check `SNR=`/`coh=` values | Increase `--kalman-measurement-noise` for more smoothing; investigate the RF environment for interference; consider recalibrating |
| **Incorrect / consistently offset direction** | Uncalibrated hardware phase offset, or stale calibration | Check `calibration_status` in the output / console (`Cal=` field at startup) | Run `--calibrate` with the source at true broadside (θ=0°) |
| **RSSI saturation (clipping)** | `--gain` too high for a strong nearby signal | Compare `RSSI_left`/`RSSI_right` against the receiver's known full-scale level; watch for suspiciously flat, maxed-out RSSI | Lower `--gain` |
| **Indoor multipath causing unstable angle** | Reflections create a second/blurred lobe in the spectrum, confusing peak detection or the Gaussian fit | Watch confidence values — multipath typically depresses `confidence` (lower PSLR) even if the reported angle looks plausible | See §17; consider physical repositioning, or interpret low-confidence results with more caution |
| **Antenna calibration seems wrong / drifted** | Calibration file older than 24 h | `calibration_status` reports `"stale"` and a warning is logged | Re-run `--calibrate` |
| **Permission errors opening the USRP or serial-like devices** | udev rules not installed for USB device access | OS-level permission denied errors in the traceback | Follow standard UHD post-install steps (install udev rules, add user to the relevant group, or run with appropriate privileges) |
| **Python dependency errors generally** | Missing `numpy`/`scipy`/`matplotlib`/`scikit-learn`/`joblib` | Read the specific `ImportError`/`ModuleNotFoundError` message | Install the specific missing package with `pip3` or the `apt` package listed in §15 |

---

## 17. Indoor / Office Environment Limitations

None of the DOA algorithms in this codebase explicitly model or correct for multipath — they
all assume a single dominant plane-wave arrival. In a typical office:

- **Multipath / reflections off walls, furniture, and metal objects** create additional
  copies of the signal arriving from different angles. Because the covariance-based algorithms
  (DAS/MVDR/MUSIC) are built on a **single-source** model (`num_sources=1` for MUSIC
  specifically), a strong reflection can pull the estimated peak away from the true direct-path
  angle, or blur/split the spectral peak, which in turn tends to **reduce the PSLR-based
  confidence score** even when an angle is still reported.
- **Near-field effects.** All steering-vector math in `steering_vectors.py` assumes a **far-field
  plane wave** (`psi_n(theta) = 2*pi*p_n*sin(theta)/lambda`). In a small office, a transmitter
  close to the array (within roughly `2D²/λ`, where `D` is the array aperture) violates the
  plane-wave assumption, which can bias every algorithm.
- **Non-line-of-sight (NLOS) propagation.** If the true transmitter is not visible (e.g. behind
  a wall) and the antenna array only receives a reflected path, the DOA output will correctly
  reflect the *arriving* wavefront direction — which may differ substantially from the true
  bearing to the transmitter. This is a fundamental limitation of any DOA system, not something
  this specific code fails to handle; DOA measures *where the energy arrives from*, not
  *where the transmitter physically is*.
- **Human movement / dynamic environment.** Because the covariance matrix is estimated fresh
  every processing cycle from a short block (`nsamps × avg` samples), a rapidly changing
  multipath environment (people walking through the field of view) can cause cycle-to-cycle
  spectral instability — this is part of why the Kalman filter (§10.B) exists, though it
  smooths the *output angle*, not the underlying multipath itself.
- **Antenna coupling.** With only 6.5 cm of separation, mutual coupling between the two patch
  antennas is a real physical effect that is **not compensated for in software** anywhere in
  this codebase — the steering-vector model assumes ideal, uncoupled isotropic-like elements.

**Bottom line:** the measured spectral peak (or phase-derived angle) is the direction of the
*strongest received wavefront*, which in an indoor, reflective environment is not guaranteed
to be the direct line-of-sight path to the true transmitter. Confidence scores partially flag
this (a multi-peaked or flattened spectrum lowers PSLR-based confidence), but there is no
explicit multipath-rejection algorithm in this code.

---

## 18. Algorithm Comparison

| Algorithm | Accuracy | Complexity | Noise Robustness | Speed | Best Use |
|---|---|---|---|---|---|
| RSSI Maximum | Very coarse (binary ±45°) | Trivial (O(1)) | High (no phase needed) | Fastest | Absolute last-resort fallback when nothing else qualifies |
| RSSI Weighted Centroid | Coarse, near-binary in practice (§9B) | Low (O(1)) | High | Very fast | Weak/incoherent signal with *some* RSSI asymmetry |
| Gaussian Fit | Sub-degree (fit-limited) | Medium (DAS scan + curve_fit) | Moderate (needs SNR ≥ −5 dB) | Moderate | Weak-to-moderate SNR where a refined peak beats the raw 0.5° grid |
| Phase Interferometry | Excellent (<1° at 20 dB SNR per source docstring) | Low (closed-form arcsin) | Needs coherence ≥ 0.55 but not high SNR | Very fast | Coherent, even relatively weak, signal — no matrix inversion required |
| DAS Beamforming | Good but coarse mainlobe (~110° −3dB) | Medium (matrix multiply over 361 angles) | High (no inversion) | Fast | Continuous scan / spectrum visualisation at low-to-medium SNR |
| MVDR (Capon) | Better than DAS, sharper nulls | Medium-high (matrix inversion) | Needs SNR ≥ 8 dB, coherence ≥ 0.55 | Fast | Interference present, moderate-to-good SNR |
| MUSIC | Highest (near-exact at high SNR, single source) | Highest (eigendecomposition) | Needs SNR ≥ 15 dB, coherence ≥ 0.55 | Fast (2×2 eigh is cheap) | Best available conditions, one dominant isolated source |

### Recommendations (derived directly from the selector's own priority ordering, §10.A)

- **Fast detection / lowest latency regardless of accuracy:** RSSI Maximum or Weighted
  Centroid — both are O(1) and phase-independent, so they're the cheapest to compute (though
  the *engine itself* always computes covariance/phase metrics regardless of which algorithm is
  ultimately selected, so "fast" here refers to the algorithm step only, not the full pipeline).
- **Stable real-time tracking:** the combination of adaptive selection + Kalman filtering is
  the system's actual answer to this — no single algorithm is "the" stable tracker; stability
  comes from graceful demotion under poor conditions plus the Kalman smoother.
- **Low-noise outdoor conditions, strong isolated signal:** MUSIC — the selector will naturally
  choose it once SNR ≥ 15 dB and coherence ≥ 0.55 are met.
- **Indoor office conditions:** likely DAS or MVDR most of the time, since indoor multipath
  typically depresses the *coherence* metric below the 0.55 gate required for MUSIC/MVDR/Phase,
  pushing the selector toward Beamforming or, in tougher conditions, RSSI-based fallbacks. See
  §17.
- **Weak, noisy signal:** Gaussian Fit or RSSI Weighted Centroid, exactly as the selector's
  lower-priority tiers are designed for.

---

## 19. Future Improvements

Clearly separated into **software-only** and **hardware-required** changes, and clearly labelled
as **NOT CURRENTLY IMPLEMENTED**.

### Software-only (no hardware change required)

- **IQ phase-imbalance estimation.** The `CalibrationData.iq_phase_imbalance_rad` field and
  `CalibrationManager.correct_x2()` correction path already exist, but
  `run_broadside_calibration()` **never estimates or sets this value** — it always stays at its
  default of `0.0`. Adding an actual per-channel IQ-imbalance estimation step (e.g. from a known
  calibration tone) would let this dormant code path do something. **NOT CURRENTLY
  IMPLEMENTED.**
- **Per-antenna gain / radiation-pattern correction.** The RSSI-only algorithms (§9A/B)
  implicitly assume the two antennas have matched gain patterns aside from the flat dB offset
  calibration already applied. Modelling the actual (non-flat, angle-dependent) radiation
  pattern of the specific patch antennas used would improve the accuracy of those two
  fallback algorithms. **NOT CURRENTLY IMPLEMENTED.**
- **Kalman filtering** — already implemented (§10.B); listed in generic DOA-improvement
  checklists but not a "future" item here.
- **Particle filtering** — a nonlinear/non-Gaussian alternative to the current linear Kalman
  filter, which could better handle abrupt manoeuvres or multimodal angle uncertainty (e.g. a
  spectrum with two comparable peaks). **NOT CURRENTLY IMPLEMENTED.**
- **Root-MUSIC / ESPRIT** — polynomial-rooting or shift-invariance variants of subspace DOA
  that can give better resolution than a coarse angular grid search without needing a finer
  scan grid. **NOT CURRENTLY IMPLEMENTED** (only grid-search MUSIC exists here).
- **Multi-source MUSIC.** The current implementation is hard-restricted to `num_sources=1`
  and would need ≥3 antenna elements to meaningfully separate 2 simultaneous sources (the
  noise subspace needs at least 1 dimension after removing the signal subspace). **NOT
  CURRENTLY IMPLEMENTED** and not achievable with only 2 elements regardless of software
  changes.
- **AOA + RSSI sensor fusion beyond the current selector.** Currently the selector picks *one*
  algorithm per cycle; a fused estimator that blends multiple algorithms' outputs
  simultaneously (weighted by their individual confidences) could be more robust than switching
  discretely between them. **NOT CURRENTLY IMPLEMENTED.**

### Requires hardware changes

- **Coherent multi-channel sampling beyond 2 elements.** Adding more simultaneously-sampled,
  phase-coherent antenna elements (e.g. a 4- or 8-element linear or circular array, likely
  requiring multiple synchronized USRPs or a larger SDR) would: narrow the DAS/MVDR/MUSIC
  mainlobe considerably, allow true multi-source MUSIC, and reduce the sidelobe level well below
  the current ~13 dB DAS figure. **NOT CURRENTLY IMPLEMENTED** — fundamentally a hardware
  addition, not a software change.
- **Multiple SDR nodes / TDOA / triangulation / geographic localization.** As explained in §1,
  a single array only ever produces a bearing. Genuine geographic *localization* would require
  either multiple spatially-separated receiver nodes (each producing its own bearing, combined
  by triangulation) or time-difference-of-arrival (TDOA) measurements between synchronized
  nodes. **NOT CURRENTLY IMPLEMENTED** — no networking, multi-node synchronization, or
  triangulation code exists anywhere in this repository.
- **Full phased-array beam steering in hardware** (as opposed to the current software/DSP
  steering applied post-capture) would require additional RF hardware (phase shifters/true-time
  delay elements) and is not something 2 SDR RX channels alone provide. **NOT CURRENTLY
  IMPLEMENTED.**

---

## 20. Documentation Notes and Source Inspection Summary

### Files inspected

**Inside `DOA algo/`:**
- `DOA algo/README.md` (previous version, used as a cross-check, not as a source of truth over
  the code itself)
- `DOA algo/doa_drone_tracker.py` (main entry point, 661 lines, read in full)
- `DOA algo/doa/__init__.py`
- `DOA algo/doa/config.py`
- `DOA algo/doa/utils.py`
- `DOA algo/doa/engine.py`
- `DOA algo/doa/selector.py`
- `DOA algo/doa/covariance.py`
- `DOA algo/doa/phase_processing.py`
- `DOA algo/doa/confidence.py`
- `DOA algo/doa/calibration.py`
- `DOA algo/doa/kalman_tracker.py`
- `DOA algo/doa/steering_vectors.py`
- `DOA algo/doa/visualization.py`
- `DOA algo/doa/algorithms/__init__.py`
- `DOA algo/doa/algorithms/rssi_max.py`
- `DOA algo/doa/algorithms/weighted_centroid.py`
- `DOA algo/doa/algorithms/gaussian_fit.py`
- `DOA algo/doa/algorithms/phase_interferometry.py`
- `DOA algo/doa/algorithms/beamforming.py`
- `DOA algo/doa/algorithms/mvdr.py`
- `DOA algo/doa/algorithms/music.py`

**Outside `DOA algo/` but directly imported by it (inspected because `doa_drone_tracker.py`
depends on them):**
- `feature_extractor.py` (repository root)
- `utils.py` (repository root)
- `models/model.pkl` (repository root — loaded and inspected programmatically: confirmed
  `RandomForestClassifier`, bundle keys `{model, label_encoder, feature_names}`, classes
  `["UAV_Controller", "WiFi"]`)

**Not inspected / out of scope:** the `files/` directory at the repository root (contains a
separate, apparently older/unrelated set of scripts such as `rc_detector_433.py`, `mk32.py`,
`Direction.py`, `searching915.py`, a Flask-style `server.py`/`backend.py`, etc.). These are
**not imported by anything in `DOA algo/`** and were left out of this document per the
instruction to document only the `DOA algo/` folder (plus its direct imports).

### Which algorithms are actually implemented

RSSI Maximum, RSSI Weighted Centroid, Gaussian Curve Fit, Phase Difference Interferometry,
Delay-and-Sum Beamforming, MVDR (Capon), and MUSIC — **seven algorithms, all genuinely
implemented and runnable**, all documented in full in §9.

### Which algorithms are only theoretical / future recommendations

Neighbor interpolation and quadratic/parabolic peak interpolation across discrete antenna
indices (as literally described in generic DOA teaching material) do not apply to this
hardware and are **not implemented**. Root-MUSIC, ESPRIT, multi-source MUSIC, particle
filtering, and any multi-node TDOA/triangulation/localization scheme are **not implemented** —
all clearly marked as such in §19.

### Which formulas were documented

Every formula in §4 through §13 was copied or precisely derived from source-code docstrings,
inline comments, and the actual arithmetic in the implementation (not from generic textbook
DOA material) — including the RSSI/power formula, the covariance/eigenvalue SNR split, the
circular-mean phase-difference and coherence formulas, the quality-score and PSLR-confidence
formulas, all seven algorithms' exact equations, the Kalman filter's full state-space matrices,
and the calibration equations.

### Limitations / inconsistencies found between the code and the (pre-existing) documentation

1. **Unambiguous-range rounding.** Source comments in `doa_drone_tracker.py`'s module docstring
   say "±74.3°"; `config.py`'s docstring for `unambiguous_range_deg` also says "±74.3°"; the
   *previous* `DOA algo/README.md` said "±74.1°". Computing the code's own formula precisely
   gives **73.92°** (see §13). This is a minor internal rounding inconsistency across the
   codebase's own comments, not a functional bug.
2. **Classifier import path mismatch.** `doa_drone_tracker.py` searches for `feature_extractor.py`
   / `utils.py` inside a `RF_Classifier/` subfolder next to itself (or a couple of other
   candidate paths), and only falls back to its own script directory (`DOA algo/`) if none of
   those exist. **In the actual repository layout inspected, `feature_extractor.py` and
   `utils.py` live at the repository root, not inside `DOA algo/RF_Classifier/` and not inside
   `DOA algo/` itself.** None of the three hard-coded candidate directories match this layout,
   so the fallback resolves to `DOA algo/` — which also does not contain these files. Running
   `python3 doa_drone_tracker.py` from inside `DOA algo/` as documented would very likely raise
   `ModuleNotFoundError: No module named 'utils'` (or `feature_extractor`) unless the working
   directory or `PYTHONPATH` happens to include the repository root some other way (e.g. if
   invoked as `python3 "DOA algo/doa_drone_tracker.py"` from the repository root, Python's
   default `sys.path[0]` would still be `DOA algo/`, not the repo root, so this would likely
   still fail). This is flagged in §16's troubleshooting table and should be resolved by either
   moving `feature_extractor.py`/`utils.py` into a `DOA algo/RF_Classifier/` folder, or updating
   `_CANDIDATE_DIRS` in `doa_drone_tracker.py`.
3. **Classifier class count.** `utils.py::CLASS_MAP` defines four classes (`WIFI`, `BLUETOOTH`,
   `UAV`, `UAV_Controller`), but the currently committed `models/model.pkl` was only trained on
   **two** (`UAV_Controller`, `WiFi`). This isn't a code bug — the pipeline correctly uses
   whatever classes the loaded model actually has — but it means Bluetooth and (non-controller)
   UAV telemetry signals cannot currently be distinguished by name, and the "classifier
   confidence" table in §11 should be read with this in mind.
4. **Old six-antenna / switched-array documentation does not apply.** As explained throughout
   this document (see the callout at the very top, and §3), the original document-1 template
   this README was written against assumes a switched, six-directional-antenna hardware design.
   That design **is not present anywhere in `DOA algo/`**. Every section of this README that
   would otherwise reference six antenna angles, an RF switch, or Arduino control has been
   either adapted to the real two-channel coherent design or explicitly marked as not
   applicable/not implemented.
5. **No explicit moving-average or EMA RSSI filter.** As detailed in §7, document-1's requested
   moving-average and exponential-moving-average filter formulas are not present in this
   codebase in that form; the closest functional analogues are block accumulation (`--avg`) and
   the Kalman filter, both documented in place of the requested (but absent) filters.
6. **RSSI Weighted Centroid saturation behaviour.** Documented as a discovered, numerically
   verified property in §9B/§13.2: the algorithm's floor-subtraction weighting effectively makes
   it behave close to a binary (not smoothly continuous) estimator for nearly any RSSI spread
   above its 1 dB gate. This is not a bug in the sense of crashing or producing wrong numbers —
   it is exactly what the implemented formula produces — but it is worth knowing if a smoothly
   graded left/right estimate was the original design intent.
