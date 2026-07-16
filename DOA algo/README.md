# DOA Drone Tracker

**Direction-of-Arrival (DOA) tracker for drone and RC-controller signals using a single USRP B210 with two phase-coherent receive channels and a modular, adaptive DOA engine.**

---

## Table of Contents

- [Quick Start](#quick-start)
- [System Overview](#system-overview)
- [Hardware Setup](#hardware-setup)
- [Core Features](#core-features)
- [DOA Algorithms](#doa-algorithms)
- [Signal Quality Metrics](#signal-quality-metrics)
- [Installation & Dependencies](#installation--dependencies)
- [Usage Guide](#usage-guide)
- [Calibration](#calibration)
- [Architecture](#architecture)
- [Troubleshooting](#troubleshooting)
- [Performance & Limitations](#performance--limitations)
- [Future Improvements](#future-improvements)
- [Technical Reference](#technical-reference)

---

## Quick Start

```bash
# Standard operation with live visualization
python3 doa_drone_tracker.py

# Custom frequency and gain
python3 doa_drone_tracker.py --freq 2.44e9 --gain 50

# Force a specific algorithm
python3 doa_drone_tracker.py --force-algo music

# Broadside calibration (signal source required at θ=0°)
python3 doa_drone_tracker.py --calibrate

# Headless mode (no GUI)
python3 doa_drone_tracker.py --no-plot

# List connected USRP devices
python3 doa_drone_tracker.py --list-devices
```

---

## System Overview

### What This System Does

`DOA algo/` is a real-time RF direction-finding system that:

1. **Captures** RF energy on two phase-coherent USRP B210 channels
2. **Classifies** received signals using an ML-trained model (UAV/RC-controller vs. background noise)
3. **Estimates** the arrival angle (−90° to +90°) using one of seven adaptive algorithms
4. **Smooths** the angle estimate with a Kalman filter
5. **Displays** results on a live polar radar gauge with confidence metrics

### The Problem Being Solved

An RC controller or drone transmitter radiates RF energy from an unknown location. Operators need to know:
- **Is there a drone-related signal present?** (Classification)
- **Which direction should I look?** (DOA estimation)

This system answers both questions in real-time.

### Detection, Classification, DOA, and Localization

| Concept | Question | Implemented? |
|---------|----------|---|
| **Detection** | "Is there a signal?" | Implicit (via classifier confidence) |
| **Classification** | "What type of signal?" | ✓ Yes (UAV/UAV_Controller detection) |
| **DOA (Direction of Arrival)** | "From which direction?" | ✓ Yes (main feature) |
| **Localization** | "Where exactly is the transmitter?" | ✗ Not implemented (requires multiple nodes) |

**Note:** DOA from a single 2-element array provides a *bearing* (direction), not a geographic fix.

---

## Hardware Setup

### Physical Configuration

| Component | Specification |
|-----------|---|
| **SDR** | USRP B210 (1 unit) |
| **RX Channels** | 2 (simultaneous, phase-coherent) |
| **Left Antenna** | Patch antenna on RX1 (channel 0) |
| **Right Antenna** | Patch antenna on RX2 (channel 1) |
| **Antenna Spacing** | 6.5 cm centre-to-centre |
| **Operating Frequency** | 2.4 GHz (ISM band, UAV/RC controllers) |
| **Wavelength (λ)** | 12.5 cm |
| **d / λ Ratio** | 0.52 |
| **Unambiguous Phase Range** | ±74.1° |
| **Clock Reference** | B210 internal TCXO (phase-coherent) |
| **RF Switch / Arduino** | Not used (no antenna switching) |

### Why This Architecture?

This system uses **simultaneous dual-channel capture** rather than the six-antenna switched approach found in some older designs:

- ✓ **Continuous angle resolution** from phase information (not discrete bins)
- ✓ **No switching transients** or antenna-dependent loss
- ✓ **Phase-coherent by design** (same TCXO, no synchronization delay)
- ✗ Trade-off: Only 2 spatial samples (coarser noise performance than larger arrays)

---

## Core Features

### 7 Adaptive DOA Algorithms

The system automatically selects the best algorithm based on current signal quality:

- **MUSIC** — highest accuracy (SNR ≥ 15 dB, coherence ≥ 0.55)
- **MVDR (Capon)** — adaptive nulling (SNR ≥ 8 dB, coherence ≥ 0.55)
- **Delay-and-Sum Beamformer** — robust (SNR ≥ 3 dB)
- **Phase Interferometry** — fast & accurate (SNR ≥ 0 dB, coherence ≥ 0.55)
- **Gaussian Curve Fit** — sub-degree resolution (SNR ≥ −5 dB)
- **RSSI Weighted Centroid** — weak-signal fallback
- **RSSI Maximum** — last resort (binary left/right)

See [DOA Algorithms](#doa-algorithms) for detailed technical descriptions.

### Kalman Filtering

A constant-velocity Kalman filter smooths raw angle estimates over time:
- Reduces cycle-to-cycle jitter from finite-snapshot noise
- Tracks angular velocity
- Configurable via `--kalman-process-noise` and `--kalman-measurement-noise`
- Auto-resets when target is lost and reacquired

### ML Signal Classification

An embedded `RandomForestClassifier` (trained on 20-dimensional features) rejects WiFi/Bluetooth and triggers DOA only on UAV/RC-controller signals.

### Broadside Calibration

Automatically measures and removes:
- Hardware phase offset between RX1 and RX2
- RSSI gain mismatch between channels
- One-time setup: place signal source at θ = 0° and run `--calibrate`

### Live Radar Visualization

Real-time display showing:
- Polar gauge with needle and confidence cone
- Live spectrum plot (MUSIC/MVDR/DAS)
- Signal quality metrics panel
- Algorithm selection indicator

---

## DOA Algorithms

### Algorithm Selection Logic

The system automatically chooses the best algorithm based on SNR and channel coherence:

```
SNR ≥ 15 dB  AND  coherence ≥ 0.55  →  MUSIC (highest accuracy)
SNR ≥  8 dB  AND  coherence ≥ 0.55  →  MVDR
SNR ≥  3 dB                          →  Delay-and-Sum Beamforming
SNR ≥  0 dB  AND  coherence ≥ 0.55  →  Phase Interferometry
SNR ≥ −5 dB                          →  Gaussian Fit
SNR > 0                               →  RSSI Weighted Centroid
otherwise                             →  RSSI Maximum (fallback)
```

Override with `--force-algo <name>` for fixed-mode testing.

### Detailed Algorithm Descriptions

#### 1. RSSI Maximum (Last Resort)
- **Accuracy:** Binary (±45° only)
- **Use case:** Signal at noise floor
- **Computation:** Whichever channel has stronger RSSI wins
- **Confidence:** Based on RSSI difference (0 dB → 0%, ≥20 dB → 100%)

#### 2. RSSI Weighted Centroid (Weak Signal)
- **Accuracy:** Continuous, but saturates near the stronger channel
- **Use case:** Weak, incoherent signals
- **Method:** Power-weighted blend of nominal angles (−45°, +45°)
- **Requires:** RSSI spread ≥ 1 dB (rejects isotropic signals)

#### 3. Gaussian Curve Fit (Refined Peak)
- **Accuracy:** Sub-degree (fit-limited)
- **Use case:** SNR ≥ −5 dB
- **Method:** Fit Gaussian to DAS spectrum main lobe
- **Fallback:** Uses raw DAS peak if fit fails or scipy unavailable

#### 4. Phase Difference Interferometry (Fast & Direct)
- **Accuracy:** Excellent (<1° at 20 dB SNR)
- **Use case:** Coherent signals even at low SNR
- **Method:** Circular mean of per-sample cross-product phases
- **Formula:** `θ = arcsin(λ·Δφ / 2πd)`
- **Range:** Unambiguous within ±74.1° at d/λ = 0.52

#### 5. Delay-and-Sum Beamforming (Robust Scan)
- **Accuracy:** Good (~0.5° grid resolution, ~110° mainlobe)
- **Use case:** SNR ≥ 3 dB, any coherence
- **Method:** Steer virtual beam across full −90°…+90°, measure output power
- **Strength:** Numerically simple, always well-defined (no inversion needed)

#### 6. MVDR / Capon (Adaptive Nulling)
- **Accuracy:** Better than DAS (sharper nulls, suppressed sidelobes)
- **Use case:** SNR ≥ 8 dB with interference present
- **Method:** Minimize output power while maintaining unit gain in look direction
- **Safeguard:** Diagonal loading prevents numerical instability

#### 7. MUSIC (Subspace Method, Highest Accuracy)
- **Accuracy:** Highest (near-exact at high SNR)
- **Use case:** Excellent conditions (SNR ≥ 15 dB, coherence ≥ 0.55)
- **Method:** Eigendecomposition into signal/noise subspaces; peak from noise-subspace orthogonality
- **Limitation:** Single-source only (strict with 2 elements)
- **Advantage:** Extremely sharp spectral peak

### Algorithm Comparison Table

| Algorithm | Accuracy | Speed | Noise Robustness | Best For |
|-----------|----------|-------|------------------|----------|
| RSSI Maximum | Very coarse (binary) | Fastest | Excellent | Last resort |
| RSSI Weighted Centroid | Coarse (near-binary) | Very fast | Excellent | Weak incoherent |
| Gaussian Fit | Sub-degree | Medium | Moderate | Refined peaks |
| Phase Interferometry | Excellent (<1°) | Very fast | Coherence-gated | Clean signals |
| DAS Beamforming | Good (0.5° grid) | Fast | High | Robust scanning |
| MVDR | Better than DAS | Fast | SNR-gated | Interference rejection |
| MUSIC | Highest | Fast | SNR-gated | Excellent conditions |

---

## Signal Quality Metrics

Every processing cycle computes these quality indicators:

| Metric | Description | Range |
|--------|-------------|-------|
| **SNR** | Signal-to-noise eigenvalue ratio (dB) | −30 to +50 dB |
| **Correlation** | Normalized cross-correlation magnitude | 0 to 1 |
| **Phase Difference** | Circular mean of Δφ | ±π radians |
| **Phase Variance** | Coherence of phase across samples | 0 to 1 |
| **RSSI_left** | Mean power on RX1 channel | dBFS |
| **RSSI_right** | Mean power on RX2 channel | dBFS |
| **Signal Power** | Dominant eigenvalue − noise floor | Linear |
| **Noise Floor** | Average of minor eigenvalues | Linear |
| **Quality Score** | Composite metric (0–1) | 0 to 1 |

**Quality Score Formula:**
```
Q = 0.35·SNR_score + 0.30·phase_stability + 0.20·correlation + 0.15·RSSI_asymmetry
```

---

## Installation & Dependencies

### System Dependencies

```bash
sudo apt install python3-uhd python3-numpy python3-scipy python3-matplotlib
pip3 install scipy
```

### Python Packages Required

- `numpy`, `scipy` — numerical computing
- `matplotlib` — visualization
- `scikit-learn`, `joblib` — ML classifier (via RF_Classifier/)
- `uhd` — USRP hardware driver bindings

### Hardware Requirements

- **USRP B210** connected via USB 3.0
- **Must have ≥2 RX channels** (phase-based algorithms require simultaneous dual capture)
- **UHD driver installed** with Python bindings
- No Arduino, RF switch, or auxiliary hardware needed

---

## Usage Guide

### Standard Operation

```bash
# Default (2.4 GHz, adaptive algorithm, live plot)
python3 doa_drone_tracker.py

# Custom frequency and gain
python3 doa_drone_tracker.py --freq 2.44e9 --gain 50

# Fast Kalman response (quick-moving drone)
python3 doa_drone_tracker.py --kalman-process-noise 5.0 --kalman-measurement-noise 2.0

# Force specific algorithm (for testing)
python3 doa_drone_tracker.py --force-algo music
python3 doa_drone_tracker.py --force-algo mvdr
python3 doa_drone_tracker.py --force-algo phase_interferometry
python3 doa_drone_tracker.py --force-algo beamforming

# Headless / SSH (no matplotlib)
python3 doa_drone_tracker.py --no-plot

# Debug mode (show raw classifier output per block)
python3 doa_drone_tracker.py --debug

# List detected USRP devices
python3 doa_drone_tracker.py --list-devices

# Target specific B210 by serial number
python3 doa_drone_tracker.py --args "serial=XXXXXXXX"
```

### Full Argument Reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--freq` | 2.4e9 | Centre frequency (Hz) |
| `--rate` | 20e6 | Sample rate (Sps) |
| `--gain` | 40.0 | RX gain (dB) |
| `--bandwidth` | = rate | Analog filter width (Hz) |
| `--antenna` | RX2 | Port name for both channels |
| `--args` | — | Extra UHD device arguments |
| `--nsamps` | 200,000 | Samples per classification block |
| `--avg` | 3 | Blocks accumulated per DOA update |
| `--spacing` | 0.065 | Antenna spacing (metres) |
| `--force-algo` | — | Override algorithm selector |
| `--kalman-process-noise` | 1.0 | Kalman q (deg²/s) — increase for faster tracking |
| `--kalman-measurement-noise` | 5.0 | Kalman R std (deg) — increase for smoother output |
| `--calibrate` | — | Run broadside calibration and exit |
| `--calibrate-blocks` | 20 | Blocks used during calibration |
| `--calibration-file` | doa_calibration.json | Path to calibration file |
| `--no-plot` | — | Disable matplotlib window |
| `--min-confidence` | 0.5 | Minimum classifier confidence (0–1) |
| `--debug` | — | Print all classifier outputs |
| `--verbose` | — | Enable DOA engine DEBUG logging |

### Console Output Example

```
+29.99°  algo=music  conf=0.92  SNR=+23.0dB  Δφ=+93.62°  coh=0.990  RSSI[L,R]=(-42.1,-41.8)dBFS  class=UAV
```

---

## Calibration

### Why Calibrate?

Two systematic hardware errors accumulate over time:
1. **Phase offset** — cable/PCB trace length mismatch between RX1 and RX2
2. **RSSI bias** — gain mismatch between LNA/IF chains

### Calibration Procedure

1. **Place a 2.4 GHz signal source directly in front of the array** (θ = 0°, broadside position)
2. **Run calibration:**
   ```bash
   python3 doa_drone_tracker.py --calibrate
   ```
3. **Wait for completion** — captures 20 blocks, computes mean offsets, saves `doa_calibration.json`

### Calibration File Format

```json
{
  "phase_offset_rad": 0.0412,
  "rssi_offset_left_db": -0.34,
  "rssi_offset_right_db": 0.34,
  "iq_phase_imbalance_rad": 0.0,
  "calibration_timestamp": 1720000000.0,
  "num_blocks_used": 20,
  "status": "calibrated"
}
```

**Notes:**
- Loaded automatically at startup
- After 24 hours, status changes to `"stale"` (warning printed, but offsets remain active)
- Re-calibrate after physical antenna repositioning

---

## Architecture

### Processing Pipeline

```
RF Signal (2.4 GHz)
    ↓
USRP B210 Dual-Channel Capture (RX1, RX2)
    ↓
IQ Sample Blocks (complex64, 200k samples per block)
    ↓
Signal Classification (RandomForest: UAV? WiFi? Other?)
    ↓
[Accept UAV/UAV_Controller if confidence ≥ threshold]
    ↓
Block Accumulation (concatenate 3 blocks for stability)
    ↓
Calibration Correction (phase offset, RSSI bias removal)
    ↓
Signal Quality Metrics (SNR, coherence, phase variance)
    ↓
Adaptive Algorithm Selection (MUSIC → MVDR → ... → RSSI_Max)
    ↓
DOA Algorithm Execution (angle + confidence + spectrum)
    ↓
Kalman Filter (temporal smoothing)
    ↓
DOAResult (console + JSON + live plot)
```

### Project Directory Structure

```
DOA algo/
├── doa_drone_tracker.py          # Main entry point (run this)
├── doa_calibration.json          # Created by --calibrate
├── README.md                      # This file
├── RF_Classifier/                # ML classifier (external import)
│   ├── utils.py
│   └── models/
│       └── model.pkl
└── doa/                          # Core DOA engine package
    ├── __init__.py
    ├── config.py                 # Configuration dataclasses
    ├── utils.py                  # DOAResult, SignalQuality dataclasses
    ├── engine.py                 # Main DOA orchestrator
    ├── selector.py               # Algorithm selection logic
    ├── steering_vectors.py       # Array manifold computation
    ├── covariance.py             # Covariance + eigenvalue decomposition
    ├── phase_processing.py       # Phase difference & interferometry
    ├── confidence.py             # Quality metrics & PSLR confidence
    ├── calibration.py            # Calibration manager
    ├── kalman_tracker.py         # Kalman filter
    ├── visualization.py          # Real-time plotting
    └── algorithms/               # DOA algorithm implementations
        ├── __init__.py
        ├── rssi_max.py
        ├── weighted_centroid.py
        ├── gaussian_fit.py
        ├── phase_interferometry.py
        ├── beamforming.py
        ├── mvdr.py
        └── music.py
```

---

## Troubleshooting

### Common Issues

| Problem | Diagnosis | Solution |
|---------|-----------|----------|
| **USRP not detected** | `--list-devices` shows nothing | Check USB 3.0 connection; reinstall `python3-uhd` |
| **`ImportError: No module named uhd`** | UHD bindings missing | `sudo apt install python3-uhd` |
| **USRP open fails (5/5 retries)** | B210 still enumerating firmware | Wait 10 seconds after plugging in; retry |
| **`ERROR: USRP has fewer than 2 RX channels`** | Using single-channel SDR | This pipeline requires USRP B210 specifically |
| **Model load error at startup** | `models/model.pkl` missing or corrupted | Verify `RF_Classifier/models/model.pkl` exists |
| **`ModuleNotFoundError: utils` or `feature_extractor`** | Path resolution mismatch | Run from repository root: `cd .. && python3 DOA\ algo/doa_drone_tracker.py` |
| **No direction detected (blank display)** | Classifier never accepts any block | Run with `--debug` to see classifier labels/probabilities |
| **Angle jumps rapidly** | Low SNR/coherence causing algorithm switches | Watch the `algo=` field in console output; consider improving antenna placement |
| **Consistently offset direction** | Uncalibrated or stale hardware offset | Run `--calibrate` with signal source at θ=0° |
| **RSSI saturation (clipped)** | Receiver overdriven by strong signal | Lower `--gain` or move away from interference source |
| **Unstable/multipath-corrupted angle** | Indoor reflections creating blurred spectrum | Move outdoors or away from metal/reflective surfaces; lower `--min-confidence` to force robustness |

### Debug Mode

```bash
python3 doa_drone_tracker.py --debug
```

Prints raw classifier output for every block, useful for understanding detection failures.

---

## Performance & Limitations

### Indoor / Office Environment Effects

⚠️ **Multipath & reflections** not explicitly modelled — all algorithms assume single dominant plane-wave arrival.

**What this means:**
- Strong wall/furniture reflections can pull DOA estimate away from true direct path
- Spectral peak may be blurred or split (reduces PSLR-based confidence)
- Kalman filter helps but cannot eliminate multipath-induced bias

**Mitigations:**
- Operate outdoors when possible
- Use `--min-confidence` to gate on high-quality estimates
- Watch PSLR-based confidence metric in output

### Phase Range Ambiguity

At d/λ = 0.52, the phase interferometry and phase-based algorithms (MVDR, MUSIC) are unambiguous only within **±74.1°**. Signals arriving from beyond this range are:
- Flagged with `ambiguous=True` in output
- Clamped to ±74.1° boundary
- Often demoted to coarser algorithms (DAS, RSSI-based)

### Single-Source Limitation

MUSIC (the highest-accuracy algorithm) strictly supports one dominant source at a time. With only 2 antenna elements:
- Cannot simultaneously resolve 2+ drones with separate bearings
- Would require ≥3 simultaneous phase-coherent channels for true multi-source MUSIC

### Noise Floor & SNR

SNR is computed from eigenvalue decomposition of the 2×2 covariance matrix:
```
SNR_dB = 10·log10(λ_dominant / λ_noise)
```

- Minimum reported SNR: −30 dB (floored to avoid −∞)
- Typical "usable" threshold: SNR ≥ −5 dB
- Best accuracy: SNR ≥ 15 dB + coherence ≥ 0.55 (MUSIC conditions)

### Resolution vs. Array Size

A 2-element array at d/λ = 0.52 provides:
- **~0.5° grid resolution** in DAS/MVDR/MUSIC spectral scans
- **~1° mainlobe width at 3dB** (FWHM), actual resolution ~110° due to small aperture
- Sub-degree refinement via Gaussian fit or phase interferometry on clean signals

Finer resolution would require:
- More antenna elements (4, 8, 16+), or
- Tighter element spacing (narrower d/λ, but reduced unambiguous range)

---

## Future Improvements

### Software-Only Enhancements (No Hardware Change)

- [ ] IQ phase-imbalance estimation (code path exists but not used)
- [ ] Antenna radiation-pattern correction for RSSI-based algorithms
- [ ] Particle filtering for nonlinear/abrupt motion
- [ ] Root-MUSIC or ESPRIT (polynomial-rooting DOA)
- [ ] AOA + RSSI sensor fusion (blend multiple algorithms instead of switching)

### Hardware-Required Enhancements

- [ ] Multi-element array (4–8 elements) for better resolution & sidelobe control
- [ ] Multi-node triangulation/TDOA for geographic localization
- [ ] True multi-source MUSIC (requires ≥ num_sources + 1 elements)
- [ ] Hardware beam steering / phased-array RF front-end

---

## Technical Reference

### Mathematical Foundations

#### Covariance & Eigenvalue SNR

```
R = (1/L)·X·X^H + δ·I        where X = [x1; x2] (2×L IQ matrix)
λ₀ ≥ λ₁ = eigenvalues(R)
SNR = (λ₀ − λ₁) / λ₁
SNR_dB = 10·log₁₀(SNR)
```

#### Phase Difference Interferometry

```
Δφ = ∠⟨x₂·x₁*⟩           (circular mean, per-sample cross-product phasor)
θ = arcsin(λ·Δφ / 2πd)
Unambiguous range: ±arcsin(λ / 2d)
```

#### Steering Vector (Array Manifold)

```
a(θ) = [1,  exp(j·2π·d·sin(θ)/λ)]ᵀ
```

Used by DAS, MVDR, MUSIC, and Gaussian fit (via DAS).

#### Kalman Filter State-Space (Constant Velocity)

```
State: x = [θ (deg), θ̇ (deg/s)]

Process:  x[k+1] = F·x[k] + w[k],   w ~ N(0, Q)
          F = [[1, dt], [0, 1]]

Observation: z[k] = [1, 0]·x[k] + v[k],   v ~ N(0, R)
```

Tunable via `--kalman-process-noise` (Q) and `--kalman-measurement-noise` (R).

### Output JSON Format (Per Cycle)

```json
{
  "timestamp": 1720000000.123,
  "algorithm_used": "music",
  "raw_angle": 29.995,
  "filtered_angle": 29.998,
  "confidence": 0.918,
  "phase_difference": 0.5236,
  "phase_variance": 0.0041,
  "correlation": 0.990,
  "RSSI_left": -42.1,
  "RSSI_right": -41.8,
  "SNR": 23.0,
  "signal_power": 0.00312,
  "noise_floor": 0.00001,
  "calibration_status": "calibrated",
  "target_detected": true,
  "classifier": "UAV",
  "quality_score": 0.847
}
```

### Default Configuration Values

| Parameter | Default | Notes |
|-----------|---------|-------|
| Centre frequency | 2.4 GHz | ISM band for UAV controllers |
| Sample rate | 20 Msps | Bandwidth for typical drone signals |
| RX gain | 40 dB | Front-end amplification |
| Samples/block | 200,000 | ~10 ms at 20 Msps |
| Blocks averaged | 3 | ~30 ms per DOA update |
| Antenna spacing | 6.5 cm | Provides d/λ = 0.52 at 2.4 GHz |
| Kalman q | 1.0 deg²/s | Moderate tracking speed |
| Kalman R | 5.0 deg | Moderate smoothing |
| Min classifier confidence | 0.5 | 50% acceptance threshold |
| Diagonal loading | 1e-4 | Numerical stability for MVDR/MUSIC |
| Min coherence (phase methods) | 0.55 | Gate for phase-based algorithms |

---

## Contact & Support

For issues or questions:
1. Check the [Troubleshooting](#troubleshooting) section above
2. Run `--debug` mode to inspect classifier decisions
3. Verify calibration is fresh (`doa_calibration.json` age < 24h)
4. Test with `--force-algo` to rule out algorithm selection issues

---

**Last Updated:** 2026-01-20  
**Status:** Fully functional — 7 algorithms, Kalman filtering, live visualization, adaptive selection
