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
