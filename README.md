# SDR RF Signal Classifier — Avian Aerospace

Real-time RF signal detection and classification platform built around a **USRP B210** software-defined radio. Classifies 2.4 GHz captures into **WiFi / Bluetooth / UAV / UAV_Controller** using a Random Forest model trained on hand-crafted time- and frequency-domain features, with parallel detection bands at **433 MHz** and **915 MHz** for RC telemetry.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Backend (server.py)           │
│  REST endpoints + WebSocket broadcaster                  │
│  Spawns & monitors detector subprocesses                 │
└────────────┬───────────────────────────────┬────────────┘
             │                               │
   ┌─────────▼──────────┐         ┌──────────▼─────────┐
   │  Band Detectors     │         │  ML Training Stack  │
   │  ─────────────────  │         │  ─────────────────  │
   │  2.4ghz.py          │         │  dataset_loader.py  │
   │  searching915.py    │         │  feature_extractor.py│
   │  rc_detector_433.py │         │  train.py           │
   │  Direction.py (DOA) │         │  predict.py         │
   └─────────────────────┘         └─────────────────────┘
             │
   ┌─────────▼──────────┐
   │  USRP B210 SDR     │
   │  UHD Python Bindings│
   └─────────────────────┘
```

---

## Hardware Requirements

| Component | Specification |
|-----------|--------------|
| SDR       | Ettus Research USRP B210 |
| Interface | USB 3.0 (required for 4 MHz+ bandwidth) |
| OS        | Linux (Ubuntu 20.04/22.04 recommended) |
| UHD       | 4.x (install via `sudo apt install uhd-host python3-uhd`) |

---

## Software Requirements

- Python 3.10 or 3.11 (NumPy 1.x — see note below)
- UHD Python bindings (`python3-uhd`)

> **NumPy Version Notice:** The UHD bindings are incompatible with NumPy 2.x. Use `pip install "numpy<2.0"` inside your virtual environment.

---

## Project Structure

```
RF_Classifier/
├── files/                          # Main project package
│   ├── server.py                   # FastAPI backend — REST + WebSocket
│   ├── backend.py                  # Alternate minimal WebSocket server
│   │
│   ├── 2.4ghz.py                  # 2.4 GHz live classifier (WiFi/BT/UAV)
│   ├── searching915.py             # 915 MHz telemetry burst detector
│   ├── rc_detector_433.py          # 433 MHz RC transmitter detector
│   ├── Direction.py               # Direction-of-Arrival (DOA) drone tracker
│   │
│   ├── train.py                    # ML training pipeline
│   ├── predict.py                  # Inference on .mat files or live signals
│   ├── feature_extractor.py        # 20-feature waveform → feature vector
│   ├── dataset_loader.py           # CARDRF .mat HDF5 reader
│   ├── utils.py                    # Paths, signal normalization, model I/O
│   │
│   ├── models/
│   │   └── model.pkl               # Trained Random Forest bundle
│   ├── reports/
│   │   ├── classification_report_test.txt
│   │   ├── classification_report_validation.txt
│   │   ├── confusion_matrix_test.png
│   │   └── confusion_matrix_validation.png
│   └── requirements.txt
│
├── feature_extractor.py            # (mirror — same as files/)
└── utils.py                        # (mirror — same as files/)
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/Maroofshaikh43/SDR-Software-Defined-Radio-.git
cd SDR-Software-Defined-Radio-

# Create a virtual environment (Python 3.10 or 3.11 recommended)
python3 -m venv .venv
source .venv/bin/activate

# Install Python dependencies
pip install -r files/requirements.txt

# Install UHD system package (for USRP B210 hardware)
sudo apt install uhd-host python3-uhd
```

---

## Configuration

Open `files/utils.py` and update `DATASET_ROOT` to point at your local CARDRF copy:

```python
DATASET_ROOT = os.path.expanduser("~/Downloads/CARDRF/CARDRF")
```

Expected CARDRF layout:

```
~/Downloads/CARDRF/CARDRF/LOS/Train/WIFI/<device>/*.mat
~/Downloads/CARDRF/CARDRF/LOS/Train/BLUETOOTH/<device>/*.mat
~/Downloads/CARDRF/CARDRF/LOS/Train/UAV/<device>/*.mat
~/Downloads/CARDRF/CARDRF/LOS/Train/UAV_Controller/<device>/*.mat
~/Downloads/CARDRF/CARDRF/LOS/Test/...
```

---

## Usage

### 1. Train the classifier

```bash
cd files/

# Full training run
python train.py

# Quick smoke test (limit files per class)
python train.py --max-files 20

# Custom dataset path and more trees
python train.py --dataset-root /path/to/CARDRF/CARDRF --n-estimators 300
```

Outputs:
- `models/model.pkl` — bundled `{model, label_encoder, feature_names}`
- `reports/classification_report_validation.txt`
- `reports/confusion_matrix_validation.png`
- `reports/classification_report_test.txt` (if CARDRF Test/ split is present)
- `reports/confusion_matrix_test.png`

### 2. Classify a recording

```bash
python files/predict.py path/to/recording.mat
python files/predict.py rec1.mat rec2.mat rec3.mat
```

### 3. Start the real-time detection backend

```bash
cd files/
python server.py
# API available at http://localhost:8000
```

API endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/start/{detector}` | Start a detector (`915`, `433`, `24`, `direction`) |
| `POST` | `/api/stop/{detector}` | Stop a running detector |
| `GET`  | `/api/status` | System status, USRP health, bearing |
| `GET`  | `/api/detections` | Detection history |
| `DELETE` | `/api/detections` | Clear detection history |
| `WS`   | `/ws` | Live events: logs, detections, bearing updates |

### 4. Detector scripts (standalone)

```bash
# 2.4 GHz (WiFi / Bluetooth / UAV / UAV_Controller)
python files/2.4ghz.py

# 915 MHz ISM band telemetry burst detection
python files/searching915.py

# 433 MHz RC transmitter detection
python files/rc_detector_433.py

# Direction-of-Arrival tracking (requires 2.4 GHz active)
python files/Direction.py
```

---

## Detection Bands

| Band | Script | Frequency | Target |
|------|--------|-----------|--------|
| 2.4 GHz | `2.4ghz.py` | 2400 MHz | WiFi / BT / UAV / UAV_Controller |
| 915 MHz | `searching915.py` | 915 MHz | UAV telemetry bursts (ISM) |
| 433 MHz | `rc_detector_433.py` | 433.92 MHz | RC controllers |
| DOA | `Direction.py` | 2400 MHz | Drone bearing / direction finding |

---

## Feature Extraction

Each 5M-sample waveform is reduced to a **20-element feature vector**:

**Time Domain (11 features)**
`mean`, `median`, `variance`, `std`, `rms`, `peak`, `peak_to_peak`, `energy`, `zero_crossing_rate`, `skewness`, `kurtosis`

**Frequency Domain (9 features)**
`fft_peak`, `fft_mean`, `fft_energy`, `spectral_centroid`, `spectral_bandwidth`, `dominant_frequency`, `spectral_entropy`, `psd_mean`, `psd_max`

---

## Model Performance

### Validation Split (20% hold-out)

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| UAV_Controller | 1.00 | 1.00 | 1.00 | 9 |
| WiFi | 1.00 | 1.00 | 1.00 | 141 |
| **Accuracy** | | | **1.00** | **150** |

### CARDRF Test Split

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| UAV_Controller | 1.00 | 0.69 | 0.82 | 855 |
| WiFi | 0.53 | 1.00 | 0.69 | 300 |
| **Accuracy** | | | **0.77** | **1155** |

---

## Confusion Matrices

| Validation | Test |
|------------|------|
| ![Validation](files/reports/confusion_matrix_validation.png) | ![Test](files/reports/confusion_matrix_test.png) |

---

## WebSocket Protocol

**Server → Client messages:**

```json
{"type": "log",       "line": "...", "timestamp": "...", "detector": "24"}
{"type": "detection", "data": {"timestamp": "...", "frequency": 2400.0, "prediction": "UAV", "confidence": 87.3, "rssi": -65.2}}
{"type": "bearing",   "angle": 142.5, "rssi": -62.0, "timestamp": "..."}
{"type": "usrp",      "connected": true}
{"type": "status",    "detector": "24", "running": true, "pid": 12345}
{"type": "heartbeat", "status": {...}}
{"type": "done",      "detector": "24"}
```

---

## Roadmap

- [x] Random Forest baseline (Stage 1: top-level class)
- [x] FastAPI + WebSocket real-time backend
- [x] 433 / 915 MHz burst detectors
- [x] Direction-of-Arrival (DOA) radar display
- [ ] Wire real sample rate from `XInc` metadata for accurate Hz values
- [ ] NLOS dataset and Stage 2 per-device classification
- [ ] XGBoost and 1D CNN classifiers
- [ ] Real-time USRP B210 streaming pipeline with windowing
- [ ] Frontend dashboard (React / Svelte)

---

## Dataset

This project uses the **CARDRF** dataset for training.

> CARDRF is a comprehensive dataset of 2.4 GHz RF captures across WiFi, Bluetooth, UAV, and UAV Controller device classes, recorded under Line-of-Sight (LOS) and Non-Line-of-Sight (NLOS) conditions.

---

## License

This project is proprietary to **Avian Aerospace**. All rights reserved.

---

*Built with the Ettus Research USRP B210, UHD, FastAPI, scikit-learn, and NumPy.*
