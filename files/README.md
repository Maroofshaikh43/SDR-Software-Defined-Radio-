# RF Signal Classifier (CARDRF, Stage 1)

Classifies 2.4 GHz RF captures into **WiFi / Bluetooth / UAV / UAV_Controller**
using classical ML (Random Forest baseline) on hand-crafted time- and
frequency-domain features, as a stepping stone toward a real-time USRP B210
pipeline.

## Setup

```bash
pip install -r requirements.txt
```

Update `DATASET_ROOT` in `utils.py` (or pass `--dataset-root`) to point at
your local copy of CARDRF:

```
~/Downloads/CARDRF/CARDRF/LOS/Train/<WIFI|BLUETOOTH|UAV|UAV_Controller>/<device>/*.mat
~/Downloads/CARDRF/CARDRF/LOS/Test/...
```

`__MACOSX` folders and `.DS_Store` files are ignored automatically.

## Files

| File                   | Purpose                                                             |
|------------------------|----------------------------------------------------------------------|
| `utils.py`             | Paths, class map, signal normalization, model save/load, logging   |
| `dataset_loader.py`    | Walks CARDRF folders, reads `Channel_1/Data` from each `.mat` (HDF5)|
| `feature_extractor.py` | Converts a 5M-sample waveform into a ~20-feature vector             |
| `train.py`             | Builds the feature matrix, trains Random Forest, saves reports      |
| `predict.py`           | Loads `model.pkl` and classifies new `.mat` files                    |

## Train

```bash
python train.py
# or, for a quick smoke test on a handful of files per split:
python train.py --max-files 20
```

Outputs:
- `models/model.pkl` — bundled `{model, label_encoder, feature_names}`
- `reports/classification_report_validation.txt`, `reports/confusion_matrix_validation.png`
- (if CARDRF's own Test/ split is found) the same two files suffixed `_test`

## Predict

```bash
python predict.py path/to/some_recording.mat
```

## Known TODOs / simplifications in this skeleton

- **Sample rate**: `feature_extractor.extract_features` defaults to
  `sample_rate=1.0` for the frequency-domain features (spectral centroid,
  dominant frequency, etc. come out in *cycles/sample* rather than Hz).
  Wire through the real sample rate from each recording's `Channel_1/XInc`
  metadata (`sample_rate = 1 / XInc`) for physically meaningful Hz values.
- **NLOS/UAV** data and **Stage 2** (per-device classification within each
  class) are not wired up yet — the loader currently only walks `LOS/Train`
  and `LOS/Test`.
- **Real-time USRP B210 pipeline**: `predict.predict_signal()` is the hook
  point for live windowed samples once the SDR capture/windowing code exists.
- Only Random Forest is implemented; XGBoost and 1D CNN are the next
  planned phases per the project roadmap.
