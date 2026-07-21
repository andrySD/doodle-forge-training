# doodle-forge-training

Training pipeline for the [Doodle Forge](https://github.com/andrySD/doodle-forge) Quick Draw classifier (25 classes).

Trains a small CNN on [Google Quick Draw](https://github.com/googlecreativelab/quickdraw-dataset) data, mixes in synthetic geometric strokes, and exports a float32 TFLite model for the Flutter app.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train locally

```bash
python train_doodle_forge_25.py
```

On first run, category `.npy` files are downloaded into `data/` (not committed to git). Outputs are written to `output/`:

- `quickdraw_model.tflite`
- `labels.txt`
- `best_model.keras`
- `confusion_matrix.npy`

Copy the TFLite model and labels into the Flutter app:

```text
doodle-forge/assets/recognition_model/quickdraw_model.tflite
doodle-forge/assets/recognition_model/labels.txt
```

## Google Colab

Open `colab/train_doodle_forge_25.ipynb` for a notebook workflow with optional GPU.

## Classes

See `labels_25.txt` for the 25-class label order. It must match `assets/recognition_model/labels.txt` in the Flutter repo.
