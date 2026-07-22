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

## Google Colab / local notebook

Open `colab/train_doodle_forge_25.ipynb` for the accuracy-first GPU workflow:

- Quick Draw **simplified vector** strokes → Flutter-like 64×64 rasterization
- SE-ResNet-50 float32 TFLite export (`[1,64,64,1] → [1,25]`, ~100–120 MB)
- Start with `SMOKE_TEST=True`, then set `SMOKE_TEST=False` for the full run

On **Colab**, cache/outputs go under `/content/...` (or Drive if enabled).  
On **local Jupyter**, paths auto-switch to `local_run/` in the repo root (gitignored). Run the notebook from the repo root or `colab/`.

**Note:** the Colab export is **not** drop-in compatible with the current Flutter app (still hardcoded to 28×28). Migrate `canvas_preprocessor.dart` and `quickdraw_classifier.dart` before replacing assets. Keep polarity `bg=0 / stroke=1`.

## Classes

See `labels_25.txt` for the 25-class label order. It must match `assets/recognition_model/labels.txt` in the Flutter repo.
