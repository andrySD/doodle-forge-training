# doodle-forge-training

Training pipeline for the [Doodle Forge](https://github.com/andrySD/doodle-forge) Quick Draw classifier (25 classes).

Trains **SE-ResNet-50** on [Google Quick Draw](https://github.com/googlecreativelab/quickdraw-dataset) **simplified vector** strokes, rasterized to **64×64** (Flutter-like Bresenham, polarity `bg=0 / stroke=1`), and exports a float32 TFLite model (`[1,64,64,1] → [1,25]`, ~100–120 MB).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train (Colab / Kaggle / local Jupyter)

Open `colab/train_doodle_forge_25.ipynb`:

- Start with `SMOKE_TEST=True` (default), confirm train/val rise together, then set `SMOKE_TEST=False` for the full run
- Per-class TFRecords are **interleaved** so every batch sees many of the 25 classes

Paths auto-detect the runtime:

| Runtime | Cache / outputs |
|---|---|
| **Colab** | `/content/...` or Google Drive if `USE_DRIVE_CACHE=True` |
| **Kaggle** | `/kaggle/working/doodle_forge_training` (Settings: GPU + **Internet ON**) |
| **Local** | `local_run/` in the repo root (gitignored) |

Checkpoints and metrics are written under `local_run/output/<PIPELINE_VERSION>/` (currently `v2-class-balanced`). **Do not resume** unversioned checkpoints from before the class-balanced pipeline — they used class-blocked streams.

**Smoke acceptance before a full run:** class-diversity audit shows 25/25 classes; `val_accuracy` should climb across smoke epochs; clean train≈val (not a fake ~95% train vs ~35% val gap).

On Kaggle, to reuse downloads across sessions: save the working folder as a Dataset and set `KAGGLE_INPUT_CACHE` to its `/kaggle/input/...` path.

Notebook **cell outputs are stripped from git** with [`nbstripout`](https://github.com/kynan/nbstripout) (`.gitattributes`). After cloning once:

```bash
pip install nbstripout
nbstripout --install --attributes .gitattributes
```

Copy exported artifacts into the Flutter app:

```text
doodle-forge/assets/recognition_model/quickdraw_model.tflite
doodle-forge/assets/recognition_model/labels.txt
```

Update `canvas_preprocessor.dart` and `quickdraw_classifier.dart` for **64×64** input before replacing assets.

## Export TFLite locally (no retrain)

If training finished on RunPod/Colab but TFLite conversion hung, copy `best_se_resnet50.keras` into `local_run/output/v2-class-balanced/` and run:

```bash
source .venv/bin/activate   # required — plain `python3` may not have TensorFlow
python export_tflite_from_checkpoint.py
```

Writes `quickdraw_model.tflite` + `labels.txt` next to the checkpoint.

RunPod checkpoints are Keras **2.15**; local TF **2.21** cannot `load_model` them directly (`keras.src.engine.functional`). The export script rebuilds the SE-ResNet-50 graph and loads weights from the `.keras` zip — no need to downgrade TensorFlow.

## Classes

See `labels_25.txt` for the 25-class label order. It must match `assets/recognition_model/labels.txt` in the Flutter repo.
