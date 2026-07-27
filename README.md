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

## Colab / Kaggle / local notebook

Open `colab/train_doodle_forge_25.ipynb` for the accuracy-first GPU workflow:

- Quick Draw **simplified vector** strokes → Flutter-like 64×64 rasterization
- SE-ResNet-50 float32 TFLite export (`[1,64,64,1] → [1,25]`, ~100–120 MB)
- Start with `SMOKE_TEST=True` (default), confirm train/val rise together, then set `SMOKE_TEST=False` for the full run
- Per-class TFRecords are **interleaved** so every batch sees many of the 25 classes (fixes the old ~4-class block reader)

Paths auto-detect the runtime:

| Runtime | Cache / outputs |
|---|---|
| **Colab** | `/content/...` or Google Drive if `USE_DRIVE_CACHE=True` |
| **Kaggle** | `/kaggle/working/doodle_forge_training` (Settings: GPU + **Internet ON**) |
| **Local** | `local_run/` in the repo root (gitignored) |

Checkpoints and metrics are written under `output/<PIPELINE_VERSION>/` (currently `v2-class-balanced`). **Do not resume** unversioned `output/best_se_resnet50.keras` files from before this fix — they were trained on class-blocked streams and are incompatible with the current pipeline.

**Smoke acceptance before a full run:** class-diversity audit shows 25/25 classes; `val_accuracy` should climb across smoke epochs; clean train≈val (not a fake ~95% train vs ~35% val gap).

On Kaggle, to reuse downloads across sessions: save the working folder as a Dataset and set `KAGGLE_INPUT_CACHE` to its `/kaggle/input/...` path.

Notebook **cell outputs are stripped from git** with [`nbstripout`](https://github.com/kynan/nbstripout) (`.gitattributes`). After cloning once:

```bash
pip install nbstripout
nbstripout --install --attributes .gitattributes
```

**Note:** the export is **not** drop-in compatible with the current Flutter app (still hardcoded to 28×28). Migrate `canvas_preprocessor.dart` and `quickdraw_classifier.dart` before replacing assets. Keep polarity `bg=0 / stroke=1`.

## Export TFLite locally (no retrain)

If training finished on RunPod/Colab but TFLite conversion hung, copy `best_se_resnet50.keras` into `local_run/output/v2-class-balanced/` (already gitignored) and run:

```bash
source .venv/bin/activate   # required — plain `python3` may not have TensorFlow
python export_tflite_from_checkpoint.py
```

Writes `quickdraw_model.tflite` + `labels.txt` next to the checkpoint.

RunPod checkpoints are Keras **2.15**; local TF **2.21** cannot `load_model` them directly (`keras.src.engine.functional`). The export script rebuilds the SE-ResNet-50 graph and loads weights from the `.keras` zip — no need to downgrade TensorFlow.

## Classes

See `labels_25.txt` for the 25-class label order. It must match `assets/recognition_model/labels.txt` in the Flutter repo.
