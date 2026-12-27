# Doodle Forge Training

Training pipeline for the [Doodle Forge](https://github.com/andrySD/doodle-forge) doodle classifier. It converts Google Quick Draw simplified vector strokes into 64×64 rasterized sketches, trains a custom SE-ResNet-50 with TensorFlow/Keras, and exports a calibrated float32 TFLite model (`[1, 64, 64, 1]` → `[1, 25]`) for the Flutter app.

This README is written as an engineering case study: it explains what the pipeline does, why its main technical decisions were made, what is verified in the repository, and what is not measured. It also contains everything needed to set up, run, export, and contribute to the project.

## Overview and Problem

Doodle Forge classifies sketches into 25 fixed classes listed in [`labels_25.txt`](labels_25.txt). The training data comes from the [Google Quick Draw Dataset](https://github.com/googlecreativelab/quickdraw-dataset) simplified vector strokes, downloaded at runtime from Google Cloud Storage; no dataset files are committed to this repository.

The first version of this pipeline (`train_doodle_forge_25.py`, commit `a53f73f`) trained a small three-convolution CNN on 28×28 grayscale Quick Draw numpy bitmaps, mixed in synthetic geometric shapes, split data with `train_test_split` after loading everything into memory, and exported TFLite directly from the script or notebook. Issue [#1](https://github.com/andrySD/doodle-forge-training/issues/1) documented the production-accuracy concerns behind the rewrite: a domain gap between Quick Draw bitmaps and real Flutter canvas strokes, limited augmentation, missing actionable confusion reporting, no confidence calibration, and no reproducible, resumable workflow for long GPU runs.

PR [#2](https://github.com/andrySD/doodle-forge-training/pull/2) (squashed as commit `1d9a0b1`) replaced that pipeline with the current design. The main engineering concerns now are:

- **Preprocessing parity with the Flutter app.** Training uses vector strokes rasterized by a Flutter-like bounding-box fit, margin, and Bresenham line drawer at 64×64 with background `0` and stroke `1`.
- **Reliable data feeding.** A deterministic `key_id`-based split, per-class TFRecord shards, cache-completeness validation, and an interleaved `tf.data` stream prevent the class-blocked reader behavior that makes validation accuracy look unrelated to training accuracy.
- **Honest evaluation and calibration.** A held-out test split, top-1/top-3/macro-F1 metrics, confusion pairs, and validation-only temperature scaling are part of the pipeline rather than an afterthought.
- **Portable model export.** A checkpoint saved on one runtime can be converted to float32 TFLite on another without downgrading TensorFlow, with automated shape and Keras/TFLite parity checks.

The repository is intentionally small: one notebook is the interactive training driver, and one standalone Python script is the local, CPU-friendly export path.

## Key Capabilities

- **64×64 vector rasterization** from Quick Draw simplified NDJSON with bounding-box fit, margin 4, Bresenham strokes, stroke width 1, and polarity `background = 0 / stroke = 1`.
- **Rasterization validity check** (`polarity_ok`) that rejects images with excessive border ink or almost no ink.
- **Deterministic split** derived from `MD5(SEED:key_id)` into train/validation/test buckets before writing TFRecords, independent of download order or runtime.
- **Resumable per-class TFRecord cache** tagged with the sample budget (`n{samples}`), with a `counts.json` sidecar and a 95% completeness guard before reuse.
- **Class-balanced streaming dataset** using `Dataset.interleave` across all 25 class files, shuffle buffers, parallel map/prefetch, and a fail-fast diversity audit (25/25 classes seen; at least 12 unique classes in every audited batch).
- **Conservative, domain-aware augmentation:** rotation, zoom, translation, morphological thickening, and Gaussian noise, skipping geometric augmentation on about 30% of training images (about 16% end up fully untouched after the independent thickening and noise masks) so BatchNorm statistics track the evaluation domain.
- **Custom SE-ResNet-50 in Keras:** ResNet-50 bottleneck stages plus Squeeze-and-Excitation blocks built from TFLite-friendly layers, mixed-precision training, float32 logits, dropout, and a 200 MB model-size ceiling.
- **Stable optimization recipe:** AdamW (with Adam fallback), two-epoch warmup followed by cosine decay, label smoothing 0.05, early stopping on `val_accuracy`, and a smoke/full configuration switch.
- **Pipeline-versioned resume:** checkpoints carry `pipeline_meta.json`; resuming is allowed only when the saved pipeline version matches, which prevents loading incompatible pre-fix checkpoints.
- **Evaluation suite:** test-set classification report, top-1/top-3/macro-F1, recognized/unrecognized slices, normalized confusion matrix, top confusion pairs, and optional evaluation of real app doodles from `real_doodles/`.
- **Validation-only temperature calibration:** a single temperature is swept on validation NLL and wrapped in a Keras `TemperatureSoftmax` layer for export; it improves confidence calibration without changing argmax predictions.
- **Verified float32 TFLite export:** shape assertions (`[1, 64, 64, 1]` → `[1, 25]`), Keras-vs-TFLite argmax agreement check at a 0.99 threshold, and a standalone export script that recovers weights from Keras 2.x `.keras` archives under Keras 3.
- **Runtime portability:** automatic detection of Colab, Kaggle, and local Jupyter runtimes with appropriate writable cache locations, optional Google Drive cache, optional Kaggle input-dataset seeding, and `certifi`-backed HTTPS downloads.

## Technology Stack

| Technology | Role in this project | Engineering rationale |
| --- | --- | --- |
| TensorFlow / Keras | Model construction, training, evaluation, TFLite conversion | The deployment target is a TFLite model consumed by Flutter; staying within TensorFlow/Keras keeps training and export in one ecosystem and allows a direct `TFLiteConverter.from_keras_model` path. |
| TensorFlow Lite | On-device inference format | Float32 TFLite fits the Flutter app requirement; the export path preserves float32 probabilities and verifies parity with Keras before shipping assets. |
| Custom SE-ResNet-50 (Keras layers) | Classifier backbone | Deeper residual capacity than the original small CNN, with Squeeze-and-Excitation channel recalibration; implemented from scratch with standard layers so the graph converts cleanly to TFLite and contains no pretrained-weight dependency. |
| `tf.data` / TFRecord | Data pipeline | Streaming shards keep the 64×64 dataset out of RAM, and explicit interleaving across per-class files guarantees class diversity in batches. |
| NumPy | Rasterization, metrics, calibration math | Direct array operations for Bresenham rasterization, temperature NLL sweeps, and lightweight metric computations. |
| scikit-learn | Evaluation metrics | `top_k_accuracy_score`, `f1_score`, `classification_report`, and `confusion_matrix` provide standard, well-understood evaluation output. |
| Pillow | Optional real-doodle loading and rasterization previews | Minimal dependency for reading external PNG/JPEG doodles and converting them to the model input domain. |
| matplotlib | Training curves, histograms, confusion matrix | Visual diagnostics are written to the output directory (`curves.png`, `confusion_matrix.png`) for inspection alongside numeric metrics. |
| tqdm | Notebook progress bars | Progress feedback during TFRecord building; installed by the notebook's bootstrap cell (it is not listed in `requirements.txt`). |
| certifi | HTTPS CA bundle | Local macOS/Linux Python environments often lack usable system certificates for Google Cloud Storage; an explicit CA bundle makes dataset downloads reliable outside hosted notebooks. |
| `nbstripout` + `.gitattributes` | Git notebook hygiene | Strips notebook outputs before commit, keeping diffs reviewable and preventing run artifacts or local paths from leaking into the repository. |
| Google Colab / Kaggle / local Jupyter | Supported training runtimes | The notebook adapts storage paths and environment detection rather than requiring a specific GPU host; trained checkpoints can be exported later on any machine with TensorFlow. |
| Google Cloud Storage (Quick Draw) | External dataset source | Public `full/simplified` NDJSON files for the 25 categories are downloaded over HTTPS on first run and cached locally or in Drive/Kaggle storage. |

Supporting or development-only items: Python `venv`/`pip` for environment setup, Jupyter for local notebook execution, Git for version control. The project does not use a web framework, a database, a cloud deployment service, or a CI/CD provider. No application source in this repository runs outside the training/export workflow.

## Repository Layout

| Path | Purpose |
| --- | --- |
| [`colab/train_doodle_forge_25.ipynb`](colab/train_doodle_forge_25.ipynb) | Primary interactive training pipeline: runtime detection, download, rasterization, TFRecord construction, `tf.data` input, SE-ResNet-50, training, evaluation, calibration, TFLite export, and metrics persistence. |
| [`export_tflite_from_checkpoint.py`](export_tflite_from_checkpoint.py) | Standalone export CLI. Rebuilds the SE-ResNet-50 graph from `best_se_resnet50.keras` if Keras cannot deserialize it, writes `quickdraw_model.tflite` and `labels.txt`, and verifies inference parity. |
| [`labels_25.txt`](labels_25.txt) | Canonical ordered label list (25 classes). Must stay aligned with the Flutter app's `assets/recognition_model/labels.txt`. |
| [`requirements.txt`](requirements.txt) | Python dependency pins/lower bounds: TensorFlow, NumPy, scikit-learn, matplotlib, Pillow, certifi, nbstripout. |
| [`.gitattributes`](.gitattributes) | Configures `nbstripout` and the `ipynb` diff filter. |
| [`.gitignore`](.gitignore) | Excludes virtual environments, `.env`, `local_run/`, caches, and editor files. `local_run/` holds generated data, checkpoints, and exports. |
| `README.md` | This engineering overview and operating guide. |
| `LICENSE` | MIT license for this repository's code and documentation. |
| `CONTRIBUTING.md` | Contribution workflow, commit conventions, validation expectations, and issue/PR guidance. |
| `.github/ISSUE_TEMPLATE/` | Bug report and feature request templates plus issue template configuration. |

Generated at runtime and not committed: `local_run/` (local), `/content/doodle_forge_training` or Google Drive (Colab), and `/kaggle/working/doodle_forge_training` (Kaggle). See [Outputs and runtime paths](#outputs-and-runtime-paths).

## Architecture Overview

```mermaid
flowchart TD
    A["Quick Draw simplified NDJSON<br/>25 classes, Google Cloud Storage"] --> B["Idempotent downloader<br/>certifi HTTPS, .partial swap"]
    B --> C["Rasterizer<br/>bbox fit, margin 4, Bresenham<br/>64x64, bg=0 / stroke=1"]
    C --> D{"Polarity check<br/>border ink and total ink thresholds"}
    D -- "ok" --> E["Deterministic split<br/>MD5(SEED:key_id)"]
    D -- "skip" --> X["Rejected sample"]
    E --> F["Per-class TFRecord shards<br/>n{samples}, counts.json cache"]
    F --> G["tf.data interleave<br/>all 25 class files, block 8"]
    G --> H["Shuffle, parse, augment<br/>70% geometric, thicken, noise"]
    H --> I["SE-ResNet-50 training<br/>mixed_float16, AdamW, warmup + cosine"]
    I --> J["best_se_resnet50.keras"]
    J --> K["Test evaluation<br/>top-1, top-3, macro-F1, confusion"]
    J --> L["Validation temperature sweep<br/>NLL calibration"]
    L --> M["Calibrated export model<br/>TemperatureSoftmax, float32 TFLite"]
    K --> N["metrics.json, reports, plots"]
    M --> O["quickdraw_model.tflite + labels.txt"]
    O --> P["Flutter app after 64x64 preprocessing migration"]
```

The pipeline is a single batch job with two separable halves:

1. **Data plane** (download → rasterize → split → TFRecord → streaming `tf.data`). It is deterministic for a fixed label list, seed, and sample budget, and it caches expensive steps per class and split.
2. **Model plane** (train → evaluate → calibrate → export). It depends only on the produced TFRecords for training and on a `.keras` checkpoint for export; the export script can run without training data, a GPU, or the notebook runtime.

### Runtime path selection

The notebook chooses storage from the detected runtime instead of hardcoding `/content` or `/kaggle`:

| Runtime | Detection | Cache / output root |
| --- | --- | --- |
| Kaggle | `KAGGLE_URL_BASE` or `KAGGLE_KERNEL_RUN_TYPE` set, or `/kaggle/working` exists | `/kaggle/working/doodle_forge_training` (optionally seeded from `KAGGLE_INPUT_CACHE` when a Dataset is attached) |
| Google Colab | `COLAB_RELEASE_TAG`/`COLAB_BACKEND_VERSION` set or `google.colab` importable — checked only after Kaggle, because Kaggle can import `google.colab` | `/content/doodle_forge_training`, or Google Drive `MyDrive/doodle_forge_training` when `USE_DRIVE_CACHE=True` and mounting succeeds |
| Local Jupyter | None of the above | `local_run/` in the repository root (found by locating `labels_25.txt`) |

Under each root the notebook creates `ndjson/`, `tfrecords_64/`, `output/<PIPELINE_VERSION>/`, and `real_doodles/`.

## Architecture & Engineering Decisions

Evidence note: the repository contains no ADR files. The decisions below are reconstructed from the implementation, notebook markdown, and commits referenced in [Project History & Ownership](#project-history--ownership). "Alternatives" are reasonable design options for comparison; they are not documented as experiments that were run, unless the repository explicitly records them.

### 1. Rasterize Quick Draw vectors at 64×64 to match the Flutter preprocessor

**Context / Problem.** The first pipeline trained on the dataset's pre-rendered 28×28 grayscale bitmaps and mixed in synthetic geometric shapes. The Flutter app draws user strokes on a canvas, so the training domain and the product domain differed in resolution, line thickness, padding, and polarity. Issue #1 explicitly calls out the domain gap between Quick Draw and real user strokes.

**Decision.** Download the `full/simplified` vector NDJSON files for the 25 labels and rasterize each drawing inside the notebook: compute the drawing bounding box across all strokes, scale the longer side to fit `IMG_SIZE - 2 * MARGIN` (56 px at 64×64), center it with a 4 px margin, draw each stroke with integer Bresenham segments at 1 px width, and store `float32` pixels with background `0.0` and stroke `1.0`. A `polarity_ok` check rejects samples whose border average ink is at or above 0.15 or whose overall average ink is at or below 0.01.

**Why this approach.** Rasterizing from the vector source at the model's actual input size preserves stroke geometry instead of upsampling a lossy 28×28 bitmap. The bounding-box fit and margin are documented in the notebook/README as mirroring the Flutter `canvas_preprocessor.dart`; keeping polarity `bg=0, stroke=1` avoids a silent train/serve inversion. The same vector pipeline is deterministic and can be re-run after changing `IMG_SIZE` or `MARGIN` without downloading a different dataset format.

**Alternatives and trade-offs.** Using the dataset's 28×28 `.npy` bitmaps would have been simpler and smaller, but it would not match the app's 64×64 canvas and would lose fine stroke detail; the repository's previous design is exactly that baseline. Training a sequence model directly on vector stroke coordinates could avoid rasterization, but it would require a different runtime/model export path than the TFLite bitmap classifier the Flutter app consumes. A thicker stroke width could better match finger drawing, but the current choice is 1 px (`stroke_width=1`), with thickening handled only during augmentation.

**Consequences.** The model input contract becomes `[1, 64, 64, 1]` float32. The old Flutter app still expects 28×28, so replacing assets is not drop-in: `canvas_preprocessor.dart` and `quickdraw_classifier.dart` must be migrated to 64×64 and keep polarity `bg=0 / stroke=1` (documented in the notebook and README). The repository does not contain the Flutter code, so that migration is an external prerequisite.

### 2. Split deterministically by `key_id` hash instead of random row indices

**Context / Problem.** Training draws from large per-class NDJSON files, and splitting after loading or shuffling with implicit ordering can change assignments between runs or environments. A leaked or unstable split makes validation numbers incomparable and can silently reuse drawing-level patterns across sets.

**Decision.** For each sample, `split_bucket(key_id)` computes `MD5(f"{SEED}:{key_id}") % 10_000` and maps the bucket to train/validation/test using configured fractions. Full profile: 85% train, 7.5% validation, 7.5% test. Smoke profile: 80% / 10% / 10%. The split label is written into every TFRecord example alongside `key_id`, `recognized`, `label`, and the image bytes.

**Why this approach.** Hash bucketing is order-independent: the same drawing always lands in the same split regardless of download order, iteration order, or whether TFRecords are rebuilt from a Kaggle cache. It also avoids storing separate split manifests and keeps train/validation/test disjoint at the ID level by construction. Including the seed in the hash makes the split reproducible while allowing a different split by changing `SEED`.

**Alternatives and trade-offs.** `train_test_split` after concatenating arrays (the previous pipeline) is simpler but requires holding all data in memory and is sensitive to array ordering; deduplicating or group-splitting by sketch author/ID would require metadata not used here. Stratified splitting by label would guarantee exact class proportions per split, whereas hash buckets produce proportions close to the configured fractions but not exact counts. The notebook accepts that variance as a trade-off for a simple, streaming-friendly rule.

**Consequences.** Split sizes are approximately the configured fractions (exact totals are printed by the notebook after building shards). Changing `SEED` changes the split, so metrics from different seeds are not directly comparable. Because the split is attached to the TFRecord, cached shards remain valid only for the same seed and sample budget; the shard name includes `n{max_samples}` but not the seed, which is a subtle cache limitation worth keeping in mind if you change `SEED`.

### 3. Stream TFRecord shards with explicit multi-class interleaving and fail-fast audits

**Context / Problem.** The full configuration budgets 25 classes × 50,000 samples = 1,250,000 images at 64×64. Holding them as Python/NumPy float32 arrays and then building in-memory `tf.data.Dataset` objects is heavy, and a naive TFRecord reader that lets `AUTOTUNE` decide how many shard files to open can feed only a few classes at a time. The notebook comments record the symptom of the earlier implementation: a misleading gap around "95% train vs 35% val", and an explicit statement that per-class TFRecords are interleaved so every batch sees many of the 25 classes. A notebook code comment records the tautological cache guard bug that existed earlier: `sum >= min(max_samples, sum)` was always true, so incomplete caches could be reused.

**Decision.** For each class and split, write compact uint8 TFRecord shards named `{label}_n{max_samples}_{split}.tfrecord` plus a `counts.json` sidecar. Reuse a cache only if all shard files exist and total cached samples are at least 95% of `max_samples` (`TFRECORD_CACHE_MIN_FRAC = 0.95`); otherwise delete and rebuild the class shards. For training, open every class shard simultaneously with `Dataset.interleave` (`cycle_length=len(files)` = 25, `block_length=8`, file order shuffled each epoch), then shuffle with a 50,000-example buffer, parse, augment, batch, and prefetch. Before training starts, `audit_class_diversity` reads 5,000 examples and asserts that all 25 classes are present and that at least 12 unique classes appear in every audited batch (`AUDIT_MIN_BATCH_CLASSES = max(8, 25 // 2)`).

**Why this approach.** Streaming keeps peak memory bounded by batch processing plus TFRecord read buffers instead of the entire dataset. As an order-of-magnitude calculation from the configuration, 1.25M uint8 64×64 images is about 5.1 GB of pixel payload (plus TFRecord overhead), versus roughly 20 GB if materialized as float32 arrays and copied for training — the exact footprint depends on runtime overhead, but the scaling difference is the point. Explicit `interleave` addresses the class-order failure directly instead of relying on `AUTOTUNE` heuristics. The audit moves a silent data-quality failure into a hard preflight before GPU hours are spent, and the cache guard prevents a partially built class shard from poisoning later runs. `deterministic=not training` keeps validation/test ordering reproducible.

**Alternatives and trade-offs.** Loading numpy arrays is easy to reason about for small datasets and was the original approach, but it does not scale to the 50,000-per-class budget. Writing one monolithic shuffled TFRecord would make interleaving unnecessary but would lose per-class resumability and make partial class rebuilds difficult. Reading with `interleave` but without the diversity audit would still be vulnerable to future changes in file layout or blocking; the audit adds an extra pass over 5,000 examples per split but is cheap relative to training. The `n{max_samples}` tag isolates smoke vs full caches; however, the shard filename does not encode `SEED` or `IMG_SIZE`, so changing those values requires clearing the TFRecord cache directory.

**Consequences.** The training stream is class-balanced by construction and the notebook refuses to proceed if diversity regresses. Cache reuse makes re-runs across Colab/Kaggle sessions cheaper, especially with Drive or a Kaggle input Dataset. The trade-off is extra disk I/O and disk space, and the responsibility to delete `tfrecords_64/` after changing split/augmentation-affecting input assumptions.

### 4. Domain-gap augmentation that preserves a clean path and a float32 boundary

**Context / Problem.** Real doodles in the app differ from Quick Draw vectors in stroke thickness, position, rotation, noise, and completeness (issue #1). Aggressive augmentation can hurt sparse 1-pixel sketches, and BatchNorm statistics can drift if every training image is transformed. Mixed-precision training adds another constraint: Keras random preprocessing layers can emit float16, which clashes with explicit float32 noise tensors.

**Decision.** Train with a global `mixed_float16` policy, but keep the augmentation function in float32 end to end. Apply geometric augmentation (rotation ±12° via `12.0/360.0` of a full turn, zoom ±8%, translation ±5%) with probability `AUGMENT_PROB = 0.70`, skipping geometric augmentation on about 30% of training images so moving BatchNorm statistics track the validation domain. Apply `thicken` (3×3 max-pool dilation) with probability 0.25 and Gaussian noise with `stddev=0.015` with probability 0.30 as independent masks, so the fully untouched fraction is about 16% (`0.30 × 0.75 × 0.70`). Disable random erase (`ERASE_PROB = 0.0`) because the code comments note that it is too destructive on sparse 1 px strokes. Use nearest-neighbor interpolation with constant zero fill so background stays background.

**Why this approach.** The augmentation set is intentionally conservative and tied to the capture domain rather than generic image augmentation. Preserving a clean path is a direct response to the BatchNorm/eval distribution mismatch in a small-data augmentation regime. Keeping the mixed-precision cast boundary explicit avoids a concrete Keras dtype error (the code comment says Keras random layers emit float16 that then clashes with float32 noise in `AddV2`), while the trainable graph still benefits from mixed precision.

**Alternatives and trade-offs.** Stronger augmentation (elastic deformation, random erasing, cutout, larger rotations) might better cover imperfect user strokes, but risks destroying sparse line drawings; the disabled erase parameter is evidence that this trade-off was considered. Always augmenting would increase diversity but distort BatchNorm statistics. Avoiding mixed precision would simplify dtype reasoning at the cost of GPU memory/throughput. Normalizing the entire dataset to a different polarity or saving RGB copies is unnecessary because the Flutter contract is grayscale `stroke=1` on `background=0`.

**Consequences.** The augmentation count and probabilities are logged into `pipeline_meta.json` for traceability. Anyone changing augmentation must also bump/clear caches and understand that `PIPELINE_VERSION` gating prevents accidental resume from a different pipeline. Evaluation remains clean (no augmentation) on test/validation splits.

### 5. Custom SE-ResNet-50 with TFLite-safe layers and a 200 MB budget

**Context / Problem.** The original three-convolution CNN is small for 25-class sketch recognition and the production accuracy goal in issue #1 asks for better capacity without breaking the mobile deployment constraint. The export target is float32 TFLite for Flutter, so the architecture must convert without custom unsupported ops and stay within a reasonable asset size (the notebook asserts ≤200 MB; the export script warns above 200 MB; the existing README documents an expected ~100–120 MB). Squeeze-and-Excitation adds channel recalibration but implementations using custom ops or unsupported reshapes can complicate TFLite conversion.

**Decision.** Implement ResNet-50-style stages (filters 64/128/256/512 with 3/4/6/3 bottleneck blocks, 7×7 stride-2 stem plus max-pool, residual shortcuts via 1×1 conv+BN when shape changes) with an SE block implemented only from `GlobalAveragePooling2D`, `Dense`, `Reshape`, and `Multiply`, using a reduction ratio of 16 with a minimum of 8 hidden units. The head is GlobalAveragePooling → Dropout(0.3) → Dense(25, dtype float32) logits. Export wraps logits in `TemperatureSoftmax` and disables TFLite optimizations (`converter.optimizations = []`) to keep float32 probabilities.

**Why this approach.** Standard Keras layers inside the SE block are the most portable path to TFLite; the existing export code verifies exact shapes and Keras/TFLite argmax parity, so correctness of the graph is tested at conversion time. float32 logits plus a float32 softmax layer keep the calibrated probabilities well-defined and avoid mixed-precision artifacts at inference. A 200 MB ceiling is enforced to protect the mobile bundle budget documented in the notebook; the project-documented ~100–120 MB estimate (inherited from the prior README) is an estimate, not a measurement committed in this repository.

**Alternatives and trade-offs.** A smaller MobileNet/EfficientNet-style backbone would reduce size and latency and may be easier to fit on mobile, but adds a pretrained dependency or extra architecture code and changes preprocessing expectations; it is a candidate future experiment, not implemented here. Quantizing to float16/int8 would shrink the model below the float32 estimate but was left out because the notebook explicitly chooses float32 "to keep accuracy" and the parity/accuracy impact has not been validated in this repo. Using a pre-trained ImageNet backbone would require an additional download and may not transfer well to 1-channel sketch strokes. SE-ResNet-50 trades compute and model size for representation capacity; on 64×64 single-channel inputs the feature map volume remains manageable on a training GPU.

**Consequences.** Training is compute-heavier than a tiny CNN, so a GPU accelerator is the recommended path for the full 60-epoch run. Inference export is deterministic and self-verifying, and the app gets probabilities rather than raw logits. Any architecture change must be mirrored in both the notebook's `build_se_resnet50` and `export_tflite_from_checkpoint.py`'s copy; that duplication is a known maintenance risk (see [Known Limitations & Future Work](#known-limitations--future-work)).

### 6. Treat pipeline versions and checkpoint resume as an explicit contract

**Context / Problem.** Long GPU runs can be interrupted, especially on hosted notebooks and spot/GPU pods, but the earlier class-blocked pipeline produced checkpoints that are incompatible with the corrected data pipeline. Silently resuming from an old checkpoint would train on top of a broken stream and make metrics meaningless. Incorrect or incomplete resumes are hard to detect because training "continues" normally.

**Decision.** A `PIPELINE_VERSION = "v2-class-balanced"` constant isolates output paths under `output/<PIPELINE_VERSION>/`. Training writes `pipeline_meta.json` containing pipeline version, smoke flag, sample budget, image size, batch size, class count, rotation fraction, and augmentation probability. On startup, resume is allowed only when the checkpoint exists, `SMOKE_TEST` is false, and the saved `pipeline_version` equals the current constant. Otherwise the run starts from scratch and prints why. Checkpointing saves only the best `val_accuracy` model (`ModelCheckpoint`, mode `max`), while early stopping restores the best weights; CSV logs and `history.json` preserve the run trace. The centerpiece of the optimization recipe is a `WarmupCosine` schedule: linear warmup for 2 epochs (full profile), then cosine decay to 1% of the 1e-3 base learning rate with AdamW weight decay `1e-4` (Adam fallback if unavailable), label smoothing 0.05 with logits loss, batch 128 (full) or 64 (smoke), and up to 60 epochs (full) or 2 (smoke).

**Why this approach.** Versioned output directories and metadata-gated resume turn a common convenience feature into a safe one: old pre-fix checkpoints physically cannot be loaded by the new pipeline, and a reader can inspect `pipeline_meta.json` to know exactly which configuration produced the weights. The optimizer choices (warmup plus cosine, weight decay, label smoothing) are standard, defensible defaults for fine-tuning a deep classifier from scratch; early stopping adds patience-based regularization and limits wasted epochs. Deterministic seeds (`random`, NumPy, TensorFlow = 42) and deterministic validation/test dataset settings make reruns repeatable to the extent hardware/GPU nondeterminism allows.

**Alternatives and trade-offs.** Simpler setups ignore pipeline versions and let `ModelCheckpoint` resume automatically; that is more convenient but risks the exact bug class this rewrite exists to avoid. Step decay or `ReduceLROnPlateau` (used by the old pipeline) are simpler schedules; cosine decay with warmup is chosen for smoother late-stage convergence. Larger batch sizes or mixed precision improve throughput, but batch size is capped at 128 for the 64×64 input and mixed precision is handled cautiously around float32 augmentation and logits. A version bump is manual; forgetting it can still mix incompatible runs. The code guards only the `pipeline_version` field, not every hyperparameter.

**Consequences.** Resumable runs are possible only within one pipeline version, and every checkpoint carries traceable configuration metadata. Changing architecture, augmentation, split, or preprocessing requires intentionally bumping `PIPELINE_VERSION`. The notebook's `pipeline_meta.json`, `history.json`, `train_log.csv`, and `curves.png` provide observability for a run without claiming measured comparative metrics.

### 7. Evaluate honestly and calibrate on validation only

**Context / Problem.** Issue #1 asked for actionable confusion metrics and better prediction confidence in the app. Evaluating only aggregate accuracy hides class-specific failures, and choosing a calibration temperature on the test split would leak test information into the model artifact. A model can have good top-1 accuracy while being overconfident in a way that hurts user trust in a drawing app.

**Decision.** Keep test, validation, and train disjoint via the hash split. Evaluate the test split with top-1 accuracy, top-3 accuracy via scikit-learn, macro-F1, a full `classification_report`, per-slice accuracy for `recognized == 1` vs `0`, a row-normalized confusion matrix image, a `confusion_matrix.npy`, and the top confusion pairs in `metrics.json`. Fit a single softmax temperature by sweeping 26 values from 0.5 to 3.0 on validation NLL; then wrap `TemperatureSoftmax` around logits for the final export and record both uncalibrated and calibrated test metrics. Optionally evaluate user-supplied real doodles from `real_doodles/` named `{label}__*.png`, converting to grayscale, resizing to 64×64, and inverting when the image is light-background (mean > 0.5). The notebook asserts TFLite input/output shapes and requires at least 99% argmax agreement between Keras and TFLite on test samples; the standalone exporter does the same on synthetic random inputs with a default `n=8` and threshold 0.99.

**Why this approach.** Validation-only temperature fitting follows the standard post-hoc calibration pattern: it improves probability calibration without touching test data and without changing argmax ranking. Per-recognized-slice metrics expose whether the model learned Quick Draw's "recognized" bias, and macro-F1 plus confusion pairs reveal per-class weaknesses that overall accuracy can hide. The optional `real_doodles` path creates a lightweight feedback loop for real user-style inputs, which is where issue #1's domain gap matters most.

**Alternatives and trade-offs.** Reporting only top-1 accuracy would be cheaper and easier but less informative for a 25-class mobile classifier with visually similar classes (for example `line`/`zigzag` or `circle`/`snowflake`, mentioned in issue #1). Label smoothing can improve calibration slightly, but an explicit temperature sweep makes calibration measurable and portable. Fitting temperature on test data would give better-looking test NLL but invalidates generalization; the pipeline does not do that. Calibration adds a Keras layer that must be copied into the export script; if it is omitted in a future export path, `--temperature 1.0` preserves argmax but gives up the learned calibration.

**Consequences.** The output directory carries both calibrated and uncalibrated metrics, confusion artifacts, and the row-normalized confusion matrix. The exported model outputs probabilities already calibrated on validation; the Flutter side can use them for confidence thresholds without extra post-processing. Because `metrics.json` is generated at runtime and gitignored, the repository does not claim a specific test accuracy — see [Results & Impact](#results--impact).

### 8. Decouple TFLite export from the training runtime

**Context / Problem.** Training happened on a RunPod/Colab environment with Keras 2.15, while the local machine used TensorFlow 2.21 (Keras 3). The README and export script document that the TFLite cell sometimes hung on the hosted run, and that the old checkpoint format cannot be deserialized directly under Keras 3 (`keras.src.engine.functional` error). Retraining just to export is expensive, and downgrading the local TensorFlow installation to match the remote runtime is fragile.

**Decision.** Add a standalone CLI, `export_tflite_from_checkpoint.py`, that needs only a checkpoint and labels file: it resolves a default checkpoint under `local_run/output/v2-class-balanced/` (or accepts `--checkpoint`), first tries `keras.models.load_model(compile=False)`, and on failure inspects the `.keras` zip, extracts the weights `.h5` file to a temporary directory, rebuilds the identical SE-ResNet-50 graph, and loads the weights. It then wraps the backbone with `TemperatureSoftmax(temperature)`, converts to TFLite float32 without optimizations, writes `quickdraw_model.tflite` and `labels.txt` next to the checkpoint (or `--out-dir`), warns if the artifact exceeds 200 MB, and verifies shapes plus Keras/TFLite argmax agreement unless `--skip-verify` is set. `--labels` defaults to the repository's `labels_25.txt`, and `--temperature` defaults to 1.0 with a note that changing it does not change argmax.

**Why this approach.** The checkpoint zip is a standard artifact format that contains the serialized weights independently of the training graph config; rebuilding the known architecture and loading weights sidesteps Keras version incompatibility without changing the training environment. A CLI makes export reproducible and scriptable on CPU-only machines, separating the interactive notebook (data-heavy, visually inspected) from the deployment step (deterministic, verifiable). Verification after conversion catches silent operator/quantization mismatches before the model reaches the Flutter repo.

**Alternatives and trade-offs.** Pinning the local environment to TensorFlow/Keras 2.15 would make `load_model` work but freeze the toolchain and burden every contributor. Converting on the training host would avoid version mismatches but depends on the hung Colab cell and keeps the export coupled to a GPU session. Re-architecting the checkpoint format (for example saving weights and architecture JSON separately) is another option but would still require an explicit compatibility layer. The chosen approach duplicates the SE-ResNet-50 builder in two files; keeping them in sync is a manual contract (a shared module/test would be a worthwhile follow-up).

**Consequences.** Export can run on a laptop with no dataset and no GPU, which directly matches the workflow described in the original README. The verified shapes `[1,64,64,1]` → `[1,25]` and argmax parity threshold give objective safety checks. The trade-off is duplicated architecture code and a dependency on the `model.weights.h5` filename inside the `.keras` archive, with a fallback looking for any `.h5`/`.weights.h5` entry.

### 9. Runtime-agnostic workspace policy and notebook hygiene

**Context / Problem.** The same notebook is expected to run on Colab, Kaggle, and local Jupyter. Each has different writable paths, persistence behavior, network constraints, and package availability. Local macOS/Linux Python also frequently fails HTTPS verification against Google Cloud Storage without an explicit CA bundle. Notebook outputs can bloat diffs and leak machine paths or runtime logs.

**Decision.** Detect runtime in a deliberate order (Kaggle before Colab because Kaggle can expose `google.colab`), create the appropriate root directory, optionally mount Google Drive for Colab caching, optionally seed from `KAGGLE_INPUT_CACHE`, and fall back to `/content/doodle_forge_training` if Drive mounting fails. Downloads stream in 1 MB chunks through `urllib.request` with an `ssl.create_default_context(cafile=certifi.where())`, write to a `.partial` file, and atomically replace the final path; existing non-empty files are reused. Kaggle network failures raise a runtime error with a hint to enable Internet. `.gitattributes` sets `*.ipynb filter=nbstripout` and `*.zpln filter=nbstripout`; `requirements.txt` includes `nbstripout`, and README setup documents `nbstripout --install --attributes .gitattributes`. `.gitignore` excludes `local_run/`, virtualenvs, `.env`, caches, and editor files.

**Why this approach.** A small amount of explicit environment plumbing makes one notebook usable across three hosting styles without conditional forks in the modeling code. Atomic downloads and idempotent cache reuse protect long-running sessions from partial files and duplicate network use. Stripping outputs keeps notebook diffs reviewable and prevents accidental leakage of runtime paths or generated data into Git; the current repo has zero notebook outputs in Git history (verified for both commits).

**Alternatives and trade-offs.** Separate notebooks per runtime would duplicate all data/model cells. A `Path.cwd()`-relative layout would work locally but break on Colab/Kaggle, where `/content` and `/kaggle/working` are the writable roots. Using plain `urllib` without certifi reduces code but breaks local HTTPS on some systems. `nbstripout` requires contributors to run a one-time filter-install command after cloning; without it, outputs can still be stripped by manual cleanup but the guard is weaker. The runtime detector is heuristic (environment variables and directory existence), so unusual cloud images could be misdetected.

**Consequences.** The same notebook can run end-to-end in all three environments, with artifacts persisted as far as each runtime allows (Drive/Kaggle datasets/local disk). The repository stays free of dataset files and generated outputs; `.gitattributes` also marks notebook diffs for GitHub's notebook-aware diff. Users on new bespoke environments may need to add a detection rule.

## Engineering Challenges & Solutions

### Class-blocked TFRecord streams and misleading validation behavior

**Problem.** After moving from in-memory NumPy arrays to per-class TFRecord shards, training with a generic `tf.data` reader produced a large train/validation accuracy gap (the project docs describe a fake ~95% train / ~35% val result). Class distribution in each batch was effectively blocked instead of mixed, so the network saw only a subset of the 25 classes in much of each epoch, and validation statistics did not reflect them.

**Why it was technically difficult.** The failure is a data-pipeline ordering issue, not a model or loss bug: loss and accuracy curves still look plausible, and the train/validation gap can be mistaken for overfitting. `AUTOTUNE` controls parallelism, not the number of input files opened by a dataset, so relying on it does not guarantee all class shards participate. An incomplete cache could also survive across runs because of a tautological size check, compounding the problem.

**Solution.** Open all per-class shards with `Dataset.interleave` (`cycle_length=len(files)`), shuffle file order, interleave blocks of 8 training examples (`TFRECORD_INTERLEAVE_BLOCK`), then add a 50,000-example shuffle buffer before augmentation. Add `audit_class_diversity` as a pre-training preflight: sample 5,000 examples, assert all 25 classes appear, build eight batches, and assert every batch contains at least 12 distinct classes. Fix cache validation to require at least 95% of the sample budget, and isolate outputs with `PIPELINE_VERSION = "v2-class-balanced"` so pre-fix checkpoints cannot be resumed.

**Reasoning and outcome.** This directly targets what made the earlier failure hard to observe: class diversity is now an explicit, checked property of the stream, and failures happen before expensive training rather than after. The check is cheap (5,000 examples) compared with a full epoch. The result observable in the repository is the guard itself and its enforcement in the notebook; no accuracy numbers from the previous or new runs are committed, so the claim of improved accuracy cannot be independently verified from this repo.

### Porting a Keras 2.15 checkpoint to a Keras 3 export environment

**Problem.** Training ran on RunPod with Keras 2.15, while local export used TensorFlow 2.21 (Keras 3). The `.keras` archive could not be loaded with `keras.models.load_model` because the serialized config referenced `keras.src.engine.functional`; the TFLite conversion cell had also hung on the hosted run, leaving a valid checkpoint but no exported model.

**Why it was technically difficult.** The straightforward fixes (retrain on the new stack, or downgrade the local TensorFlow/Keras) are expensive or brittle. The checkpoint still contained usable weights; the incompatibility was in graph-config deserialization, not in the learned parameters. The export also had to preserve the temperature-calibrated softmax semantics and prove the converted model matched Keras.

**Solution.** `export_tflite_from_checkpoint.py` tries `keras.models.load_model(compile=False)` first, then falls back to reading the `.keras` ZIP, locating `model.weights.h5` (or another `.h5`/`.weights.h5`), extracting it to a `tempfile.TemporaryDirectory`, rebuilding the same SE-ResNet-50 graph, and calling `load_weights`. It then rebinds the `TemperatureSoftmax` layer and converts to TFLite float32. Verification allocates an interpreter, asserts input shape `[1,64,64,1]` and output shape `[1,25]`, runs random inputs through both Keras and TFLite, and requires ≥0.99 argmax agreement.

**Reasoning and outcome.** The script turns a one-off environment workaround into a reproducible CLI usable on CPU-only laptops with only the checkpoint and labels. It preserves both model semantics and the old workflow described in the original README ("copy checkpoint, run script"). The remaining constraint is that the rebuilt architecture must stay identical to the notebook's definition; any change to layers or naming without updating both files can break weight loading.

### Matching training preprocessing to the Flutter app's 64×64 canvas

**Problem.** The first pipeline used 28×28 Quick Draw numpy bitmaps and synthetic geometry; the Flutter app renders user strokes through `canvas_preprocessor.dart` at 64×64 with its own bounding-box fit, margin, polarity, and line drawing. A model trained on the dataset's bitmap preprocessing sees a different input distribution from production.

**Why it was technically difficult.** Correctness spans three concerns: geometry (scale and centering of strokes), drawing algorithm (connectivity of sparse vector points into line pixels), and polarity/format (values in `[0,1]` with `bg=0, stroke=1`, single-channel float32). The vector data has arbitrary coordinate ranges per drawing, so each drawing must be normalized independently without distorting aspect ratio. A small mismatch in polarity or padding can make the model appear random despite an accurate holdout.

**Solution.** Reimplement the Flutter-like rasterizer in the notebook: collect all stroke points, compute bounding box, fit the larger dimension into `IMG_SIZE - 2*MARGIN`, center the scaled drawing, draw 1-pixel Bresenham segments, and validate polarity. Preview the first six classes with mean-ink titles during development. Store the resulting uint8 `image_64` bytes in TFRecords and convert back to float32 `[0,1]` at parse time. Document the 64×64 requirement for the Flutter app's preprocessing and classifier files so the app migration is explicit.

**Reasoning and outcome.** Rasterizing from vectors at the target resolution removes one source of domain mismatch and keeps the training script self-contained (only NDJSON + labels needed). The validation outcomes available in the repo are the `polarity_ok` assertions and the input/output shape assertions in export; the effect on real app accuracy is not quantified in this repository and requires the separate Flutter integration.

### Keeping a 1.25M-image pipeline manageable across resumable GPU sessions

**Problem.** The full profile samples up to 50,000 images per class across 25 classes. Downloading, rasterizing, and loading all samples in one session is slow and memory-heavy; hosted notebooks can disconnect, and local machines may have limited RAM. Re-running everything after a small interruption is wasteful.

**Why it was technically difficult.** Caching was already attempted in the TFRecord design, but the cache-validity check was tautological and shard naming could confuse smoke/full configurations. Resuming checkpoints was also unsafe across pipeline versions. Solving the memory issue alone is not enough: the design has to decide what is safe to reuse (downloads, TFRecord shards, checkpoints) and under which conditions.

**Solution.** Stream NDJSON downloads to `.partial` then atomically replace; tag shards with `n{max_samples}` so smoke and full budgets do not collide; validate cached counts against 95% of the budget; write per-class shards so a single class can be rebuilt without touching others; stream via `interleave` and prefetch; optionally copy a Kaggle Dataset into working storage without overwriting non-empty files; and version checkpoints with `pipeline_meta.json`. The notebook prints detected runtime and path before work starts.

**Reasoning and outcome.** These are standard reliability moves (idempotence, explicit cache validation, versioned artifacts, streaming) applied to a modest ML dataset instead of a bespoke framework. Peak memory is decoupled from the dataset size; the cache and resume controls are visible in code and in the runtime logs. No memory or throughput measurements are recorded, so the outcome is structural rather than benchmarked.

## Testing & Quality Engineering

There is no `pytest` suite, test directory, integration harness, or CI workflow in this repository (verified from the file tree and repository configuration). Quality is enforced through executable in-pipeline guards and a documented manual smoke acceptance process, not through unit tests. This is a deliberate "honest current state" description, not a claim of automated coverage.

### Existing executable checks and guardrails

| Check | Where | What it enforces |
| --- | --- | --- |
| Label count validation | `export_tflite_from_checkpoint.py::_load_labels` | Exactly 25 labels; fails early if the label contract drifts. |
| Rasterization polarity check | Notebook `polarity_ok`; preview cell asserts it | Border mean ink < 0.15 and total mean ink > 0.01; invalid samples are skipped during TFRecord build. |
| TFRecord completeness guard | Notebook `build_class_tfrecords` | Reuses cached shards only when all split files exist and counts reach ≥95% of the sample budget. |
| Class-diversity audit | Notebook `audit_class_diversity` | 5,000-example sample contains all 25 classes; each of 8 audited batches contains ≥12 unique classes. |
| Dataset cardinality assertions | Notebook `list_tfrecords` | Fails if the expected 25 TFRecord files for the active budget tag are not found. |
| Pipeline resume guard | Notebook training cell | Does not resume a checkpoint whose `pipeline_meta.json` pipeline version differs. |
| TFLite shape verification | Notebook export cell; export script `verify_tflite` | Input `[1, 64, 64, 1]`, output `[1, 25]`. |
| Keras/TFLite argmax parity | Notebook (32 test images); export script (8 random images) | Argmax agreement must be ≥0.99. |
| Model size ceiling | Notebook export cell (`assert size_mb <= 200.0`); export script emits a warning above 200 MB | Protects the documented Flutter asset budget. |
| Smoke mode | Notebook config (`SMOKE_TEST`) | Short path (800 samples/class, 2 epochs) before spending full-run compute. |

### Manual validation workflow

1. Start with the smoke profile and verify the runtime and paths printed in the first cells.
2. Confirm the class-diversity preflight reports 25/25 classes and accepts the audited batches.
3. Watch that `val_accuracy` rises across smoke epochs rather than staying near chance while training accuracy climbs, and that clean train/validation accuracy are close (acceptance criteria documented in the notebook and README).
4. Run the full profile only after the smoke checks pass.
5. After export, confirm the script reports the expected shapes and parity, and inspect `metrics.json`, `confusion_matrix.png`, and `classification_report` output.
6. Optionally place labeled real doodles in `real_doodles/` (named `{label}__*.png`) to evaluate the domain shift directly.

### Recommended future tests (not present today)

- Unit tests for `strokes_to_bitmap` covering scale/aspect ratio, margin, polarity, and a golden parity fixture shared with the Flutter preprocessor.
- Determinism tests for `split_bucket` and TFRecord shard naming/cache invalidation across `SEED`, `IMG_SIZE`, and sample budgets.
- A tiny synthetic checkpoint fixture to run `export_tflite_from_checkpoint.py` in CI (including the Keras-2-archive fallback path) and assert shapes/parity.
- A notebook import/smoke check that fails if the calibration cell call signature drifts from the helper definitions (see [Known Limitations & Future Work](#known-limitations--future-work)).
- Checks ensuring notebook outputs remain stripped (`nbstripout --check`) and that no files under `local_run/` are tracked.

## Performance, Security & Reliability

### Performance

- **Out-of-core data pipeline.** Per-class TFRecord shards store uint8 pixels; `tf.data` streams them via `interleave`, `map(num_parallel_calls=AUTOTUNE)`, `batch`, and `prefetch(AUTOTUNE)`. This avoids materializing the full 64×64 float32 dataset in memory.
- **Mixed precision.** Global `mixed_float16` policy is enabled for training (with fallback if unavailable), while augmentation and output logits stay float32; the model's final Dense layer explicitly uses `dtype="float32"`, and the export wrapper casts to float32 before softmax.
- **Reuse.** Downloads are idempotent and stream in 1 MB chunks; unchanged TFRecord shards are reused; checkpoints resume only within the same pipeline version; Colab can persist caches to Drive and Kaggle can seed from an attached input Dataset.
- **Input resolution.** 64×64 single-channel inputs keep compute and asset size lower than larger image resolutions while adding detail over the old 28×28 bitmaps.
- **Export-time trade-off.** Float32 TFLite conversion disables optimizations to preserve accuracy; the trade-off is a larger artifact (documented expected size ~100–120 MB; 200 MB ceiling) rather than a quantized model. No latency or memory benchmark is recorded in the repo.

### Security and privacy

- **No credentials or secrets.** The pipeline needs no API keys or authentication; dataset downloads are public HTTPS reads from Google Cloud Storage. `.env` is gitignored, and no environment secret is read by the code.
- **Certificate verification.** `certifi` provides an explicit CA bundle for `urllib.request` HTTPS downloads, including local machines with incomplete trust stores.
- **Notebook output hygiene.** `.gitattributes` + `nbstripout` strip outputs; repository history contains no notebook outputs (checked for both commits), reducing accidental disclosure of local paths, logs, or rendered data.
- **Local workspace exclusion.** `local_run/`, virtualenvs, caches, and `.env` are gitignored; no dataset files or trained model weights are committed.
- **Data attribution.** The Quick Draw dataset is public research data under CC BY 4.0; see [License & Dataset Attribution](#license--dataset-attribution). The repository itself has no user accounts, authorization logic, or network service surface.

### Reliability

- **Fail fast before expensive work.** Polarity, cache completeness, file-count, label-count, and class-diversity checks raise or assert before training consumes GPU time.
- **Atomic download and resumable caches.** Streams to `.partial` then renames; rejects incomplete class caches; shards are per-class and per-sample-budget.
- **Safe resume.** `pipeline_meta.json` gates checkpoint resume on matching `PIPELINE_VERSION`; scratch runs start clean.
- **Cross-runtime fallbacks.** Kaggle is checked before Colab; Google Drive mount failure falls back to `/content`; Keras 3 `load_model` failure falls back to manual graph build + weights extraction; missing `AdamW` falls back to `Adam`.
- **Post-export verification.** Shape assertions and Keras/TFLite argmax parity catch conversion regressions before the model is copied into the app.

## Results & Impact

This section distinguishes verified repository facts from claims that cannot be measured from the repository alone.

### Implemented and verifiable in this repository

- A working 64×64 vector-to-TFRecord-to-SE-ResNet-50 training pipeline with deterministic `key_id` splits, class-balanced streaming, resumable per-class caches, mixed-precision training, warmup+cosine optimization, evaluation reports, validation-only temperature calibration, and float32 TFLite export.
- A self-contained export CLI that handles Keras 2.15 checkpoints under Keras 3, verifies the `[1,64,64,1] → [1,25]` contract, and enforces/checks the 200 MB asset budget.
- Explicit guardrails for the failure modes encountered during development: class-blocked streams, incomplete caches, unsafe checkpoint resume, and polarity/format mismatches.
- Repository hygiene: notebook outputs stripped via `nbstripout`, generated artifacts excluded, no secrets present, MIT license, contribution guide, and issue templates.
- Quantitative **configuration** facts: 25 classes; full-run budget of 50,000 samples/class (1.25M total); 60 epochs, batch 128, 1e-3 peak LR with 2 warmup epochs; smoke profile of 800 samples/class and 2 epochs; model size ceiling 200 MB; export parity threshold 0.99. These are design/settings facts, not performance measurements.

### Verified history

| Date | Change | Evidence |
| --- | --- | --- |
| 2026-07-21 | Initial 28×28 bitmap CNN pipeline, script + notebook, synthetic geometric shapes | Commit `a53f73f` (`Initial training pipeline for Doodle Forge.`) |
| 2026-07-27 | Rewrite to 64×64 vector-stroke SE-ResNet-50 pipeline, TFRecords, calibration, standalone export, nbstripout | Issue #1, PR #2, commit `1d9a0b1` |
| 2026-12-27 | Open-source preparation documentation: case-study README, MIT license, contribution guide, issue templates | This repository state |

### Not measured / not verifiable here

- **No accuracy numbers are committed.** `metrics.json`, reports, and plots are generated at runtime under gitignored output directories. The earlier README/commit messages describe improving accuracy and avoiding a large train/val gap, but the repository contains no benchmark artifact comparing the old 28×28 pipeline with the new pipeline, so no numerical accuracy claim is made here.
- **No training runtime, memory, or on-device latency benchmarks** are recorded.
- **No production usage or user metrics** are part of this repository.
- **Flutter real-doodle accuracy** depends on the external `doodle-forge` app and its 64×64 preprocessing migration; the optional `real_doodles/` hook exists, but no labeled real-doodle dataset is versioned.

## Project History & Ownership

- **Single-author history.** Git history in this repository shows one author, Andrys Adonis Santos Dominguez (`andrySD` / `andry` in commits), across the initial commit, the accuracy rewrite, and the documentation pass. No external contributors or vendored source files are recorded. The pipeline builds on standard open-source libraries and published architecture ideas (ResNet, Squeeze-and-Excitation); the custom code is the training pipeline, preprocessing/evaluation/export integration, and runtime plumbing in this repository.
- **Problem → iteration.** Issue #1 framed the shortcomings of the 28×28 bitmap CNN in production terms (domain gap, limited augmentation, actionable metrics, confidence). The implementation response is the v2 notebook + export script in PR #2. Issues and commits are the primary design record; there are no ADR files.
- **Commit style.** Conventional Commit prefixes are used (`feat(colab):`, `fix(colab):`, `chore(git):`, `docs:`). The initial pipeline was replaced rather than incrementally patched in the merged change; the old standalone training script was deleted.
- **Documentation pass (issue #3).** This README, `LICENSE`, `CONTRIBUTING.md`, and `.github/ISSUE_TEMPLATE/` were added to make the repository self-contained for external readers and contributors. No application code, dependencies, build configuration, or model behavior were changed in that pass; the known notebook issues listed below were documented but not modified, to respect the documentation-only scope.

## Getting Started

### Prerequisites

- **Python 3** and `pip`/`venv`. Dependencies are declared in `requirements.txt` (`tensorflow>=2.15`, `numpy>=1.24`, `scikit-learn>=1.3`, `matplotlib>=3.7`, `Pillow>=10.0`, `certifi>=2024.0`, `nbstripout>=0.7`). The notebook metadata records a local Python 3.13.7 kernel, and `export_tflite_from_checkpoint.py` documents TensorFlow 2.21 (Keras 3) locally with RunPod checkpoints produced on Keras 2.15. The declared dependency range starts at TensorFlow 2.15 and covers current releases; the exporter explicitly handles checkpoint compatibility across the Keras 2.x/Keras 3 boundary.
- **Notebook runtime:** Google Colab, Kaggle (enable GPU and Internet), or a local Jupyter installation. Jupyter itself is not in `requirements.txt`; install it separately if running locally. The notebook's first cell installs `tensorflow numpy scikit-learn matplotlib Pillow tqdm certifi` into the active environment.
- **Hardware:** a GPU accelerator is recommended for the full 60-epoch training run and required in practice for practical wall-clock times; CPU-only is sufficient for smoke runs, evaluation of small fixtures, and the export script. No training runtime benchmark is committed to the repository — the full profile is defined by 60 epochs over up to 1.25M samples, so choose GPU hardware accordingly and always validate with `SMOKE_TEST=True` first.
- **Network:** Internet access to `https://storage.googleapis.com/quickdraw_dataset/full/simplified` to download the 25 NDJSON files on first run (on Kaggle this requires Settings → Internet = ON). Downloads are cached locally and reused.
- **Disk:** space for cached NDJSON, TFRecords (order of gigabytes for the full 50,000-per-class budget; ~5 GB of uint8 pixel payload before TFRecord overhead), and checkpoints/outputs.

### Local environment setup

```bash
git clone https://github.com/andrySD/doodle-forge-training.git
cd doodle-forge-training

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional but recommended once per clone for notebook output stripping:
nbstripout --install --attributes .gitattributes
```

On systems without an activated virtual environment, remember that plain `python3` may not have TensorFlow installed; the export instructions in the original README explicitly activate `.venv` first.

### Quickstart: smoke run

1. Open [`colab/train_doodle_forge_25.ipynb`](colab/train_doodle_forge_25.ipynb) in Colab, Kaggle, or local Jupyter.
2. In the config cell, set `SMOKE_TEST = True`. **Note:** the checked-in notebook currently ships with `SMOKE_TEST = False` (full profile); its markdown header and this guide recommend starting with the smoke profile, so flip this flag explicitly for a smoke run.
3. Run the notebook cells in order. In the smoke profile the notebook uses 800 samples per class, 2 epochs, batch size 64, an 80/10/10 split, no warmup, and early-stopping patience 2. It downloads the 25 NDJSON files, rasterizes to 64×64, writes TFRecords tagged `n800`, runs the class-diversity audit, trains SE-ResNet-50, evaluates on the test split, performs the validation temperature sweep, and exports TFLite when the full flow completes.
4. Confirm the smoke acceptance signals in the output:
   - runtime/path detection printed correctly;
   - class-diversity audit reports 25/25 classes and passes the per-batch uniqueness check;
   - `val_accuracy` climbs across epochs (not stuck near chance while train accuracy is high);
   - clean train/validation accuracy are close;
   - `metrics.json`, `confusion_matrix.png`, and `history.json` are written under `output/v2-class-balanced/`.

> **Known notebook issue before you run the full flow:** in the temperature-calibration cell, the call is `collect_predictions(model, "test", size=64, temperature=best_t)`, but the helper defined earlier is `def collect_predictions(keras_model, split: str, temperature: float = 1.0):` and does not accept a `size` keyword. As checked in, that cell raises `TypeError`. To continue the notebook end-to-end without changing repository source from this documentation pass, call `collect_predictions(model, "test", temperature=best_t)` in that cell (the `size` argument is not used by the function). This is listed under [Known Limitations & Future Work](#known-limitations--future-work).

### Full training run

After the smoke checks pass, set `SMOKE_TEST = False` in the config cell (already the checked-in value) and keep `PIPELINE_VERSION = "v2-class-balanced"`. Run all cells again. The full profile uses:

- 50,000 samples per class (25 classes), split 85% train / 7.5% validation / 7.5% test;
- 60 epochs, batch size 128, up to 2 warmup epochs, cosine decay, early stopping with patience 10 on `val_accuracy`;
- the same SE-ResNet-50 architecture and augmentation policy as smoke mode.

Do not resume checkpoints produced under a different `PIPELINE_VERSION` or before the class-balanced fix; the resume guard rejects mismatched metadata, and old output folders are intentionally isolated. If you change `SEED`, `IMG_SIZE`, augmentation assumptions, or sample budget, clear the relevant cached TFRecords (the tag covers sample budget; seed/image size are not in the shard name) and use a new pipeline version for the run if you want clean checkpoint separation.

### Export TFLite from an existing checkpoint (no retrain)

If training finished on RunPod/Colab but TFLite conversion did not complete, copy `best_se_resnet50.keras` into `local_run/output/v2-class-balanced/` (or pass its path) and run:

```bash
source .venv/bin/activate
python export_tflite_from_checkpoint.py

# Explicit paths and options
python export_tflite_from_checkpoint.py \
  --checkpoint local_run/output/v2-class-balanced/best_se_resnet50.keras \
  --out-dir local_run/output/v2-class-balanced \
  --temperature 1.0
```

The script writes `quickdraw_model.tflite` and `labels.txt` next to the checkpoint by default and prints the input/output dtypes and shapes. It first attempts `keras.models.load_model`; if that fails due to a Keras version mismatch, it rebuilds the SE-ResNet-50 graph and loads the weights from the `.keras` ZIP archive. Conversion can take several minutes on CPU. Verification fails the run if shapes are not `[1,64,64,1]` / `[1,25]` or if Keras/TFLite argmax agreement is below 0.99; pass `--skip-verify` only if you intentionally want to skip that check. A model larger than 200 MB prints a warning (the notebook's export cell asserts against this ceiling).

| Flag | Default | Effect |
| --- | --- | --- |
| `--checkpoint` | first existing of `local_run/output/v2-class-balanced/best_se_resnet50.keras`, `output/v2-class-balanced/best_se_resnet50.keras`, `output/best_se_resnet50.keras` | Checkpoint to export. |
| `--out-dir` | checkpoint's directory | Where `quickdraw_model.tflite` and `labels.txt` are written. |
| `--labels` | `labels_25.txt` in repo root | Must contain exactly 25 non-empty label lines. |
| `--temperature` | `1.0` | Softmax temperature baked into the exported model; use the calibrated value from the notebook if available. It does not change argmax predictions. |
| `--skip-verify` | off | Skip the Keras vs TFLite argmax check. |

### Outputs and runtime paths

The notebook writes everything under the detected root and versioned output directory:

| Runtime | Root (`ROOT`) | Notes |
| --- | --- | --- |
| Local Jupyter | `<repo>/local_run` | Found by locating `labels_25.txt`; gitignored. |
| Kaggle | `/kaggle/working/doodle_forge_training` | Enable GPU and Internet; optionally save working output as a Dataset and set `KAGGLE_INPUT_CACHE` to reuse caches next session. |
| Colab | `/content/drive/MyDrive/doodle_forge_training` if Drive mount succeeds and `USE_DRIVE_CACHE=True`, else `/content/doodle_forge_training` | Drive enables persistent cache across sessions. |

Folders under `ROOT`: `ndjson/`, `tfrecords_64/`, `output/v2-class-balanced/`, `real_doodles/`. Artifacts written in the output directory include:

- `best_se_resnet50.keras` (best validation accuracy checkpoint)
- `pipeline_meta.json` (pipeline version and configuration snapshot)
- `history.json`, `train_log.csv`, `curves.png` (training trace and curves)
- `confusion_matrix.png`, `confusion_matrix.npy`, and `metrics.json` (evaluation reports and normalized confusion matrix)
- `quickdraw_model.tflite` and `labels.txt` (exported model and label order)

### Kaggle notes

Enable **Accelerator = GPU** and **Internet = ON** in Kaggle settings before running. Artifacts appear under `/kaggle/working/doodle_forge_training`. To reuse downloaded NDJSON/TFRecords across sessions, save the working folder as a Kaggle Dataset and set `KAGGLE_INPUT_CACHE` to its `/kaggle/input/...` mount; the notebook copies missing files from `ndjson/`, `tfrecords_64/`, and `real_doodles/` without overwriting existing data.

### Flutter integration (external repository)

The exported model targets Doodle Forge's recognition assets:

```text
doodle-forge/assets/recognition_model/quickdraw_model.tflite
doodle-forge/assets/recognition_model/labels.txt
```

Before replacing assets, update the Flutter app's `lib/recognition/canvas_preprocessor.dart` and `lib/recognition/quickdraw_classifier.dart` (or equivalent paths in the app repo) to use **64×64** input with margin ≈ 4 and polarity `bg=0 / stroke=1`, and ensure its `labels.txt` order matches [`labels_25.txt`](labels_25.txt). The model is **not** drop-in compatible with a 28×28 Flutter preprocessor; this repository does not include the Flutter code, and the app migration is tracked separately.

### Optional real-doodle evaluation

Place grayscale/color PNG or JPG files in `real_doodles/` under the runtime root, named like `{label}__*.png` (for example `circle__001.png`; use underscores for spaces such as `stop_sign__001.png`). The notebook resizes each image to 64×64, converts to grayscale, inverts images whose mean is above 0.5, prints a classification report, and reports real-doodle accuracy. If the directory is empty, the step is skipped.

## Configuration Reference

All notebook configuration lives in the first code cell. Key constants:

| Constant | Smoke | Full | Purpose |
| --- | --- | --- | --- |
| `SMOKE_TEST` | `True` (set manually) | `False` (checked in) | Selects the small validation profile vs full run. |
| `PIPELINE_VERSION` | `v2-class-balanced` | `v2-class-balanced` | Output folder and resume compatibility namespace. |
| `SEED` | 42 | 42 | Seeds Python, NumPy, TensorFlow, and the split hash. |
| `IMG_SIZE`, `MARGIN` | 64, 4 | 64, 4 | Rasterization resolution and border margin. |
| `NUM_CLASSES` | 25 | 25 | Label count; label order is `labels_25.txt`. |
| `SAMPLES_PER_CLASS` | 800 | 50,000 | Per-class sample budget and TFRecord shard tag `n{...}`. |
| `EPOCHS` | 2 | 60 | Maximum training epochs. |
| `BATCH_SIZE` | 64 | 128 | Training batch size. |
| `TRAIN_FRAC`, `VAL_FRAC` | 0.80, 0.10 | 0.85, 0.075 | Hash-split fractions; remainder is test. |
| `LEARNING_RATE` / `WEIGHT_DECAY` | 1e-3 / 1e-4 | 1e-3 / 1e-4 | AdamW peak LR and weight decay. |
| `LABEL_SMOOTHING` | 0.05 | 0.05 | Cross-entropy label smoothing. |
| `WARMUP_EPOCHS` / `EARLY_STOP_PATIENCE` | 0 / 2 | 2 / 10 | Linear warmup before cosine decay; early stopping patience. |
| `MIXED_PRECISION` | True | True | Global `mixed_float16` policy for training. |
| `TFRECORD_CACHE_MIN_FRAC` | 0.95 | 0.95 | Minimum cached sample fraction required to reuse shards. |
| `TFRECORD_INTERLEAVE_BLOCK` | 8 | 8 | Examples read per shard block in the interleaved stream. |
| `SHUFFLE_BUFFER` | 5,000 | 50,000 | Training shuffle buffer size. |
| `AUGMENT_PROB` | 0.70 | 0.70 | Probability of geometric augmentation. |
| `ROTATION_FRAC` | 12/360 | 12/360 | ±12° rotation (Keras fraction of 2π). |
| `ZOOM_RANGE` | (-0.08, 0.08) | (-0.08, 0.08) | Random zoom range. |
| `TRANSLATION_FRAC` | 0.05 | 0.05 | Horizontal/vertical shift fraction. |
| `THICKEN_PROB` | 0.25 | 0.25 | 3×3 max-pool thickening probability. |
| `NOISE_PROB`, `NOISE_STDDEV` | 0.30, 0.015 | 0.30, 0.015 | Gaussian noise probability and standard deviation. |
| `ERASE_PROB` | 0.0 | 0.0 | Random erasing disabled (too destructive on 1 px strokes). |
| `AUDIT_SAMPLE_N`, `AUDIT_MIN_CLASSES`, `AUDIT_MIN_BATCH_CLASSES` | 5,000, 25, max(8, 12) | same | Class-diversity preflight thresholds. |
| `USE_DRIVE_CACHE` | True | True | Colab-only: persist caches in Google Drive. |
| `KAGGLE_INPUT_CACHE` | `""` | `""` | Optional Kaggle Dataset mount path for cache seeding. |
| `RESUME_IF_PIPELINE_MATCHES` | True | True | Allow checkpoint resume only when metadata matches. |

Environment variables are read only to detect the host runtime: `KAGGLE_URL_BASE`, `KAGGLE_KERNEL_RUN_TYPE`, `COLAB_RELEASE_TAG`, `COLAB_BACKEND_VERSION`. No `Doodle Forge`-specific environment variables or secrets are required. For GitHub repository automation, issue template configuration lives under `.github/ISSUE_TEMPLATE/`; contribution workflow details are in [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Known Limitations & Future Work

- **No automated test suite or CI.** Correctness checks are embedded assertions/preflights plus manual smoke acceptance. A small pytest suite and GitHub Actions workflow (rasterizer parity fixture, split determinism, export smoke with a tiny checkpoint, `nbstripout --check`) would materially reduce regression risk.
- **Notebook calibration call mismatch.** In `colab/train_doodle_forge_25.ipynb`, the calibration cell calls `collect_predictions(model, "test", size=64, temperature=best_t)` while the helper is defined as `collect_predictions(keras_model, split, temperature=1.0)`. Running the checked-in cell raises `TypeError`; the documentation pass did not modify application source, so the workaround is to remove `size=64` at that call. Until fixed, a fresh end-to-end notebook run needs that one-line edit to progress from calibration to export.
- **`SMOKE_TEST` default inconsistency.** The notebook markdown recommends starting with `SMOKE_TEST=True` as the default profile, but the checked-in config cell currently sets `SMOKE_TEST = False`. This guide documents the actual checked-in value and instructs users to set it explicitly.
- **`requirements.txt` omits `tqdm`.** The notebook imports `tqdm.auto`; its first cell installs `tqdm`, so Colab/Kaggle/notebook flows are covered, but a local environment prepared only from `requirements.txt` should install `tqdm` as well (or run the notebook's setup cell).
- **Duplicated architecture definition.** The SE-ResNet-50 builder exists in both the notebook and `export_tflite_from_checkpoint.py`. Any architectural change must be mirrored in both or weight loading/conversion will fail or, worse, silently produce a mismatched graph. Extracting a shared Python module and testing both paths would remove this drift risk.
- **Cache key limitations.** TFRecord shard names include the sample budget (`n{max_samples}`) but not `SEED`, `IMG_SIZE`, or `MARGIN`. Changing those constants requires manually clearing `tfrecords_64/` (or adding them to the tag) to avoid reusing stale shards.
- **Float32 model size.** The export keeps float32 accuracy and enforces/checks a 200 MB ceiling; documented expected size is roughly 100–120 MB. Float16/int8 quantization was not implemented, so mobile bundle size and latency remain unoptimized trade-offs to evaluate separately against accuracy.
- **External Flutter dependency.** The repository does not include the `doodle-forge` app. The 64×64 model is not drop-in for an app still on 28×28 preprocessing; `canvas_preprocessor.dart` and `quickdraw_classifier.dart` must be updated to 64×64, margin ≈ 4, polarity `bg=0 / stroke=1`, with matching label order.
- **No committed performance evidence.** Training wall-clock, memory, inference latency, and accuracy metrics are not recorded in Git. The runtime estimates/claimed accuracy gains described in issue #1 and commit history cannot be reproduced from committed artifacts alone; metrics are generated into the gitignored output directory.
- **Optional real-doodle evaluation is unpopulated.** `/real_doodles` is an integration point, not a versioned dataset; there is no labeled production sample set in this repository.
- **Possible future directions.** A shared model/preprocessing module, fixed notebook calibration cell, tests + CI, calibrated threshold/“unknown” UX in the Flutter app (the model exports calibrated probabilities suitable for it), quantization experiments with parity checks, and structured confusion analysis using the saved `metrics.json`/`confusion_matrix.npy` artifacts.

## Contributing & Support

Contributions are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening an issue or pull request; it covers development setup, validation expectations, commit conventions, and the review flow. Use the issue templates in [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/) for bug reports and feature requests. App-side (Flutter) issues belong in the [doodle-forge](https://github.com/andrySD/doodle-forge) repository unless they require a training-pipeline change. Do not include secrets, dataset dumps, checkpoints, or local absolute paths in issues or pull requests.

## License & Dataset Attribution

### Repository license

This repository's code and documentation are licensed under the **MIT License**. See [`LICENSE`](LICENSE).

Copyright (c) 2026 Andrys Adonis Santos Dominguez.

### Dataset attribution

This project downloads and trains on the **Quick, Draw! Dataset** made available by Google, Inc. under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license:

- Dataset repository: https://github.com/googlecreativelab/quickdraw-dataset
- License: https://creativecommons.org/licenses/by/4.0/
- Data endpoint used: `https://storage.googleapis.com/quickdraw_dataset/full/simplified` (25 category NDJSON files under `full/simplified`)

The Quick Draw dataset is not redistributed in this repository; the notebook downloads it at runtime into ignored runtime directories. The dataset license applies to the data itself and any derivatives you distribute — keep the attribution and CC BY 4.0 notice when sharing data or models trained on it. Third-party Python dependencies in `requirements.txt` remain under their own licenses; the MIT license for this repository does not override them.

