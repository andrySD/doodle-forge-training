# Doodle Forge Training

**A reproducible machine learning pipeline for training, evaluating, calibrating, and exporting an on-device doodle classifier.**

Doodle Forge Training transforms Google's Quick, Draw! vector sketches into a model-ready dataset, trains a custom **SE-ResNet-50** classifier with TensorFlow/Keras, evaluates its generalization, calibrates its confidence scores, and exports a **float32 TensorFlow Lite model** for integration into a Flutter application.

This repository focuses on the engineering work required to move beyond a model that simply trains: preprocessing consistency, deterministic data partitioning, balanced data streaming, reliable checkpointing, meaningful evaluation, and deployment compatibility.

| | |
|---|---|
| **Task** | 25-class sketch classification |
| **Dataset** | Google Quick, Draw! — simplified vector drawings |
| **Model** | Custom SE-ResNet-50 |
| **Training framework** | TensorFlow / Keras |
| **Data pipeline** | TFRecord + `tf.data` |
| **Deployment format** | TensorFlow Lite, float32 |
| **Input contract** | `[1, 64, 64, 1]` |
| **Output contract** | `[1, 25]` |
| **Training environments** | Google Colab, Kaggle, local Jupyter |

**Repository:** [andrySD/doodle-forge-training](https://github.com/andrySD/doodle-forge-training)  
**Application:** [andrySD/doodle-forge](https://github.com/andrySD/doodle-forge)

---

## 1. The engineering problem

The objective is to recognize hand-drawn sketches in a Flutter application using an offline-capable model.

The initial training pipeline used a relatively small CNN trained on pre-rendered 28×28 Quick, Draw! bitmaps. That approach introduced several limitations:

- A mismatch between dataset images and the strokes produced by the application's drawing canvas.
- Limited control over preprocessing and augmentation.
- Data loading behavior that could produce class-poor training batches and misleading validation results.
- Insufficient diagnostic information for understanding classification errors.
- No explicit confidence calibration.
- A training and export workflow that was difficult to resume or reproduce across different environments.

The current pipeline addresses these problems as an integrated system rather than treating model architecture as the only factor affecting classification quality.

The central design principle is:

> The training pipeline and the application's inference pipeline must agree on the input representation, and every stage between raw data and exported model must be independently verifiable.

## 2. Pipeline at a glance

```mermaid
flowchart TD
    A["Quick, Draw! vector NDJSON"] --> B["Download and cache"]
    B --> C["64×64 rasterization"]
    C --> D["Image validity checks"]
    D --> E["Deterministic train / validation / test split"]
    E --> F["Per-class TFRecord shards"]
    F --> G["Interleaved tf.data streaming"]
    G --> H["Augmentation and preprocessing"]
    H --> I["SE-ResNet-50 training"]
    I --> J["Best Keras checkpoint"]
    J --> K["Test-set evaluation"]
    J --> L["Validation temperature calibration"]
    L --> M["Float32 TFLite conversion"]
    M --> N["Shape and inference parity checks"]
    N --> O["Flutter application"]
```

The workflow is divided into two independent operational stages.

**Data and training**

Downloads the source data, preprocesses it, creates reusable TFRecord shards, trains the classifier, and produces evaluation artifacts and checkpoints.

**Model export**

Loads an existing checkpoint, reconstructs the model if necessary, applies the selected temperature, converts it to TensorFlow Lite, and validates the exported artifact.

This separation makes it possible to train on a hosted GPU environment and perform model conversion later on a different machine, without downloading the dataset or repeating training.

## 3. Technology choices

| Technology | Responsibility | Why it is used |
|---|---|---|
| TensorFlow / Keras | Model construction and training | Provides the training ecosystem and a direct conversion path to TensorFlow Lite. |
| TensorFlow Lite | Mobile inference | Produces a portable model suitable for integration into the Flutter application. |
| SE-ResNet-50 | Classification backbone | Combines residual feature extraction with channel recalibration through Squeeze-and-Excitation blocks. |
| `tf.data` | Input pipeline | Supports parallel data processing, streaming, interleaving, and prefetching without loading the complete dataset into memory. |
| TFRecord | Dataset storage | Provides compact, reusable, serialized training examples. |
| NumPy | Rasterization and numerical operations | Supports image generation, deterministic processing, and calibration calculations. |
| scikit-learn | Model evaluation | Provides classification reports, F1 scores, top-k metrics, and confusion matrices. |
| Pillow | External image handling | Supports optional evaluation using real doodle images. |
| matplotlib | Diagnostics | Produces training curves and confusion-matrix visualizations. |

The project uses Python and Jupyter for the training workflow. Google Colab, Kaggle, and local Jupyter are supported execution environments.

There is no database, web service, or cloud-hosted inference backend in this repository. The intended inference target is the Flutter application.

## 4. Architecture and engineering decisions

The following decisions describe the current implementation. Alternatives are discussed as engineering trade-offs, not as experiments that were necessarily executed.

### 4.1. Vector-based preprocessing at 64×64

**Problem**

The original 28×28 bitmap representation did not adequately match the drawing behavior of the Flutter application.

Training and inference need to use compatible image geometry, stroke polarity, margins, and resolution. Otherwise, even a well-trained classifier can encounter a domain mismatch when receiving real user drawings.

**Decision**

Use the simplified vector NDJSON files from Quick, Draw! and rasterize each drawing directly at 64×64.

The rasterizer:

- Computes the bounding box across all strokes.
- Fits the drawing within a 56×56 area.
- Applies a 4-pixel margin.
- Uses Bresenham line drawing with a 1-pixel stroke width.
- Uses `background = 0` and `stroke = 1`.
- Produces float32 model inputs.

A validity check rejects drawings with excessive border ink or insufficient total ink.

**Trade-off**

Vector rasterization requires more preprocessing work than using the original bitmap files, but it provides greater control over the input representation and avoids relying on an upscaled 28×28 image.

The resulting input contract is explicit:

`[batch, 64, 64, 1]`

This requires the Flutter application's preprocessing implementation to follow the same contract.

### 4.2. Deterministic data partitioning

**Problem**

Randomly splitting data after loading large arrays makes reproducibility dependent on data ordering and memory-intensive preprocessing.

**Decision**

Assign samples to train, validation, and test using a deterministic hash of their `key_id`:

`MD5(SEED:key_id)`

The resulting bucket determines the partition independently of download order.

The full profile uses:

- 85% training
- 7.5% validation
- 7.5% test

The smoke profile uses:

- 80% training
- 10% validation
- 10% test

**Trade-off**

Hash-based partitioning provides deterministic assignments without requiring the complete dataset in memory or maintaining separate split manifests.

Unlike exact stratified splitting, it does not guarantee identical class proportions in every partition. It favors a simple, reproducible, streaming-friendly process.

### 4.3. Class-balanced streaming instead of loading everything into memory

**Problem**

The full training configuration can process up to 1.25 million drawings. Materializing the entire dataset as NumPy arrays is unnecessarily expensive.

A second problem is class distribution: reading individual class files without explicit interleaving can produce batches dominated by a small subset of labels.

That behavior can make training and validation metrics misleading.

**Decision**

Store preprocessed samples in per-class TFRecord shards and use `tf.data.Dataset.interleave` to read across the class files.

The pipeline also includes:

- Parallel mapping and prefetching.
- Training shuffle buffers.
- Cache completeness checks.
- A fail-fast class-diversity audit.
- Validation that all 25 classes are represented in the audited stream.

The cache is reused only when its expected files exist and the stored sample count reaches at least 95% of the configured sample budget.

**Trade-off**

Interleaving introduces additional data-pipeline configuration, but makes class diversity explicit and avoids relying on incidental file-reader behavior.

The pipeline prioritizes predictable input distribution over the simplicity of a single sequential dataset reader.

### 4.4. Custom SE-ResNet-50

**Problem**

A small CNN provides a relatively limited feature-extraction architecture for distinguishing visually similar sketches.

The model also needs to remain compatible with TensorFlow Lite conversion.

**Decision**

Implement a custom ResNet-50-style bottleneck architecture with Squeeze-and-Excitation blocks.

The network contains the standard four bottleneck stages:

| Stage | Bottleneck blocks | Base filters |
|---|---:|---:|
| Stage 1 | 3 | 64 |
| Stage 2 | 4 | 128 |
| Stage 3 | 6 | 256 |
| Stage 4 | 3 | 512 |

Squeeze-and-Excitation blocks use global average pooling and dense layers to recalibrate feature channels.

The classification head uses global average pooling, dropout, and a 25-unit float32 output layer.

The architecture is constructed from standard Keras layers rather than depending on external pretrained weights.

**Why this approach**

It provides residual feature extraction and channel attention while keeping the graph within the TensorFlow/Keras ecosystem used for deployment.

**Trade-off**

A deeper model increases computational requirements and model size compared with a small CNN. This is accepted in exchange for greater representational capacity, subject to the mobile deployment constraints.

### 4.5. Conservative augmentation

The training pipeline applies domain-aware augmentation rather than assuming that more aggressive transformations always improve generalization.

The implemented transformations include:

- Rotation.
- Zoom.
- Translation.
- Morphological thickening.
- Gaussian noise.

Geometric augmentation is applied probabilistically. Some samples remain unmodified so the model continues to observe examples closer to the evaluation domain.

Random erasing is disabled because removing pixels can destroy meaningful information in thin, sparse sketches.

The goal is to increase robustness without changing the semantic identity of the drawing.

### 4.6. Reproducible optimization and resumable checkpoints

The training configuration uses:

- AdamW, with an Adam fallback.
- Linear warmup followed by cosine learning-rate decay.
- Label smoothing.
- Mixed-precision training.
- Early stopping based on validation accuracy.
- Versioned checkpoints and pipeline metadata.

Checkpoint metadata records the pipeline version and configuration context.

A resume operation is allowed only when the saved pipeline version matches the current configuration's version.

This reduces the risk of resuming training from a checkpoint produced by an incompatible data or model pipeline.

### 4.7. Validation-only temperature calibration

**Problem**

Classification accuracy alone does not describe how reliable a model's confidence scores are.

A model can predict the correct class while producing poorly calibrated probabilities.

**Decision**

Perform a temperature sweep using validation-set negative log-likelihood (NLL).

The selected temperature is applied through a `TemperatureSoftmax` layer during export.

The test set remains reserved for evaluation rather than selecting the calibration parameter.

**Important distinction**

Temperature scaling changes probability confidence, not the ranking of logits. It does not change the predicted class under ordinary positive-temperature scaling.

This makes it possible to improve probability calibration without changing the model's argmax predictions.

### 4.8. Separate training from TensorFlow Lite export

The training notebook and export script serve different operational purposes.

The standalone exporter can:

1. Load a trained `.keras` checkpoint.
2. Rebuild the model graph if the checkpoint cannot be deserialized directly.
3. Recover weights from the `.keras` archive.
4. Apply the selected temperature.
5. Convert the model to float32 TensorFlow Lite.
6. Validate input/output tensor shapes.
7. Compare Keras and TFLite predictions.

This separation also addresses a practical compatibility problem: checkpoints created under Keras 2.15 may not deserialize directly under a Keras 3 runtime.

Rebuilding the architecture and loading its weights provides an alternative to downgrading the local TensorFlow installation.

The exporter is designed to work without the original training dataset or a GPU.

## 5. Evaluation and export contract

The pipeline produces several evaluation artifacts rather than relying on a single accuracy number.

The evaluation suite includes:

- Test-set classification report.
- Top-1 accuracy.
- Top-3 accuracy.
- Macro F1.
- Recognized and unrecognized sample slices.
- Normalized confusion matrix.
- Most frequent confusion pairs.
- Optional evaluation using external real-doodle images.

Calibration uses validation data, while final classification evaluation uses the held-out test split.

### TensorFlow Lite validation

The export process verifies the following contract:

| Property | Expected value |
|---|---|
| Input shape | `[1, 64, 64, 1]` |
| Output shape | `[1, 25]` |
| Input dtype | float32 |
| Output dtype | float32 |
| Export format | TensorFlow Lite |
| Argmax agreement | At least 0.99 |

The exporter compares Keras and TFLite predictions using a deterministic set of random input tensors and rejects the export if argmax agreement falls below the configured threshold.

This is a conversion-parity check, not a measurement of real-world classification accuracy.

The model-size ceiling is 200 MB. Float16 and int8 quantization are not currently implemented.

**No training accuracy, inference latency, or production performance result is claimed here unless it is accompanied by a reproducible evaluation artifact.**

## 6. Repository structure

```text
doodle-forge-training/
├── colab/
│   └── train_doodle_forge_25.ipynb
├── export_tflite_from_checkpoint.py
├── labels_25.txt
├── requirements.txt
├── CONTRIBUTING.md
├── LICENSE
├── .gitattributes
├── .gitignore
└── README.md
```

| Component | Responsibility |
|---|---|
| `train_doodle_forge_25.ipynb` | Complete data preparation, training, evaluation, calibration, and export workflow. |
| `export_tflite_from_checkpoint.py` | Standalone checkpoint recovery and TFLite export. |
| `labels_25.txt` | Canonical ordered list of the 25 classification labels. |
| `requirements.txt` | Python dependencies. |
| `CONTRIBUTING.md` | Contribution and validation workflow. |

Generated data, checkpoints, and training artifacts are intentionally excluded from version control.

## 7. Getting started

### Requirements

- Python 3.
- Git.
- Internet access to download Quick, Draw! data.
- Jupyter-compatible runtime.
- A GPU is recommended for full training.

Google Colab and Kaggle are supported, as is local Jupyter.

### Local setup

```bash
git clone https://github.com/andrySD/doodle-forge-training.git
cd doodle-forge-training

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install tqdm jupyter

nbstripout --install --attributes .gitattributes
```

The notebook's bootstrap cell also installs its runtime dependencies. `tqdm` is used by the notebook but is not currently included in `requirements.txt`, so it is installed explicitly above for a local setup.

### Run a smoke training session

1. Open `colab/train_doodle_forge_25.ipynb`.
2. Select a supported runtime.
3. Set `SMOKE_TEST = True` in the configuration cell.
4. Execute the notebook cells in order.
5. Inspect the class-diversity audit, training curves, evaluation output, and generated artifacts.

The smoke profile uses 800 samples per class and a maximum of two epochs. It is intended to validate the pipeline, not to produce a production-quality classifier.

**Current notebook caveat:** the checked-in configuration sets `SMOKE_TEST = False`, despite the notebook's introductory guidance recommending the smoke profile first. Change the value explicitly before running a smoke test.

### Full training

After validating the smoke workflow, set:

```python
SMOKE_TEST = False
```

The full configuration uses:

| Parameter | Value |
|---|---:|
| Classes | 25 |
| Samples per class | 50,000 |
| Maximum samples | 1,250,000 |
| Training split | 85% |
| Validation split | 7.5% |
| Test split | 7.5% |
| Maximum epochs | 60 |
| Batch size | 128 |
| Mixed precision | Enabled |

Actual training duration and final metrics depend on the runtime hardware, data availability, and early-stopping behavior.

### Export an existing checkpoint

Training and export can run on different machines.

Copy `best_se_resnet50.keras` into the output directory and execute:

```bash
source .venv/bin/activate

python export_tflite_from_checkpoint.py
```

Or provide explicit paths:

```bash
python export_tflite_from_checkpoint.py \
  --checkpoint local_run/output/v2-class-balanced/best_se_resnet50.keras \
  --out-dir local_run/output/v2-class-balanced \
  --temperature 1.0
```

The exporter generates:

```text
quickdraw_model.tflite
labels.txt
```

Use the calibrated temperature obtained from the training notebook when available. The default value of `1.0` performs no additional temperature scaling.

## 8. Runtime and artifact management

The notebook detects the execution environment and selects an appropriate writable directory.

| Environment | Output root |
|---|---|
| Local Jupyter | `local_run/` |
| Google Colab | `/content/doodle_forge_training` or Google Drive |
| Kaggle | `/kaggle/working/doodle_forge_training` |

The pipeline separates:

- Downloaded NDJSON data.
- Preprocessed TFRecord shards.
- Versioned checkpoints.
- Evaluation reports.
- Exported model artifacts.

Typical output files include:

```text
output/v2-class-balanced/
├── best_se_resnet50.keras
├── pipeline_meta.json
├── history.json
├── train_log.csv
├── metrics.json
├── curves.png
├── confusion_matrix.png
├── confusion_matrix.npy
├── quickdraw_model.tflite
└── labels.txt
```

These files are generated during execution and are not committed to the repository.

## 9. Flutter application integration

The exported model is intended for the recognition module in [Doodle Forge](https://github.com/andrySD/doodle-forge).

Expected destination:

```text
doodle-forge/
└── assets/
    └── recognition_model/
        ├── quickdraw_model.tflite
        └── labels.txt
```

The application must use the same preprocessing contract as the training pipeline:

| Property | Required behavior |
|---|---|
| Image resolution | 64×64 |
| Color channels | 1 |
| Background | 0 |
| Stroke | 1 |
| Bounding box | Fit with approximately 4 px margin |
| Label ordering | Identical to `labels_25.txt` |

The current model is **not a drop-in replacement** for an application still using 28×28 preprocessing.

The Flutter canvas preprocessor and classifier must be updated together with the model assets. The application repository is maintained separately, so those changes are not performed by this training pipeline.

## 10. Known limitations and engineering follow-ups

The repository documents several limitations that should be addressed before treating the pipeline as fully production-hardened.

| Area | Current limitation | Potential improvement |
|---|---|---|
| Notebook reliability | The calibration cell passes an unsupported `size=64` argument to `collect_predictions`. | Fix the call and validate the full notebook from a clean runtime. |
| Automated testing | No dedicated automated test suite is currently included. | Add tests for rasterization, deterministic splitting, cache validation, and export. |
| CI/CD | No automated CI workflow is currently configured. | Add notebook hygiene, static checks, and lightweight export validation. |
| Dependency management | `tqdm` is used but not declared in `requirements.txt`. | Include all notebook runtime dependencies in the dependency manifest. |
| Architecture consistency | Model definitions are duplicated between the notebook and exporter. | Extract a shared model module to prevent architectural drift. |
| Cache invalidation | TFRecord cache naming does not include every preprocessing parameter, including seed and image geometry. | Include relevant configuration in the cache identity. |
| Mobile optimization | The exported model remains float32. | Benchmark float16 and int8 quantization against accuracy and model-size constraints. |
| Real-world evaluation | Real-doodle evaluation is optional and depends on externally supplied images. | Build a representative, labeled evaluation set from application usage. |
| Performance evidence | Training duration, inference latency, and final accuracy are not committed as reproducible benchmark artifacts. | Publish versioned evaluation reports and device benchmarks. |

A particularly important distinction is that successful TFLite conversion does not establish production accuracy. The export parity check only establishes agreement between the Keras and TFLite implementations on its verification inputs.

## 11. Dataset and licensing

### Source dataset

This project uses the [Google Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset).

The training pipeline downloads the simplified vector drawings from:

`https://storage.googleapis.com/quickdraw_dataset/full/simplified`

The dataset is downloaded at runtime and is not redistributed in this repository.

The Quick, Draw! Dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

- [Dataset repository](https://github.com/googlecreativelab/quickdraw-dataset)
- [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

Preserve the dataset attribution and applicable license notices when distributing derived datasets or models.

### Repository license

The source code and documentation in this repository are licensed under the **MIT License**. See [LICENSE](LICENSE).

Copyright (c) 2026 Andrys Adonis Santos Dominguez.

The repository license does not replace the licenses of third-party datasets or dependencies.

## 12. Contributing

Contributions are welcome.

Before opening an issue or pull request:

1. Read [CONTRIBUTING.md](CONTRIBUTING.md).
2. Check existing issues.
3. Keep changes focused.
4. Include validation evidence.
5. Avoid committing datasets, checkpoints, local paths, secrets, or generated notebook outputs.

Changes to preprocessing, labels, model architecture, or export behavior may affect the Flutter application and should document the compatibility implications.

---

**Doodle Forge Training is an engineering-focused ML project: the objective is not only to train a classifier, but to make its data pipeline, evaluation, calibration, and deployment contract explicit and reproducible.**
