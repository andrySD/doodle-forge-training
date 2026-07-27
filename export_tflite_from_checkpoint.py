#!/usr/bin/env python3
"""Export float32 TFLite from a trained SE-ResNet-50 .keras checkpoint.

No training data / GPU required. Use after a RunPod (or Colab) train when the
TFLite cell hung — only needs best_se_resnet50.keras + labels.

The RunPod checkpoint was saved with Keras 2.15. Local TF 2.21 (Keras 3) cannot
deserialize that .keras config (`keras.src.engine.functional`). This script
rebuilds the SE-ResNet-50 graph and loads `model.weights.h5` from the zip.

Usage (from repo root, with .venv activated):

    source .venv/bin/activate
    python export_tflite_from_checkpoint.py

    # optional overrides
    python export_tflite_from_checkpoint.py \\
      --checkpoint local_run/output/v2-class-balanced/best_se_resnet50.keras \\
      --out-dir local_run/output/v2-class-balanced \\
      --temperature 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_PIPELINE = "v2-class-balanced"
IMG_SIZE = 64
NUM_CLASSES = 25


def _load_labels(path: Path) -> list[str]:
    labels = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    if len(labels) != NUM_CLASSES:
        raise SystemExit(f"Expected {NUM_CLASSES} labels in {path}, got {len(labels)}")
    return labels


def _resolve_checkpoint(explicit: Path | None) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"Checkpoint not found: {path}")
        return path

    candidates = [
        REPO_ROOT / "local_run" / "output" / DEFAULT_PIPELINE / "best_se_resnet50.keras",
        REPO_ROOT / "output" / DEFAULT_PIPELINE / "best_se_resnet50.keras",
        REPO_ROOT / "output" / "best_se_resnet50.keras",
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise SystemExit(
        "No checkpoint found. Put best_se_resnet50.keras under "
        f"local_run/output/{DEFAULT_PIPELINE}/ or pass --checkpoint."
    )


def _keras_zip_metadata(ckpt: Path) -> dict:
    try:
        with zipfile.ZipFile(ckpt) as zf:
            if "metadata.json" in zf.namelist():
                return json.loads(zf.read("metadata.json").decode())
    except (OSError, zipfile.BadZipFile, json.JSONDecodeError):
        pass
    return {}


def se_block(x, channels: int, reduction: int = 16, name: str = "se"):
    """Squeeze-and-Excitation using GAP + Dense (TFLite compatible)."""
    se = layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)
    se = layers.Dense(max(channels // reduction, 8), activation="relu", name=f"{name}_fc1")(se)
    se = layers.Dense(channels, activation="sigmoid", name=f"{name}_fc2")(se)
    se = layers.Reshape((1, 1, channels), name=f"{name}_reshape")(se)
    return layers.Multiply(name=f"{name}_scale")([x, se])


def conv_bn(x, filters, kernel=1, strides=1, name="conv"):
    x = layers.Conv2D(
        filters, kernel, strides=strides, padding="same", use_bias=False, name=f"{name}_conv"
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return x


def bottleneck(x, filters, strides=1, stage="b", block="0"):
    name = f"{stage}_{block}"
    shortcut = x
    x = conv_bn(x, filters, 1, 1, name=f"{name}_1")
    x = layers.ReLU(name=f"{name}_relu1")(x)
    x = conv_bn(x, filters, 3, strides, name=f"{name}_2")
    x = layers.ReLU(name=f"{name}_relu2")(x)
    x = conv_bn(x, filters * 4, 1, 1, name=f"{name}_3")
    x = se_block(x, filters * 4, name=f"{name}_se")

    in_ch = int(shortcut.shape[-1])
    if strides != 1 or in_ch != filters * 4:
        shortcut = conv_bn(shortcut, filters * 4, 1, strides, name=f"{name}_sc")
    x = layers.Add(name=f"{name}_add")([x, shortcut])
    return layers.ReLU(name=f"{name}_out")(x)


def build_se_resnet50(num_classes: int = NUM_CLASSES, img_size: int = IMG_SIZE) -> keras.Model:
    """Same architecture as colab/train_doodle_forge_25.ipynb."""
    inputs = keras.Input(shape=(img_size, img_size, 1), name="sketch")
    x = conv_bn(inputs, 64, 7, 2, name="stem")
    x = layers.ReLU(name="stem_relu")(x)
    x = layers.MaxPooling2D(3, strides=2, padding="same", name="stem_pool")(x)

    stages = [
        (64, 3, 1),
        (128, 4, 2),
        (256, 6, 2),
        (512, 3, 2),
    ]
    for s_idx, (filters, n_blocks, stride) in enumerate(stages):
        for b in range(n_blocks):
            st = stride if b == 0 else 1
            x = bottleneck(x, filters, strides=st, stage=f"s{s_idx}", block=str(b))

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(num_classes, dtype="float32", name="logits")(x)
    return keras.Model(inputs, outputs, name="se_resnet50_sketch64")


def load_backbone(ckpt: Path) -> keras.Model:
    """Load checkpoint; rebuild+weights if Keras 2.15 .keras vs Keras 3 mismatch."""
    meta = _keras_zip_metadata(ckpt)
    saved_ver = str(meta.get("keras_version", ""))
    print(f"Checkpoint keras_version={saved_ver or 'unknown'}; runtime TF={tf.__version__}")

    try:
        model = keras.models.load_model(ckpt, compile=False)
        print("Loaded via keras.models.load_model")
        return model
    except Exception as exc:  # noqa: BLE001 — fall back to architecture+weights
        print(f"load_model failed ({type(exc).__name__}: {exc})")
        print("Rebuilding SE-ResNet-50 and loading weights from the .keras zip...")

    if not zipfile.is_zipfile(ckpt):
        raise SystemExit(f"Not a .keras zip archive: {ckpt}")

    with zipfile.ZipFile(ckpt) as zf:
        names = zf.namelist()
        weight_name = next((n for n in names if n.endswith("model.weights.h5")), None)
        if weight_name is None:
            weight_name = next((n for n in names if n.endswith(".h5") or n.endswith(".weights.h5")), None)
        if weight_name is None:
            raise SystemExit(f"No weights file inside {ckpt}; contents={names}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / Path(weight_name).name
            tmp_path.write_bytes(zf.read(weight_name))
            model = build_se_resnet50()
            model.load_weights(str(tmp_path))
            print(f"Loaded weights from {weight_name}")
            return model


class TemperatureSoftmax(keras.layers.Layer):
    """Divide logits by temperature, then softmax (float32)."""

    def __init__(self, temperature: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.temperature = float(temperature)

    def call(self, logits):
        logits = tf.cast(logits, tf.float32)
        return tf.nn.softmax(logits / self.temperature, axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg["temperature"] = self.temperature
        return cfg


def build_export_model(backbone: keras.Model, temperature: float) -> keras.Model:
    inp = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="sketch")
    logits = backbone(inp, training=False)
    probs = TemperatureSoftmax(temperature, name="calibrated_softmax")(logits)
    export_model = keras.Model(inp, probs, name="se_resnet50_softmax")
    _ = export_model(tf.zeros([1, IMG_SIZE, IMG_SIZE, 1], dtype=tf.float32))
    return export_model


def convert_tflite(export_model: keras.Model) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
    converter.optimizations = []  # keep float32 accuracy
    return converter.convert()


def verify_tflite(export_model: keras.Model, tflite_bytes: bytes, n: int = 8) -> float:
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    print("TFLite input:", in_det["dtype"], list(in_det["shape"]))
    print("TFLite output:", out_det["dtype"], list(out_det["shape"]))
    assert list(in_det["shape"]) == [1, IMG_SIZE, IMG_SIZE, 1]
    assert list(out_det["shape"]) == [1, NUM_CLASSES]

    rng = np.random.default_rng(0)
    sample = rng.random((n, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
    keras_probs = export_model(sample, training=False).numpy()
    tflite_probs = []
    for i in range(n):
        interp.set_tensor(in_det["index"], sample[i : i + 1])
        interp.invoke()
        tflite_probs.append(interp.get_tensor(out_det["index"])[0])
    tflite_probs = np.stack(tflite_probs)
    match = float((keras_probs.argmax(1) == tflite_probs.argmax(1)).mean())
    print(f"Keras/TFLite argmax match on random sketches: {match:.4f}")
    if match < 0.99:
        raise SystemExit(f"Argmax match too low: {match:.4f}")
    return match


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to best_se_resnet50.keras",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for quickdraw_model.tflite + labels.txt (default: next to checkpoint)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "labels_25.txt",
        help="Label list (one per line, 25 classes)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Softmax temperature (1.0 if val calibration was lost; does not change argmax)",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip Keras vs TFLite argmax check",
    )
    args = parser.parse_args()

    ckpt = _resolve_checkpoint(args.checkpoint)
    out_dir = (args.out_dir or ckpt.parent).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = _load_labels(args.labels.expanduser().resolve())

    print("TensorFlow", tf.__version__)
    print("Checkpoint:", ckpt)
    print("Out dir:   ", out_dir)
    print("Temperature:", args.temperature)

    print("Loading checkpoint...")
    backbone = load_backbone(ckpt)
    export_model = build_export_model(backbone, args.temperature)

    print("Converting to TFLite float32 (several minutes on CPU is normal)...")
    tflite_bytes = convert_tflite(export_model)

    tflite_path = out_dir / "quickdraw_model.tflite"
    labels_path = out_dir / "labels.txt"
    tflite_path.write_bytes(tflite_bytes)
    labels_path.write_text("\n".join(labels) + "\n")

    size_mb = tflite_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {tflite_path} ({size_mb:.1f} MB)")
    print(f"Wrote {labels_path}")
    if size_mb > 200.0:
        print(f"WARNING: model is {size_mb:.1f} MB (>200 MB Flutter budget)", file=sys.stderr)

    if not args.skip_verify:
        verify_tflite(export_model, tflite_bytes)

    print("Done. Copy into Flutter:")
    print("  doodle-forge/assets/recognition_model/quickdraw_model.tflite")
    print("  doodle-forge/assets/recognition_model/labels.txt")
    print("Note: Flutter app must use 64×64 input (canvas_preprocessor + quickdraw_classifier).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
