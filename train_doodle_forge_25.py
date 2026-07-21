#!/usr/bin/env python3
"""Train Doodle Forge 25-class Quick Draw classifier and export TFLite float32."""

from __future__ import annotations

import argparse
import math
import random
import ssl
import urllib.request
from pathlib import Path
from urllib.parse import quote

import certifi

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent
LABELS_FILE = ROOT / "labels_25.txt"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
GCS_BASE = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"

GEOMETRIC_CLASSES = {"circle", "square", "triangle", "star", "line", "zigzag"}
IMG_SIZE = 28
MARGIN = 2


def load_labels() -> list[str]:
    return [line.strip() for line in LABELS_FILE.read_text().splitlines() if line.strip()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def download_category(label: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"{label.replace(' ', '_')}.npy"
    if out.exists():
        return out
    url = f"{GCS_BASE}/{quote(label)}.npy"
    print(f"Downloading {label}...")
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=context) as response:
        out.write_bytes(response.read())
    return out


def load_quickdraw_samples(path: Path, max_samples: int) -> np.ndarray:
    data = np.load(path)
    if len(data) > max_samples:
        indices = np.random.choice(len(data), max_samples, replace=False)
        data = data[indices]
    samples = data.astype("float32") / 255.0
    if samples.ndim == 2:
        samples = samples.reshape(-1, IMG_SIZE, IMG_SIZE)
    return samples


def _draw_line(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, width: int) -> None:
    draw.line([(x0, y0), (x1, y1)], fill=0, width=width)


def _draw_polygon(draw: ImageDraw.ImageDraw, points: list[tuple[int, int]], width: int) -> None:
    for i in range(len(points)):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % len(points)]
        _draw_line(draw, x0, y0, x1, y1, width)


def _blank_image() -> Image.Image:
    return Image.new("L", (IMG_SIZE, IMG_SIZE), color=255)


def _to_array(img: Image.Image) -> np.ndarray:
    return np.array(img, dtype="float32") / 255.0


def _jittered_box(size: int, scale: float) -> tuple[int, int, int, int]:
    draw_size = IMG_SIZE - 2 * MARGIN
    side = int(draw_size * scale)
    side = max(6, min(side, draw_size))
    ox = MARGIN + random.randint(0, max(0, draw_size - side))
    oy = MARGIN + random.randint(0, max(0, draw_size - side))
    return ox, oy, ox + side, oy + side


def generate_circle() -> np.ndarray:
    img = _blank_image()
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = _jittered_box(IMG_SIZE, random.uniform(0.55, 0.9))
    width = random.randint(1, 3)
    draw.ellipse([x0, y0, x1, y1], outline=0, width=width)
    return _to_array(img)


def generate_square() -> np.ndarray:
    img = _blank_image()
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = _jittered_box(IMG_SIZE, random.uniform(0.55, 0.9))
    width = random.randint(1, 3)
    draw.rectangle([x0, y0, x1, y1], outline=0, width=width)
    return _to_array(img)


def generate_triangle() -> np.ndarray:
    img = _blank_image()
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = _jittered_box(IMG_SIZE, random.uniform(0.55, 0.9))
    width = random.randint(1, 3)
    points = [(x0 + (x1 - x0) // 2, y0), (x0, y1), (x1, y1)]
    _draw_polygon(draw, points, width)
    return _to_array(img)


def generate_star() -> np.ndarray:
    img = _blank_image()
    draw = ImageDraw.Draw(img)
    cx, cy = IMG_SIZE // 2 + random.randint(-2, 2), IMG_SIZE // 2 + random.randint(-2, 2)
    outer = random.uniform(7, 11)
    inner = outer * 0.45
    points: list[tuple[int, int]] = []
    for i in range(10):
        angle = math.pi / 2 + i * math.pi / 5
        radius = outer if i % 2 == 0 else inner
        points.append((int(cx + radius * math.cos(angle)), int(cy - radius * math.sin(angle))))
    width = random.randint(1, 2)
    _draw_polygon(draw, points, width)
    return _to_array(img)


def generate_line() -> np.ndarray:
    img = _blank_image()
    draw = ImageDraw.Draw(img)
    width = random.randint(1, 3)
    if random.random() < 0.5:
        y = random.randint(MARGIN, IMG_SIZE - MARGIN)
        x0 = random.randint(MARGIN, IMG_SIZE // 2)
        x1 = random.randint(IMG_SIZE // 2, IMG_SIZE - MARGIN)
        _draw_line(draw, x0, y, x1, y, width)
    else:
        x = random.randint(MARGIN, IMG_SIZE - MARGIN)
        y0 = random.randint(MARGIN, IMG_SIZE // 2)
        y1 = random.randint(IMG_SIZE // 2, IMG_SIZE - MARGIN)
        _draw_line(draw, x, y0, x, y1, width)
    return _to_array(img)


def generate_zigzag() -> np.ndarray:
    img = _blank_image()
    draw = ImageDraw.Draw(img)
    width = random.randint(1, 3)
    segments = random.randint(3, 5)
    x = random.randint(MARGIN, MARGIN + 4)
    y = random.randint(8, 12)
    for _ in range(segments):
        nx = min(IMG_SIZE - MARGIN, x + random.randint(4, 7))
        ny = random.randint(MARGIN, IMG_SIZE - MARGIN)
        _draw_line(draw, x, y, nx, ny, width)
        x, y = nx, ny
    return _to_array(img)


SYNTH_GENERATORS = {
    "circle": generate_circle,
    "square": generate_square,
    "triangle": generate_triangle,
    "star": generate_star,
    "line": generate_line,
    "zigzag": generate_zigzag,
}


def generate_synthetic(label: str, count: int) -> np.ndarray:
    generator = SYNTH_GENERATORS[label]
    samples = [generator() for _ in range(count)]
    return np.stack(samples, axis=0)


def augment_batch(images: tf.Tensor) -> tf.Tensor:
    images = tf.expand_dims(images, -1)
    augmenter = keras.Sequential(
        [
            layers.RandomRotation(0.08, fill_mode="constant", fill_value=0.0),
            layers.RandomTranslation(0.1, 0.1, fill_mode="constant", fill_value=0.0),
            layers.RandomZoom((-0.1, 0.1), fill_mode="constant", fill_value=0.0),
        ],
        name="augmentation",
    )
    return augmenter(images, training=True)


def build_model(num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_dataset(x: np.ndarray, y: np.ndarray, batch_size: int, training: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(min(len(x), 20_000), seed=42, reshuffle_each_iteration=True)
        ds = ds.batch(batch_size)
        ds = ds.map(lambda images, labels: (augment_batch(images), labels), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def verify_tflite(tflite_path: Path, labels: list[str]) -> None:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    assert input_details["shape"].tolist() == [1, 28, 28, 1]
    assert output_details["shape"].tolist() == [1, len(labels)]
    print("TFLite input:", input_details["dtype"], input_details["shape"])
    print("TFLite output:", output_details["dtype"], output_details["shape"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-class", type=int, default=20_000)
    parser.add_argument("--synthetic-per-geometric", type=int, default=5_000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    labels = load_labels()
    num_classes = len(labels)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []

    for class_idx, label in enumerate(labels):
        path = download_category(label, DATA_DIR)
        real = load_quickdraw_samples(path, args.samples_per_class)
        if label in GEOMETRIC_CLASSES:
            synthetic = generate_synthetic(label, args.synthetic_per_geometric)
            half = min(len(real) // 2, len(synthetic))
            merged = np.concatenate([real[:half], synthetic[:half]], axis=0)
        else:
            merged = real
        xs.append(merged)
        ys.append(np.full(len(merged), class_idx, dtype=np.int64))
        print(f"{label}: {len(merged)} samples")

    x_all = np.concatenate(xs, axis=0).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    y_all = np.concatenate(ys, axis=0)

    x_train, x_holdout, y_train, y_holdout = train_test_split(
        x_all, y_all, test_size=0.15, random_state=42, stratify=y_all
    )
    x_test, x_val, y_test, y_val = train_test_split(
        x_holdout, y_holdout, test_size=0.5, random_state=42, stratify=y_holdout
    )

    train_ds = build_dataset(x_train, y_train, args.batch_size, training=True)
    val_ds = build_dataset(x_val, y_val, args.batch_size, training=False)

    model = build_model(num_classes)
    model.summary()

    checkpoint_path = OUTPUT_DIR / "best_model.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_accuracy", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    if checkpoint_path.exists():
        model = keras.models.load_model(checkpoint_path)

    val_loss, val_accuracy = model.evaluate(build_dataset(x_val, y_val, args.batch_size, training=False))
    print(f"Validation accuracy: {val_accuracy:.4f}")

    y_pred = np.argmax(model.predict(build_dataset(x_test, y_test, args.batch_size, training=False)), axis=1)
    print(classification_report(y_test, y_pred, target_names=labels, digits=3))
    cm = confusion_matrix(y_test, y_pred)
    np.save(OUTPUT_DIR / "confusion_matrix.npy", cm)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    tflite_path = OUTPUT_DIR / "quickdraw_model.tflite"
    tflite_path.write_bytes(tflite_model)
    (OUTPUT_DIR / "labels.txt").write_text("\n".join(labels) + "\n")

    verify_tflite(tflite_path, labels)
    print(f"Saved {tflite_path} ({tflite_path.stat().st_size / 1024:.1f} KB)")
    print(f"Best val accuracy: {max(history.history['val_accuracy']):.4f}")


if __name__ == "__main__":
    main()
