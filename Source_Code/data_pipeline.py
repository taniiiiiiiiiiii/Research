"""
Leakage-resistant data loading pipeline for PCOS ultrasound classification.
Reads pre-verified stratified group splits (train_split.csv, val_split.csv, test_split.csv)
so that no exact or near-duplicate image appears across splits.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight

PCOS_DIR = Path(r"C:\Users\Tanisha\Desktop\PCOS")
AUDIT_DIR = PCOS_DIR / "Research_Corrected" / "Dataset_Audit"
IMAGE_SIZE = (224, 224)
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE


def get_augmentation_layer(seed: int = SEED) -> keras.Sequential:
    """Training-only augmentation appropriate for ovarian ultrasound scans."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.08, fill_mode="reflect", seed=seed),
            layers.RandomZoom(0.10, 0.10, fill_mode="reflect", seed=seed),
            layers.RandomContrast(0.10, seed=seed),
        ],
        name="train_augmentation",
    )


def load_split_df(split_name: str) -> pd.DataFrame:
    csv_path = AUDIT_DIR / f"{split_name}_split.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {csv_path}")
    return pd.read_csv(csv_path)


def compute_train_class_weights(train_df: pd.DataFrame) -> dict[int, float]:
    y = train_df["label"].to_numpy(dtype=int)
    w = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y)
    return {0: float(w[0]), 1: float(w[1])}


def _decode_and_resize(path: tf.Tensor, label: tf.Tensor):
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(tf.cast(img, tf.float32), IMAGE_SIZE, antialias=True)
    return img, tf.cast(label, tf.float32)


def make_dataset(
    df: pd.DataFrame,
    batch_size: int = 32,
    training: bool = False,
    seed: int = SEED,
    cache: bool = True,
) -> tf.data.Dataset:
    paths = [str(PCOS_DIR / rel) for rel in df["rel_path"].tolist()]
    labels = df["label"].to_numpy(dtype=np.float32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(_decode_and_resize, num_parallel_calls=AUTOTUNE)
    if cache:
        ds = ds.cache()

    if training:
        aug = get_augmentation_layer(seed=seed)
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds
