"""Dataset loading for UTKFace.

UTKFace file names look like:  [age]_[gender]_[race]_[date&time].jpg.chip.jpg
    gender: 0 = male, 1 = female
    race:   0 = White, 1 = Black, 2 = Asian, 3 = Indian, 4 = Others

Instead of loading every image into RAM as a NumPy array (the original notebook
needed ~23k x 128 x 128 floats in memory), images are streamed from disk with
tf.data, so the image size can be increased to 224 x 224 RGB without running out
of memory.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

AGE_BINS = [0, 12, 20, 30, 40, 50, 60, 70, 200]
AGE_BIN_LABELS = ["0-12", "13-20", "21-30", "31-40", "41-50", "51-60", "61-70", "70+"]


def parse_filename(filename: str) -> dict | None:
    """Extract labels from a UTKFace file name. Returns None for malformed names."""
    parts = filename.split("_")
    if len(parts) < 4:
        return None
    try:
        age, gender, race = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None
    if gender not in (0, 1) or race not in range(5):
        return None
    return {"age": age, "gender": gender, "race": race}


def load_dataframe(data_dir: str, min_age: int = 1, max_age: int = 100) -> pd.DataFrame:
    rows = []
    for name in sorted(os.listdir(data_dir)):
        if not name.lower().endswith(".jpg"):
            continue
        labels = parse_filename(name)
        if labels is None:
            continue
        rows.append({"path": os.path.join(data_dir, name), **labels})
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No valid UTKFace images found in '{data_dir}'")
    df = df[(df.age >= min_age) & (df.age <= max_age)].reset_index(drop=True)
    df["age_group"] = pd.cut(df.age, AGE_BINS, labels=AGE_BIN_LABELS, right=True)
    return df


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def _merge_rare(strat: pd.Series, min_count: int = 3) -> pd.Series:
    """Strata with too few samples break stratified splitting: put them in the
    largest stratum instead."""
    counts = strat.value_counts()
    return strat.where(strat.map(counts) >= min_count, counts.idxmax())


def split_dataframe(df: pd.DataFrame, val_size: float, test_size: float, seed: int) -> Splits:
    """Train / validation / test split, stratified on age group + gender so every
    split has the same age and gender distribution."""
    strat = df.age_group.astype(str) + "_" + df.gender.astype(str)

    train_val, test = train_test_split(df, test_size=test_size, stratify=_merge_rare(strat), random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=_merge_rare(strat.loc[train_val.index]), random_state=seed
    )
    return Splits(train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True))


def _augmenter() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomTranslation(0.05, 0.05),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
            tf.keras.layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )


def make_dataset(
    df: pd.DataFrame,
    img_size: int,
    grayscale: bool,
    batch_size: int,
    training: bool,
    augment: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Build a tf.data pipeline yielding (image, {"age": .., "gender": ..}).

    Images are returned as float32 in the range [0, 255]; each model does its own
    normalisation inside the network, so inference code never has to remember it.
    """
    channels = 1 if grayscale else 3
    paths = df.path.values
    ages = df.age.values.astype("float32")
    genders = df.gender.values.astype("float32")

    def load(path, age, gender):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=channels)
        img = tf.image.resize(img, (img_size, img_size))
        return img, {"age": age, "gender": gender}

    ds = tf.data.Dataset.from_tensor_slices((paths, ages, genders))
    if training:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
    if training and augment:
        aug = _augmenter()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def class_summary(df: pd.DataFrame) -> str:
    g = df.gender.map({0: "male", 1: "female"}).value_counts().to_dict()
    return f"{len(df)} images | age mean {df.age.mean():.1f} | {g}"


def to_numpy_labels(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return df.age.values.astype("float32"), df.gender.values.astype("int32")
