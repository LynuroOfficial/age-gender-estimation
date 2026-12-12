"""Evaluate a trained model on its held-out test split and produce report figures.

    python -m src.evaluate runs/efficientnetb0_20261212_101500

Outputs (inside the run folder):
    metrics.json            overall + per age-group + per gender + per race metrics
    pred_vs_true.png        scatter plot of predicted vs. real age
    mae_by_age_group.png    where the model is good / bad
    error_hist.png          distribution of age errors
    gender_confusion.png    confusion matrix for gender
    worst_predictions.png   the 16 largest age errors (useful for error analysis)
    test_predictions.csv    every test image with its prediction
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.data import AGE_BIN_LABELS, make_dataset
from src.model import is_grayscale

RACES = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"}


def predict(model, df: pd.DataFrame, img_size: int, grayscale: bool, batch_size: int = 64):
    ds = make_dataset(df, img_size, grayscale, batch_size, training=False)
    out = model.predict(ds, verbose=0)
    return out["age"].ravel(), out["gender"].ravel()


def compute_metrics(df: pd.DataFrame) -> dict:
    err = (df.age_pred - df.age).abs()
    metrics = {
        "n_test": int(len(df)),
        "age_mae": round(float(err.mean()), 3),
        "age_rmse": round(float(np.sqrt(((df.age_pred - df.age) ** 2).mean())), 3),
        "age_within_5y": round(float((err <= 5).mean()), 3),
        "age_within_10y": round(float((err <= 10).mean()), 3),
        "gender_accuracy": round(float(accuracy_score(df.gender, df.gender_pred)), 4),
        "gender_f1": round(float(f1_score(df.gender, df.gender_pred)), 4),
    }
    metrics["mae_by_age_group"] = {
        str(k): round(float(v), 2) for k, v in df.assign(err=err).groupby("age_group", observed=True).err.mean().items()
    }
    metrics["mae_by_gender"] = {
        ("male" if k == 0 else "female"): round(float(v), 2) for k, v in df.assign(err=err).groupby("gender").err.mean().items()
    }
    metrics["mae_by_race"] = {
        RACES[k]: round(float(v), 2) for k, v in df.assign(err=err).groupby("race").err.mean().items()
    }
    metrics["gender_acc_by_race"] = {
        RACES[k]: round(float((g.gender == g.gender_pred).mean()), 3) for k, g in df.groupby("race")
    }
    return metrics


def make_plots(df: pd.DataFrame, run_dir: Path, img_size: int, grayscale: bool) -> None:
    err = df.age_pred - df.age

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(df.age, df.age_pred, s=6, alpha=0.4)
    ax.plot([0, 100], [0, 100], "r--", lw=1, label="ideal")
    ax.set(xlabel="Real age", ylabel="Predicted age", title="Predicted vs. real age", xlim=(0, 100), ylim=(0, 100))
    ax.legend()
    fig.tight_layout(); fig.savefig(run_dir / "pred_vs_true.png", dpi=150); plt.close(fig)

    by_group = df.assign(err=err.abs()).groupby("age_group", observed=True).err.mean().reindex(AGE_BIN_LABELS)
    fig, ax = plt.subplots(figsize=(8, 4))
    by_group.plot.bar(ax=ax, color="#4C72B0")
    ax.set(xlabel="Age group", ylabel="MAE (years)", title="Age error per age group")
    fig.tight_layout(); fig.savefig(run_dir / "mae_by_age_group.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(err, bins=60, color="#55A868")
    ax.axvline(0, color="k", lw=1)
    ax.set(xlabel="Prediction error (years)", ylabel="Count", title="Age error distribution")
    fig.tight_layout(); fig.savefig(run_dir / "error_hist.png", dpi=150); plt.close(fig)

    cm = confusion_matrix(df.gender, df.gender_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["male", "female"], yticklabels=["male", "female"],
           xlabel="Predicted", ylabel="Real", title="Gender confusion matrix")
    fig.tight_layout(); fig.savefig(run_dir / "gender_confusion.png", dpi=150); plt.close(fig)

    worst = df.assign(abs_err=err.abs()).nlargest(16, "abs_err")
    fig, axes = plt.subplots(4, 4, figsize=(10, 11))
    for ax, (_, row) in zip(axes.ravel(), worst.iterrows()):
        img = tf.io.decode_jpeg(tf.io.read_file(row.path), channels=1 if grayscale else 3).numpy()
        ax.imshow(img.squeeze(), cmap="gray" if grayscale else None)
        ax.set_title(f"real {row.age} / pred {row.age_pred:.0f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Largest age errors")
    fig.tight_layout(); fig.savefig(run_dir / "worst_predictions.png", dpi=120); plt.close(fig)


def evaluate_run(run_dir: Path, model=None, test_df: pd.DataFrame | None = None,
                 img_size: int | None = None, grayscale: bool | None = None) -> dict:
    run_dir = Path(run_dir)
    if model is None or test_df is None:
        with open(run_dir / "config.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        model = tf.keras.models.load_model(run_dir / "final_model.keras")
        test_df = pd.read_csv(run_dir / "split_test.csv")
        img_size = cfg["model"]["img_size"]
        grayscale = is_grayscale(cfg["model"]["backbone"])

    df = test_df.copy()
    df["age_pred"], df["gender_prob"] = predict(model, df, img_size, grayscale)
    df["age_pred"] = df.age_pred.clip(0, 100)
    df["gender_pred"] = (df.gender_prob >= 0.5).astype(int)
    df.to_csv(run_dir / "test_predictions.csv", index=False)

    metrics = compute_metrics(df)
    make_plots(df, run_dir, img_size, grayscale)
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    args = p.parse_args()
    metrics = evaluate_run(Path(args.run_dir))
    path = Path(args.run_dir) / "metrics.json"
    if path.exists():  # keep training info written by train.py
        old = json.loads(path.read_text(encoding="utf-8"))
        metrics = {**old, **metrics}
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
