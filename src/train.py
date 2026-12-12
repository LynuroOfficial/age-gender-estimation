"""Train an age + gender model.

Examples
--------
    python -m src.train                                  # EfficientNetB0 (config default)
    python -m src.train --backbone baseline              # original CNN, for comparison
    python -m src.train --backbone mobilenetv3 --epochs-finetune 10
    python -m src.train --limit 500 --epochs-head 1 --epochs-finetune 1   # smoke test

Training of pretrained models happens in two stages:
    1. backbone frozen, only the new heads learn (high learning rate)
    2. the last N backbone layers are unfrozen and fine-tuned (low learning rate)
The baseline CNN is trained from scratch in a single stage.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import tensorflow as tf
import yaml

from src.config import load_config, override
from src.data import class_summary, load_dataframe, make_dataset, split_dataframe
from src.evaluate import evaluate_run
from src.model import BACKBONES, build_model, compile_model, is_grayscale, unfreeze_top


def callbacks(run_dir: Path, patience: int, stage: str):
    return [
        tf.keras.callbacks.ModelCheckpoint(run_dir / "best_model.keras", monitor="val_age_mae",
                                           mode="min", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_age_mae", mode="min", patience=patience,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_age_mae", mode="min", factor=0.5,
                                             patience=max(1, patience // 2), min_lr=1e-6),
        tf.keras.callbacks.CSVLogger(run_dir / f"history_{stage}.csv"),
        tf.keras.callbacks.TensorBoard(log_dir=str(run_dir / "tensorboard" / stage)),
    ]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--backbone", choices=BACKBONES)
    p.add_argument("--data-dir")
    p.add_argument("--img-size", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--epochs-head", type=int)
    p.add_argument("--epochs-finetune", type=int)
    p.add_argument("--limit", type=int, help="use only N images (quick test)")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--name", help="run name (default: backbone + timestamp)")
    return p.parse_args()


def main():
    # Keras progress bars use Unicode characters; Windows consoles default to cp1252
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    cfg = load_config(args.config)
    cfg = override(cfg, "model", "backbone", args.backbone)
    cfg = override(cfg, "data", "dir", args.data_dir)
    cfg = override(cfg, "model", "img_size", args.img_size)
    cfg = override(cfg, "train", "batch_size", args.batch_size)
    cfg = override(cfg, "train", "epochs_head", args.epochs_head)
    cfg = override(cfg, "train", "epochs_finetune", args.epochs_finetune)
    cfg = override(cfg, "train", "limit", args.limit)
    if args.no_augment:
        cfg = override(cfg, "train", "augment", False)

    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    backbone = m["backbone"]
    if backbone == "baseline" and m["img_size"] == 224:
        m["img_size"] = 128  # the original model was designed for 128x128 grayscale
    tf.keras.utils.set_random_seed(d["seed"])

    run_name = args.name or f"{backbone}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = Path(cfg["output"]["runs_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- data ----------------
    df = load_dataframe(d["dir"], d["min_age"], d["max_age"])
    if t.get("limit"):
        df = df.sample(n=min(t["limit"], len(df)), random_state=d["seed"]).reset_index(drop=True)
    splits = split_dataframe(df, d["val_size"], d["test_size"], d["seed"])
    for name in ("train", "val", "test"):
        part = getattr(splits, name)
        part.to_csv(run_dir / f"split_{name}.csv", index=False)
        print(f"{name:>5}: {class_summary(part)}")

    gray = is_grayscale(backbone)
    kw = dict(img_size=m["img_size"], grayscale=gray, batch_size=t["batch_size"], seed=d["seed"])
    train_ds = make_dataset(splits.train, training=True, augment=t["augment"], **kw)
    val_ds = make_dataset(splits.val, training=False, **kw)

    # ---------------- model ----------------
    model, base = build_model(backbone, m["img_size"], m["dropout"], m["dense_units"])
    model.summary(print_fn=lambda s: None)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)

    start = time.time()
    if base is None:
        # baseline: train from scratch
        compile_model(model, t["lr_head"], t["age_loss_weight"], t["gender_loss_weight"])
        model.fit(train_ds, validation_data=val_ds, epochs=t["epochs_head"] + t["epochs_finetune"],
                  callbacks=callbacks(run_dir, t["patience"], "scratch"))
    else:
        print("\n=== Stage 1: training heads (backbone frozen) ===")
        compile_model(model, t["lr_head"], t["age_loss_weight"], t["gender_loss_weight"])
        model.fit(train_ds, validation_data=val_ds, epochs=t["epochs_head"],
                  callbacks=callbacks(run_dir, t["patience"], "head"))

        if t["epochs_finetune"] > 0:
            print(f"\n=== Stage 2: fine-tuning last {t['unfreeze_layers']} backbone layers ===")
            unfreeze_top(base, t["unfreeze_layers"])
            compile_model(model, t["lr_finetune"], t["age_loss_weight"], t["gender_loss_weight"])
            model.fit(train_ds, validation_data=val_ds, epochs=t["epochs_finetune"],
                      callbacks=callbacks(run_dir, t["patience"], "finetune"))

    model.save(run_dir / "final_model.keras")
    train_minutes = (time.time() - start) / 60
    print(f"\nTraining finished in {train_minutes:.1f} min -> {run_dir}")

    # ---------------- evaluation on the held-out test set ----------------
    metrics = evaluate_run(run_dir, model=model, test_df=splits.test, img_size=m["img_size"], grayscale=gray)
    metrics["train_minutes"] = round(train_minutes, 1)
    metrics["params"] = int(model.count_params())
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: metrics[k] for k in ("age_mae", "gender_accuracy")}, indent=2))


if __name__ == "__main__":
    main()
