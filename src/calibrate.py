"""Calibrated age intervals: "with 80 % confidence the age is between A and B".

The network predicts a single number. To turn it into an honest interval we use
split conformal prediction:

1. run the model on the validation split (images not used for training)
2. group the validation images by *predicted* age (errors grow with age)
3. in every group take the 80th percentile of |real - predicted| -> half-width
4. check on the test split how often the real age falls inside the interval

    python -m src.calibrate --run runs/mobilenetv3 --model models/age_gender_mobilenetv3.onnx

Writes models/age_calibration.json, which the web app uses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BIN_EDGES = [0, 5, 12, 20, 30, 40, 50, 60, 70, 200]


def predict_ages(model_path: Path, paths: list[str], batch: int = 64) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    size = int(inp.shape[1])
    names = [o.name for o in sess.get_outputs()]
    out = []
    for i in range(0, len(paths), batch):
        imgs = [cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (size, size)) for p in paths[i:i + batch]]
        res = dict(zip(names, sess.run(None, {inp.name: np.stack(imgs).astype("float32")})))
        out.append(res["age"].ravel())
    return np.clip(np.concatenate(out), 0, 100)


def fit(pred: np.ndarray, real: np.ndarray, coverage: float) -> list[dict]:
    err = np.abs(real - pred)
    table = []
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        m = (pred >= lo) & (pred < hi)
        n = int(m.sum())
        # conformal quantile with the finite-sample correction
        q = np.quantile(err[m], min(1.0, np.ceil((n + 1) * coverage) / n)) if n >= 20 else None
        table.append({"from": lo, "to": hi, "n": n, "half_width": None if q is None else round(float(q), 2)})
    # bins with too few samples borrow the width of their neighbour
    for i, row in enumerate(table):
        if row["half_width"] is None:
            neighbours = [t["half_width"] for t in table[max(0, i - 1):i + 2] if t["half_width"] is not None]
            row["half_width"] = max(neighbours) if neighbours else float(np.quantile(err, coverage))
    return table


def half_width(table: list[dict], age: float) -> float:
    for row in table:
        if row["from"] <= age < row["to"]:
            return row["half_width"]
    return table[-1]["half_width"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/mobilenetv3")
    ap.add_argument("--model", default="models/age_gender_mobilenetv3.onnx")
    ap.add_argument("--coverage", type=float, default=0.8)
    ap.add_argument("--out", default="models/age_calibration.json")
    args = ap.parse_args()

    run = Path(args.run)
    val = pd.read_csv(run / "split_val.csv")
    test = pd.read_csv(run / "split_test.csv")
    print(f"predicting {len(val)} validation and {len(test)} test images ...")
    val_pred = predict_ages(Path(args.model), val.path.tolist())
    test_pred = predict_ages(Path(args.model), test.path.tolist())

    table = fit(val_pred, val.age.values, args.coverage)
    hw = np.array([half_width(table, p) for p in test_pred])
    inside = np.abs(test.age.values - test_pred) <= hw
    report = {
        "coverage_target": args.coverage,
        "coverage_on_test": round(float(inside.mean()), 4),
        "mean_interval_width": round(float(2 * hw.mean()), 2),
        "bins": table,
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
