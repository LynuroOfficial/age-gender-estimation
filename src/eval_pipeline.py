"""Compare face-detection pipelines on realistic-looking photos.

UTKFace test images are tight face crops, so they say nothing about how well
faces are *found* in normal photos. This script turns every test face into a
synthetic "photo": the face is rotated (head tilt), scaled down and pasted at a
random place on a larger, blurred background. Then two pipelines are compared:

    old  : Haar cascade  + square crop with 25 % margin (phase 1)
    new  : YuNet         + landmark-based alignment     (phase 2)

    python -m src.eval_pipeline --model runs/mobilenetv3/model.onnx --n 1000

Reported: detection rate, age MAE and gender accuracy on the detected faces,
plus the "ideal" score of the model on the original crops for reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.face import FaceDetector
from src.inference import AgeGenderPredictor

ROOT = Path(__file__).resolve().parent.parent
HAAR_PATH = ROOT / "assets" / "haarcascade_frontalface_default.xml"
CANVAS = 640


def make_photo(face: np.ndarray, background: np.ndarray, rng: np.random.Generator, max_tilt: float):
    """Paste a rotated, scaled face on a blurred background. Returns photo and the face box."""
    size = int(rng.uniform(0.2, 0.5) * CANVAS)
    angle = rng.uniform(-max_tilt, max_tilt)
    face = cv2.resize(face, (size, size))
    # rotate the face with a soft circular mask so no hard square edges are visible
    m = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
    rotated = cv2.warpAffine(face, m, (size, size), borderMode=cv2.BORDER_REFLECT)
    mask = np.zeros((size, size), np.float32)
    cv2.circle(mask, (size // 2, size // 2), int(size * 0.62), 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), size * 0.06)[..., None]

    bg = cv2.GaussianBlur(cv2.resize(background, (CANVAS, CANVAS)), (0, 0), 25)
    x, y = rng.integers(0, CANVAS - size, 2)
    roi = bg[y:y + size, x:x + size].astype(np.float32)
    bg[y:y + size, x:x + size] = (mask * rotated + (1 - mask) * roi).astype(np.uint8)
    return bg, (int(x), int(y), size, size)


def overlaps(a, b) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    cx, cy = ax + aw / 2, ay + ah / 2
    return bx <= cx <= bx + bw and by <= cy <= by + bh


class HaarPipeline:
    """The phase-1 pipeline, kept here only for comparison."""

    def __init__(self, predictor: AgeGenderPredictor, margin: float = 0.25):
        self.cascade = cv2.CascadeClassifier(str(HAAR_PATH))
        self.p, self.margin = predictor, margin

    def __call__(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
        out = []
        for x, y, w, h in boxes:
            m = int(self.margin * max(w, h))
            H, W = bgr.shape[:2]
            crop = bgr[max(0, y - m):min(H, y + h + m), max(0, x - m):min(W, x + w + m)]
            crop = cv2.resize(crop, (self.p.size, self.p.size))
            crop = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[..., None] if self.p.grayscale
                    else cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).astype("float32")
            age, g = self.p.backend(crop[None])
            out.append({"box": (int(x), int(y), int(w), int(h)), "age": float(age[0]), "gender_prob": float(g[0])})
        return out


def score(rows: list[dict], n: int) -> dict:
    df = pd.DataFrame(rows)
    if df.empty:
        return {"detection_rate": 0.0}
    return {
        "detection_rate": round(len(df) / n, 4),
        "age_mae": round(float((df.pred_age - df.age).abs().mean()), 3),
        "gender_accuracy": round(float(((df.pred_g >= 0.5).astype(int) == df.gender).mean()), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/mobilenetv3/model.onnx")
    ap.add_argument("--test-csv", default="runs/mobilenetv3/split_test.csv")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--max-tilt", type=float, default=30, help="max head tilt in degrees")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/pipeline_comparison.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    df = pd.read_csv(args.test_csv).sample(n=args.n, random_state=args.seed).reset_index(drop=True)
    predictor = AgeGenderPredictor(args.model, FaceDetector())
    haar = HaarPipeline(predictor)

    ideal, old, new = [], [], []
    examples = []
    for i, row in df.iterrows():
        face = cv2.imread(row.path)
        bg = cv2.imread(df.path[(i + 1) % len(df)])
        photo, true_box = make_photo(face, bg, rng, args.max_tilt)
        rgb = cv2.cvtColor(cv2.resize(face, (predictor.size, predictor.size)), cv2.COLOR_BGR2RGB).astype("float32")
        if predictor.grayscale:
            rgb = cv2.cvtColor(cv2.resize(face, (predictor.size,) * 2), cv2.COLOR_BGR2GRAY)[..., None].astype("float32")
        a, g = predictor.backend(rgb[None])
        ideal.append({"age": row.age, "gender": row.gender, "pred_age": float(a[0]), "pred_g": float(g[0])})

        for name, results, store in (("old", haar(photo), old), ("new", predictor.predict_image(photo), new)):
            hit = [r for r in results if overlaps(r["box"], true_box)]
            if hit:
                r = max(hit, key=lambda r: r["box"][2] * r["box"][3])
                store.append({"age": row.age, "gender": row.gender, "pred_age": r["age"], "pred_g": r["gender_prob"]})
        if len(examples) < 8:
            examples.append(photo)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(df)}")

    report = {
        "n": args.n,
        "max_tilt_deg": args.max_tilt,
        "ideal_crop": score(ideal, args.n),
        "old_haar": score(old, args.n),
        "new_yunet_aligned": score(new, args.n),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    grid = np.vstack([np.hstack(examples[:4]), np.hstack(examples[4:8])])
    cv2.imwrite(str(Path(args.out).with_suffix(".jpg")), cv2.resize(grid, None, fx=0.5, fy=0.5))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
