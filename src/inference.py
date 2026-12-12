"""Run a trained model on a photo or on the webcam.

    python -m src.inference --model runs/<run>/final_model.keras --image photo.jpg
    python -m src.inference --model runs/<run>/final_model.keras --webcam

The face detector is still OpenCV's Haar cascade here; it will be replaced by a
stronger detector in phase 2. The predictor class is detector-agnostic.
"""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
HAAR_PATH = ROOT / "assets" / "haarcascade_frontalface_default.xml"


class AgeGenderPredictor:
    def __init__(self, model_path: str | Path, margin: float = 0.25):
        self.model = tf.keras.models.load_model(model_path)
        # compiled graph: ~5x faster than model.predict() for one frame at a time
        self._infer = tf.function(lambda x: self.model(x, training=False), reduce_retracing=True)
        _, h, w, c = self.model.input_shape
        self.size, self.grayscale = h, c == 1
        self.margin = margin  # UTKFace crops include some hair/chin -> enlarge detections
        self.detector = cv2.CascadeClassifier(str(HAAR_PATH))

    def detect_faces(self, bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
        return [tuple(map(int, f)) for f in faces]

    def _crop(self, bgr, box):
        x, y, w, h = box
        m = int(self.margin * max(w, h))
        H, W = bgr.shape[:2]
        x1, y1, x2, y2 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
        face = bgr[y1:y2, x1:x2]
        if self.grayscale:
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)[..., None]
        else:
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)  # OpenCV is BGR, model was trained on RGB
        face = cv2.resize(face, (self.size, self.size))
        if face.ndim == 2:
            face = face[..., None]
        return face.astype("float32")  # pixels stay in [0, 255]; the model normalises internally

    def predict_faces(self, bgr: np.ndarray, boxes) -> list[dict]:
        if not boxes:
            return []
        batch = np.stack([self._crop(bgr, b) for b in boxes])
        out = self._infer(tf.constant(batch))
        results = []
        for box, age, g in zip(boxes, out["age"].numpy().ravel(), out["gender"].numpy().ravel()):
            results.append({
                "box": box,
                "age": float(np.clip(age, 0, 100)),
                "gender": "female" if g >= 0.5 else "male",
                "gender_confidence": float(g if g >= 0.5 else 1 - g),
            })
        return results

    def predict_image(self, bgr: np.ndarray) -> list[dict]:
        return self.predict_faces(bgr, self.detect_faces(bgr))


def draw(bgr, results):
    for r in results:
        x, y, w, h = r["box"]
        color = (180, 105, 255) if r["gender"] == "female" else (230, 160, 20)
        label = f"{r['gender']}, {r['age']:.0f}"
        cv2.rectangle(bgr, (x, y), (x + w, y + h), color, 2)
        cv2.rectangle(bgr, (x, y + h), (x + w, y + h + 32), color, -1)
        cv2.putText(bgr, label, (x + 6, y + h + 23), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)
    return bgr


def run_webcam(predictor: AgeGenderPredictor, camera: int = 0, smooth: int = 10):
    """Live demo. Age is averaged over the last ``smooth`` frames so the number
    does not jump around (works for the largest face in view)."""
    cap = cv2.VideoCapture(camera)
    history = deque(maxlen=smooth)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = predictor.predict_image(frame)
        if results:
            main_face = max(results, key=lambda r: r["box"][2] * r["box"][3])
            history.append(main_face["age"])
            main_face["age"] = float(np.mean(history))
        else:
            history.clear()
        cv2.imshow("Age & Gender (Esc to quit)", draw(frame, results))
        if cv2.waitKey(1) == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image")
    p.add_argument("--webcam", action="store_true")
    p.add_argument("--out", help="where to save the annotated image")
    args = p.parse_args()

    predictor = AgeGenderPredictor(args.model)
    if args.webcam:
        run_webcam(predictor)
    elif args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Cannot read {args.image}")
        results = predictor.predict_image(img)
        for r in results:
            print(f"box={r['box']}  age={r['age']:.1f}  gender={r['gender']} ({r['gender_confidence']:.0%})")
        if not results:
            print("No face found.")
        out = args.out or str(Path(args.image).with_suffix("")) + "_pred.jpg"
        cv2.imwrite(out, draw(img, results))
        print(f"saved -> {out}")
    else:
        p.error("give --image or --webcam")


if __name__ == "__main__":
    main()
