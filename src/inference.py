"""Age & gender prediction on photos, videos and the webcam.

    python -m src.inference --model runs/mobilenetv3/model.onnx --image photo.jpg
    python -m src.inference --model runs/mobilenetv3/model.onnx --webcam
    python -m src.inference --model runs/mobilenetv3/model.onnx --video clip.mp4 --out result.mp4

Pipeline for every frame:
    1. YuNet finds all faces and 5 landmarks per face           (src/face.py)
    2. each face is rotated/scaled to the UTKFace layout         (src/face.py)
    3. all faces go through the network in one batch             (ONNX or Keras)
    4. in videos, faces are tracked and their values smoothed    (src/tracking.py)

Both ``.onnx`` (fast, needs only onnxruntime) and ``.keras`` models are accepted.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from src.face import FaceDetector, align_face
from src.tracking import FaceTracker


class _OnnxBackend:
    def __init__(self, path: Path):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size, self.channels = int(inp.shape[1]), int(inp.shape[3])
        self.output_names = [o.name for o in self.sess.get_outputs()]

    def __call__(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = dict(zip(self.output_names, self.sess.run(None, {self.input_name: batch})))
        return out["age"].ravel(), out["gender"].ravel()


class _KerasBackend:
    def __init__(self, path: Path):
        import tensorflow as tf

        self.model = tf.keras.models.load_model(path)
        # compiled graph: ~5x faster than model.predict() for one frame at a time
        self._infer = tf.function(lambda x: self.model(x, training=False), reduce_retracing=True)
        _, self.size, _, self.channels = self.model.input_shape
        self._tf = tf

    def __call__(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = self._infer(self._tf.constant(batch))
        return out["age"].numpy().ravel(), out["gender"].numpy().ravel()


class AgeGenderPredictor:
    def __init__(self, model_path: str | Path, detector: FaceDetector | None = None):
        path = Path(model_path)
        self.backend = _OnnxBackend(path) if path.suffix == ".onnx" else _KerasBackend(path)
        self.size = self.backend.size
        self.grayscale = self.backend.channels == 1
        self.detector = detector or FaceDetector()

    def _prepare(self, bgr: np.ndarray, face) -> np.ndarray:
        crop = align_face(bgr, face, self.size)
        if self.grayscale:
            return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[..., None].astype("float32")
        # OpenCV images are BGR; the model was trained on RGB. Pixels stay in [0, 255]:
        # normalisation is part of the network.
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype("float32")

    def predict_faces(self, bgr: np.ndarray, faces) -> list[dict]:
        if not faces:
            return []
        batch = np.stack([self._prepare(bgr, f) for f in faces])
        ages, genders = self.backend(batch)
        results = []
        for face, age, g in zip(faces, ages, genders):
            g = float(g)
            results.append({
                "box": face.box,
                "detection_score": face.score,
                "age": float(np.clip(age, 0, 100)),
                "gender_prob": g,  # probability of "female"
                "gender": "female" if g >= 0.5 else "male",
                "gender_confidence": g if g >= 0.5 else 1 - g,
            })
        return results

    def predict_image(self, bgr: np.ndarray) -> list[dict]:
        return self.predict_faces(bgr, self.detector.detect(bgr))


# ----------------------------------------------------------------------------- drawing
COLORS = {"female": (180, 105, 255), "male": (230, 160, 20)}


def draw(bgr: np.ndarray, results: list[dict], fps: float | None = None) -> np.ndarray:
    for r in results:
        x, y, w, h = r["box"]
        color = COLORS[r["gender"]]
        label = f"{r['gender']}, {r['age']:.0f}"
        thick = max(2, w // 100)
        cv2.rectangle(bgr, (x, y), (x + w, y + h), color, thick)
        scale = max(0.5, w / 250)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
        cv2.rectangle(bgr, (x, y - th - 12), (x + tw + 10, y), color, -1)
        cv2.putText(bgr, label, (x + 5, y - 6), cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    if fps is not None:
        cv2.putText(bgr, f"{fps:.0f} FPS", (10, 25), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 1, cv2.LINE_AA)
    return bgr


# ----------------------------------------------------------------------------- video / webcam
def run_video(predictor: AgeGenderPredictor, source, out_path: str | None = None, show: bool = True):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source {source!r}")
    tracker = FaceTracker()
    writer, fps, last = None, 0.0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = tracker.update(predictor.predict_image(frame))
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
        last = now
        draw(frame, results, fps)
        if out_path:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 25, (w, h))
            writer.write(frame)
        if show:
            cv2.imshow("Age & Gender (Esc to quit)", frame)
            if cv2.waitKey(1) == 27:
                break
    cap.release()
    if writer:
        writer.release()
        print(f"saved -> {out_path}")
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="Age & gender prediction")
    p.add_argument("--model", default="runs/mobilenetv3/model.onnx", help=".onnx or .keras model")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image")
    src.add_argument("--video")
    src.add_argument("--webcam", action="store_true")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--out", help="where to save the annotated image / video")
    args = p.parse_args()

    predictor = AgeGenderPredictor(args.model)
    if args.webcam:
        run_video(predictor, args.camera, args.out)
    elif args.video:
        run_video(predictor, args.video, args.out, show=args.out is None)
    else:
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


if __name__ == "__main__":
    main()
