"""Export a trained Keras model to ONNX and check that both give the same output.

    python -m src.export_onnx runs/mobilenetv3

ONNX models run with onnxruntime, which is ~3x faster than TensorFlow on CPU
here and does not need TensorFlow installed at all (small Docker images, fast
start-up).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


def export(run_dir: Path) -> Path:
    model = tf.keras.models.load_model(run_dir / "final_model.keras")
    x = (np.random.default_rng(0).random((2, *model.input_shape[1:])) * 255).astype("float32")
    ref = model(x, training=False)  # Keras needs one forward pass before export
    out_path = run_dir / "model.onnx"
    model.export(str(out_path), format="onnx", verbose=False)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    got = dict(zip(names, sess.run(None, {sess.get_inputs()[0].name: x})))
    for key in ("age", "gender"):
        diff = float(np.max(np.abs(got[key].ravel() - ref[key].numpy().ravel())))
        print(f"max |keras - onnx| for {key}: {diff:.2e}")
        if diff > 1e-2:
            raise RuntimeError(f"ONNX output for '{key}' differs from Keras")
    print(f"saved -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    export(Path(p.parse_args().run_dir))
