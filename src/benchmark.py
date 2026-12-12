"""Measure inference speed of every trained model on this machine.

    python -m src.benchmark
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import tensorflow as tf


def benchmark(model_path: Path, runs: int = 30) -> float:
    model = tf.keras.models.load_model(model_path)
    # tf.function compiles the model into one graph: much faster than eager
    # calls or model.predict() for single images
    infer = tf.function(lambda t: model(t, training=False))
    x = tf.constant(np.random.rand(1, *model.input_shape[1:]).astype("float32") * 255)
    for _ in range(5):  # warm-up (first call builds the graph)
        infer(x)
    start = time.perf_counter()
    for _ in range(runs):
        infer(x)
    return (time.perf_counter() - start) / runs * 1000


def main(runs_dir: str = "runs"):
    print(f"{'model':<16}{'ms / face':>10}{'faces / s':>11}")
    for run in sorted(Path(runs_dir).iterdir()):
        path = run / "final_model.keras"
        if path.exists():
            ms = benchmark(path)
            print(f"{run.name:<16}{ms:>10.1f}{1000 / ms:>11.1f}")


if __name__ == "__main__":
    main()
