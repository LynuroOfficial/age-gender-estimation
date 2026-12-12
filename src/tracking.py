"""Lightweight multi-face tracker for video.

Each detected face is matched to a face from the previous frames by box overlap
(IoU). Every track keeps an exponential moving average of its age and gender
probability, so the numbers shown on screen are stable instead of jumping
from frame to frame, and every person keeps their own value.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    box: tuple
    age: float
    gender_prob: float
    hits: int = 1
    missed: int = 0
    history: list = field(default_factory=list)


class FaceTracker:
    def __init__(self, alpha: float = 0.25, iou_threshold: float = 0.3, max_missed: int = 10):
        self.alpha = alpha  # weight of the newest frame in the moving average
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed  # frames a face may disappear before its track is dropped
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, results: list[dict]) -> list[dict]:
        """Match this frame's predictions to tracks and return smoothed predictions."""
        # greedy matching, best overlaps first
        pairs = sorted(
            ((iou(t.box, r["box"]), ti, ri) for ti, t in enumerate(self.tracks) for ri, r in enumerate(results)),
            reverse=True,
        )
        used_t, used_r, out = set(), set(), [None] * len(results)
        for score, ti, ri in pairs:
            if score < self.iou_threshold or ti in used_t or ri in used_r:
                continue
            used_t.add(ti)
            used_r.add(ri)
            t, r = self.tracks[ti], results[ri]
            t.box = r["box"]
            t.age += self.alpha * (r["age"] - t.age)
            t.gender_prob += self.alpha * (r["gender_prob"] - t.gender_prob)
            t.hits += 1
            t.missed = 0
            out[ri] = t

        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
        for ri, r in enumerate(results):
            if ri not in used_r:
                t = Track(self._next_id, r["box"], r["age"], r["gender_prob"])
                self._next_id += 1
                self.tracks.append(t)
                out[ri] = t
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        smoothed = []
        for r, t in zip(results, out):
            g = float(np.clip(t.gender_prob, 0, 1))
            smoothed.append({
                **r,
                "track_id": t.track_id,
                "age": float(t.age),
                "gender_prob": g,
                "gender": "female" if g >= 0.5 else "male",
                "gender_confidence": g if g >= 0.5 else 1 - g,
            })
        return smoothed
