import numpy as np
import pytest

from src.face import EYE_CENTER, EYE_DISTANCE, Face, alignment_matrix
from src.tracking import FaceTracker, iou


def _apply(m, p):
    return m[:, :2] @ p + m[:, 2]


@pytest.mark.parametrize("angle", [-30, 0, 15])
def test_alignment_puts_eyes_on_canonical_positions(angle):
    size = 224
    c, d = np.array([300.0, 200.0]), 80.0
    rad = np.radians(angle)
    offset = np.array([np.cos(rad), np.sin(rad)]) * d / 2
    face = Face((250, 150, 100, 100), 0.9, c - offset, c + offset)
    m = alignment_matrix(face, size)
    right, left = _apply(m, face.right_eye), _apply(m, face.left_eye)
    np.testing.assert_allclose((right + left) / 2, np.array(EYE_CENTER) * size, atol=1e-3)
    assert abs(np.linalg.norm(left - right) - EYE_DISTANCE * size) < 1e-3
    assert abs(left[1] - right[1]) < 1e-3  # eyes horizontal after alignment


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0


def _res(box, age, g):
    return {"box": box, "age": age, "gender_prob": g}


def test_tracker_keeps_identity_and_smooths():
    tr = FaceTracker(alpha=0.5)
    a = tr.update([_res((0, 0, 100, 100), 20, 0.0), _res((300, 0, 100, 100), 60, 1.0)])
    b = tr.update([_res((305, 2, 100, 100), 70, 1.0), _res((3, 1, 100, 100), 30, 0.0)])
    ids_a = {r["age"]: r["track_id"] for r in a}
    assert b[0]["track_id"] == ids_a[60] and b[1]["track_id"] == ids_a[20]
    assert b[0]["age"] == pytest.approx(65) and b[1]["age"] == pytest.approx(25)


def test_tracker_drops_lost_faces():
    tr = FaceTracker(max_missed=2)
    tr.update([_res((0, 0, 50, 50), 30, 0.2)])
    for _ in range(3):
        tr.update([])
    assert tr.tracks == []
