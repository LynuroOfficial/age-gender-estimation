"""Face detection (YuNet) and alignment.

Detector
--------
YuNet is a small CNN face detector shipped with OpenCV (cv2.FaceDetectorYN,
~230 KB ONNX model). Compared to the Haar cascade used before, it finds rotated,
profile, small and badly lit faces, and also returns 5 facial landmarks
(eyes, nose tip, mouth corners), which are needed for alignment.

Alignment
---------
The age/gender model was trained on UTKFace "aligned & cropped" images. Measured
with YuNet on the test set, those crops have a very regular geometry:

    eye centre  at x = 0.49 * size, y = 0.29 * size
    eye distance  = 0.40 * size
    eyes horizontal (rotation ~ 0 degrees)

``align_face`` applies one similarity transform (rotation + scale + shift) that maps
the detected eyes onto exactly these positions, so faces seen at inference time look
like the faces the network was trained on.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
YUNET_PATH = ROOT / "assets" / "face_detection_yunet_2023mar.onnx"

# canonical UTKFace geometry (fractions of the crop size)
EYE_CENTER = (0.49, 0.29)
EYE_DISTANCE = 0.40


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x, y, w, h in image pixels
    score: float
    right_eye: np.ndarray  # landmarks in image pixels (right eye = on the image's left side)
    left_eye: np.ndarray

    @property
    def roll(self) -> float:
        """Head tilt in degrees."""
        dx, dy = self.left_eye - self.right_eye
        return float(np.degrees(np.arctan2(dy, dx)))


class FaceDetector:
    def __init__(self, score_threshold: float = 0.7, nms_threshold: float = 0.3, min_size: int = 40):
        if not YUNET_PATH.exists():
            raise FileNotFoundError(f"YuNet model not found: {YUNET_PATH}")
        self.min_size = min_size
        self.net = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), score_threshold, nms_threshold, 5000)

    def detect(self, bgr: np.ndarray) -> list[Face]:
        h, w = bgr.shape[:2]
        self.net.setInputSize((w, h))
        _, raw = self.net.detect(bgr)
        if raw is None:
            return []
        faces = []
        for f in raw:
            x, y, bw, bh = f[:4]
            if min(bw, bh) < self.min_size:
                continue
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(w, int(x + bw)), min(h, int(y + bh))
            faces.append(Face((x1, y1, x2 - x1, y2 - y1), float(f[14]), f[4:6].copy(), f[6:8].copy()))
        return faces


def alignment_matrix(face: Face, size: int) -> np.ndarray:
    """2x3 similarity transform that maps the face's eyes onto the UTKFace layout."""
    eyes_mid = (face.right_eye + face.left_eye) / 2.0
    eye_dist = max(np.linalg.norm(face.left_eye - face.right_eye), 1e-3)
    scale = EYE_DISTANCE * size / eye_dist
    m = cv2.getRotationMatrix2D((float(eyes_mid[0]), float(eyes_mid[1])), face.roll, scale)
    # move the eye centre to its canonical position
    m[0, 2] += EYE_CENTER[0] * size - eyes_mid[0]
    m[1, 2] += EYE_CENTER[1] * size - eyes_mid[1]
    return m


def align_face(bgr: np.ndarray, face: Face, size: int = 224) -> np.ndarray:
    """Return an aligned ``size x size`` BGR crop of ``face``."""
    m = alignment_matrix(face, size)
    return cv2.warpAffine(bgr, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
