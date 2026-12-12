from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import MODEL_PATH, app

ROOT = Path(__file__).resolve().parent.parent
FACES = sorted((ROOT / "UTKFace").glob("3*_*.jpg"))[:1]  # no face photos are stored in the repo

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="ONNX model not available")
needs_face = pytest.mark.skipif(not FACES, reason="UTKFace dataset not available")


def _sample_photo() -> bytes:
    """A UTKFace crop padded into a larger photo, so the detector sees a whole head."""
    img = cv2.imread(str(FACES[0]))
    img = cv2.copyMakeBorder(img, 120, 120, 160, 160, cv2.BORDER_CONSTANT, value=(90, 110, 100))
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "dir=\"rtl\"" in r.text


@needs_face
def test_predict_finds_face(client):
    r = client.post("/api/predict", files={"file": ("p.jpg", _sample_photo(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert len(body["faces"]) >= 1
    f = body["faces"][0]
    assert 0 <= f["age"] <= 100 and f["gender"] in ("male", "female")
    assert f["age_range"][0] <= f["age"] <= f["age_range"][1]


def test_predict_no_face(client):
    blank = cv2.imencode(".png", np.full((300, 300, 3), 200, np.uint8))[1].tobytes()
    r = client.post("/api/predict", files={"file": ("b.png", blank, "image/png")})
    assert r.status_code == 200 and r.json()["faces"] == []


def test_predict_rejects_non_image(client):
    r = client.post("/api/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


@needs_face
def test_stream(client):
    with client.websocket_connect("/api/stream") as ws:
        for _ in range(2):
            ws.send_bytes(_sample_photo())
            data = ws.receive_json()
        assert data["faces"] and data["faces"][0]["id"] >= 1
