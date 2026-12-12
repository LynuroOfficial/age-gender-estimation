# Age & Gender Estimation from Face Images

[![CI](https://github.com/LynuroOfficial/age-gender-estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/LynuroOfficial/age-gender-estimation/actions/workflows/ci.yml)

Deep-learning system that estimates a person's **age** (regression) and **gender**
(classification) from a face photo or a live webcam stream, trained on the
[UTKFace](https://susanqq.github.io/UTKFace/) dataset.

A single network with a shared feature extractor and two output heads
(multi-task learning). The project compares a CNN trained from scratch against
ImageNet-pretrained backbones (transfer learning).

```
              ┌──────────────────────┐      ┌─> Dense -> age    (years, Huber loss)
 face image ─>│ backbone (EfficientNet│─GAP─┤
 224x224 RGB  │ / MobileNetV3 / ...)  │      └─> Dense -> gender (sigmoid, BCE loss)
              └──────────────────────┘
```

## Quick start (web app)

```bash
pip install -r requirements.txt
uvicorn app.main:app            # open http://127.0.0.1:8000
```

Upload a photo or turn on the webcam. Every face gets its most likely age, a
calibrated 80 % age interval ("with 80 % confidence the age is between A and B")
and a gender with its confidence.

The interval comes from split conformal prediction (`python -m src.calibrate`):
per predicted-age group, the 80th percentile of validation errors. On the test
set the real age falls inside the interval 80.6 % of the time. Widths range from
±1.3 years (age 0-5) to ±12.6 years (70+). Interactive API documentation: http://127.0.0.1:8000/docs

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | service status |
| `POST /api/predict` | multipart image -> JSON with one entry per face |
| `WS /api/stream` | webcam: binary JPEG frames in, JSON out; per-connection face tracking |

Images are processed in memory and never stored. The server needs only
onnxruntime and OpenCV, not TensorFlow. The trained model ships in
`models/age_gender_mobilenetv3.onnx` (13 MB); set `MODEL_PATH` to use another one.

## Docker

```bash
docker build -t age-gender .
docker run -p 7860:7860 age-gender     # open http://localhost:7860
```

The image contains only the run-time dependencies (`requirements-app.txt`:
FastAPI, ONNX Runtime, headless OpenCV), no TensorFlow, and runs as a non-root
user with a health check on `/api/health`.

### Online demo (no server)

**Live demo: https://huggingface.co/spaces/lynuro/age-gender**

The online demo runs the whole pipeline in the visitor's browser with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/): YuNet detection,
alignment, the MobileNetV3 model, the calibrated interval and the live tracker are
ported to JavaScript in `app/static/engine.js`. Photos never leave the device and
no server is needed, so it is hosted for free as a static site.

```bash
python scripts/build_web.py      # -> web_dist/ (any static host: HF Static Space, GitHub Pages)
```

The interface is the same file set as the FastAPI app; `app.js` uses the local
engine when `engine.js` is loaded and the server API otherwise. On six test photos
the browser and the Python server agree on gender in all cases and on age within
1.7 years (mostly under 1 year), against a model error of about 5 years.

## Continuous integration

GitHub Actions (`.github/workflows/ci.yml`) runs on every push:
the test suite in a TensorFlow-free environment, then a Docker build with a
smoke test against `/api/health`.

## Project structure

```
├── app/
│   ├── main.py           FastAPI service: REST + WebSocket API, serves the web UI
│   └── static/           web interface (HTML/CSS/JS, Persian, right-to-left)
├── models/               trained ONNX model used by the app
├── configs/config.yaml   all hyper-parameters in one place
├── src/
│   ├── data.py           filename parsing, stratified train/val/test split, tf.data pipeline + augmentation
│   ├── model.py          baseline CNN and pretrained backbones, two-head model
│   ├── train.py          two-stage training (frozen backbone -> fine-tuning)
│   ├── evaluate.py       test metrics, per-group error analysis, plots
│   ├── compare.py        comparison table of all runs
│   ├── benchmark.py      inference speed of every model
│   ├── export_onnx.py    Keras -> ONNX export with output check
│   ├── face.py           YuNet face detection + landmark-based alignment
│   ├── tracking.py       multi-face tracking and smoothing for video
│   ├── inference.py      photo / video / webcam prediction (ONNX or Keras)
│   └── eval_pipeline.py  detection pipeline comparison on synthetic photos
├── tests/                unit tests
├── assets/               face detectors: YuNet (OpenCV Zoo, MIT licence) and Haar cascade (comparison only)
└── legacy/               first version of the project (notebooks)
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

On **Google Colab** TensorFlow is preinstalled, so only run `pip install tabulate` there.
Models saved by a newer Keras cannot be loaded by an older one: keep the local
TensorFlow/Keras at least as new as the one used for training.

Download UTKFace ("Aligned & Cropped Faces") and extract it so the images are in `UTKFace/`.

## Usage

```bash
# train (default: EfficientNetB0); results go to runs/<backbone>_<time>/
python -m src.train
python -m src.train --backbone baseline       # original CNN, for comparison
python -m src.train --backbone mobilenetv3
python -m src.train --backbone resnet50

# quick smoke test on 500 images
python -m src.train --limit 500 --epochs-head 1 --epochs-finetune 1

# re-evaluate a run / compare all runs / measure speed
python -m src.evaluate runs/<run_name>
python -m src.compare
python -m src.benchmark

# export to ONNX (faster, no TensorFlow needed at inference time)
python -m src.export_onnx runs/mobilenetv3

# inference (default model: runs/mobilenetv3/model.onnx)
python -m src.inference --image photo.jpg
python -m src.inference --webcam
python -m src.inference --video clip.mp4 --out result.mp4

# compare face-detection pipelines (Haar vs. YuNet + alignment)
python -m src.eval_pipeline --n 1000

# tests
pytest -q
```

Each run folder contains the config, the data splits, training curves
(CSV + TensorBoard), the best model, `metrics.json` and evaluation figures:
predicted-vs-real scatter, MAE per age group, error histogram, gender
confusion matrix and the worst predictions.

## Results

Held-out test set: 3,553 images (15 % of UTKFace), trained on a Colab T4 GPU.

| Model | Params | Age MAE ↓ | Age RMSE ↓ | Error ≤ 5 y | Gender acc ↑ | CPU ms/face ↓ | Train time |
|---|---|---|---|---|---|---|---|
| Baseline CNN (from scratch, 128 gray) | 1.77 M | 6.09 | 8.60 | 55.2 % | 87.7 % | 4.8 | 16 min |
| EfficientNetB0 (transfer learning) | 4.54 M | 5.00 | **7.09** | 62.2 % | 92.8 % | 43.7 | 106 min |
| **MobileNetV3-Large (transfer learning)** | 3.37 M | **5.00** | 7.18 | **62.8 %** | **93.1 %** | **18.3** | 102 min |

CPU speed: single face, laptop CPU, `python -m src.benchmark`.

**Chosen model: MobileNetV3-Large.** Same accuracy as EfficientNetB0 at 2.4x the speed
(~55 faces/s on CPU), which matters for the real-time webcam demo.

Age MAE per age group (years):

| | 0-12 | 13-20 | 21-30 | 31-40 | 41-50 | 51-60 | 61-70 | 70+ |
|---|---|---|---|---|---|---|---|---|
| Baseline | 3.0 | 7.1 | 4.2 | 5.8 | 8.2 | 9.2 | 10.1 | 13.3 |
| EfficientNetB0 | 2.2 | 5.5 | 3.7 | 5.5 | 7.5 | 7.3 | 7.2 | 8.4 |
| MobileNetV3 | 2.0 | 4.9 | 3.5 | 5.8 | 7.3 | 7.3 | 7.5 | 9.8 |

Errors grow with age, where UTKFace has far fewer samples.

## Inference pipeline

```
frame -> YuNet face detector (box + 5 landmarks)
      -> alignment: eyes mapped to the UTKFace layout (rotation + scale)
      -> MobileNetV3 model, all faces in one batch (ONNX Runtime)
      -> per-face tracking + smoothing (video)
```

The UTKFace crops have a fixed geometry (measured with YuNet: eye centre at
(0.49, 0.29) of the image, eye distance 0.40 of its width, eyes horizontal).
Every detected face is warped to the same geometry, so the network sees faces
like the ones it was trained on.

Comparison on 1,000 synthetic photos built from test faces (random size, position
and head tilt up to ±30°, `python -m src.eval_pipeline`):

| Pipeline | Faces found | Age MAE | Gender acc |
|---|---|---|---|
| Ideal (original UTKFace crop) | 100 % | 5.17 | 93.9 % |
| Haar cascade + square crop (phase 1) | 50.0 % | 7.53 | 88.4 % |
| **YuNet + alignment (phase 2)** | **99.7 %** | **5.99** | **90.3 %** |

Without head tilt, YuNet + alignment reaches 5.45 years, close to the ideal 5.22.

Speed (laptop CPU, 640x480 frame, one face): detection 18 ms + model 6 ms,
**~37 FPS end to end**. The ONNX model gives the same outputs as Keras
(max difference 2e-5 years) and is 3x faster.

## Data and licence notes

UTKFace is provided for non-commercial research purposes only; the shipped
model is trained on it and inherits that restriction. Gender labels in UTKFace
are binary, and the dataset is unbalanced across age and ethnicity (see the
per-group errors above), so predictions are estimates of apparent age and
should not be used for decisions about individuals.

## Roadmap

- [x] Phase 1: multi-task transfer-learning model, proper evaluation
- [x] Phase 2: modern face detector + alignment, ONNX export, multi-face tracking
- [x] Phase 3: REST + WebSocket API (FastAPI) and web interface
- [x] Phase 4: Docker image, CI, in-browser online demo (Hugging Face Spaces)
