# Age & Gender Estimation from Face Images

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

## Project structure

```
├── configs/config.yaml   all hyper-parameters in one place
├── src/
│   ├── data.py           filename parsing, stratified train/val/test split, tf.data pipeline + augmentation
│   ├── model.py          baseline CNN and pretrained backbones, two-head model
│   ├── train.py          two-stage training (frozen backbone -> fine-tuning)
│   ├── evaluate.py       test metrics, per-group error analysis, plots
│   ├── compare.py        comparison table of all runs
│   └── inference.py      predict on an image or webcam
├── tests/                unit tests
├── assets/               face detector (Haar cascade)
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

# inference
python -m src.inference --model runs/<run_name>/final_model.keras --image photo.jpg
python -m src.inference --model runs/<run_name>/final_model.keras --webcam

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

## Roadmap

- [x] Phase 1: multi-task transfer-learning model, proper evaluation
- [ ] Phase 2: modern face detector + alignment, ONNX export
- [ ] Phase 3: REST API (FastAPI) + web UI
- [ ] Phase 4: Docker packaging and deployment
