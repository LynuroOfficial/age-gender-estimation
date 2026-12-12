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

`requirements.txt` pins versions for a local Python 3.11 setup. On **Google Colab**
TensorFlow is preinstalled, so only run `pip install tabulate` there.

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

# re-evaluate a run / compare all runs
python -m src.evaluate runs/<run_name>
python -m src.compare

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

Run `python -m src.compare` after training. Test-set results:

| Model | Params | Age MAE ↓ | Gender acc ↑ |
|---|---|---|---|
| Baseline CNN (from scratch, 128 gray) | – | – | – |
| EfficientNetB0 (transfer learning) | – | – | – |
| MobileNetV3-Large | – | – | – |
| ResNet50V2 | – | – | – |

## Roadmap

- [x] Phase 1: multi-task transfer-learning model, proper evaluation
- [ ] Phase 2: modern face detector + alignment, ONNX export
- [ ] Phase 3: REST API (FastAPI) + web UI
- [ ] Phase 4: Docker packaging and deployment
