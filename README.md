# Non-Uniform Illumination (NUI) Attack on CNNs

![tests](https://github.com/<your-username>/nui-attack/actions/workflows/ci.yml/badge.svg)

**CSET225 – Intelligent Model Design using AI · Batch EB31 · Odd Semester 2026-27**
Team: Gauri Bansal (s24cseu0778), Garima Pandey (s24cseu0781)

A **black-box, model-agnostic** attack that fools image classifiers using natural-looking,
spatially non-uniform lighting changes (shadows, glare, uneven brightness) instead of
pixel-level adversarial noise. No gradients or weights are ever accessed.

Based on: A. Jain, S. R. Dubey, S. K. Singh, K. Santosh and B. B. Chaudhuri,
*"Non-Uniform Illumination Attack for Fooling Convolutional Neural Networks,"*
IEEE Transactions on Artificial Intelligence, March 2025.

## Method

```
Train on clean train set  ->  Test on clean test set  ->  Test on NUI-perturbed test set (12 masks)
                                   (baseline)                 accuracy / precision / recall / F1
                                                              per-class accuracy, t-SNE of features
```

Each mask `M(x, y) ∈ [-1, 1]` is a non-linear function of normalised pixel coordinates.
The attacked image is `clip(img · (1 + strength · M), 0, 1)`, so some regions get brighter
and others darker. The attack touches **test data only**; training data is never modified.

| Item | Choices |
|---|---|
| Models | VGG16-BN, ResNet-50, MobileNetV3-small, InceptionV3 (torchvision, ImageNet-pretrained, fine-tuned) |
| Datasets | CIFAR-10, Caltech-256 (80/20 split, seed 0), TinyImageNet |
| Metrics | Accuracy, macro Precision / Recall / F1, per-class accuracy |
| Explainability | t-SNE of deep features (clean vs attacked) |

> **Note on the masks.** `nui/masks.py` implements 12 parameterised non-linear mask families
> written for this project (spotlights, vignettes, sinusoidal bands, tanh/cubic gradients,
> soft shadows, ripples, hybrids). They follow the idea of the paper but are not guaranteed to be
> its exact equations. To reproduce the paper exactly, swap the function bodies in `masks.py`.

## Project structure

```
nui-attack/
├── nui/
│   ├── masks.py       # the 12 NUI masks + apply_nui()   (pure NumPy)
│   ├── data.py        # CIFAR-10 / Caltech-256 / TinyImageNet loaders, NUI transform
│   ├── models.py      # VGG, ResNet, MobileNetV3-small, InceptionV3
│   ├── train.py       # Stage 1: train on clean data
│   ├── evaluate.py    # Stages 2-3: clean + 12-mask evaluation, metrics, plots
│   ├── tsne.py        # t-SNE feature visualisation
│   └── visualize.py   # grid of original vs 12 masked images
├── tests/test_masks.py
├── scripts/run_all.sh # full 4 models x 3 datasets grid
├── requirements.txt
└── .github/workflows/ci.yml
```

## Setup

```bash
git clone https://github.com/<your-username>/nui-attack.git
cd nui-attack
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # sanity-check the masks
```

## Usage

```bash
# 0. Preview the 12 masks on images (no training needed)
python -m nui.visualize --dataset cifar10          # or: --image my_photo.jpg

# 1. Train on clean data
python -m nui.train --dataset cifar10 --model mobilenetv3 --epochs 5

# 2+3. Clean baseline and all 12 NUI masks
python -m nui.evaluate --dataset cifar10 --model mobilenetv3 --strength 0.6

# 4. t-SNE (clean vs attacked), e.g. mask 5
python -m nui.tsne --dataset cifar10 --model mobilenetv3 --mask 5

# Everything (long; GPU recommended)
bash scripts/run_all.sh
```

Models: `vgg | resnet | mobilenetv3 | inceptionv3`  ·  Datasets: `cifar10 | caltech256 | tinyimagenet`

Outputs go to `results/<dataset>_<model>/`: `metrics.csv`, `per_class.csv`, `accuracy.png`,
`tsne_*.png`. Datasets download automatically into `data/`. Use `--img-size` / `--epochs` /
`--batch-size` to fit your hardware (e.g. `--img-size 64` for a quick CPU run).

## License

MIT – see [LICENSE](LICENSE).

---

## Experimental Results

### Experimental Setup

| Parameter | Configuration |
|---|---|
| Dataset | CIFAR-10 |
| Models | MobileNetV3, ResNet-50 |
| Training epochs | 5 |
| Evaluation strength | 0.6 |
| Evaluation conditions | Clean + 12 NUI masks |
| GPU | NVIDIA Tesla T4 |
| Framework | PyTorch |

### 1. Training Performance

The following table reports the clean test accuracy recorded during the experiments.

| Epoch | MobileNetV3 | ResNet-50 |
|---|---:|---:|
| 1 | 91.74% | 95.59% |
| 2 | 93.43% | 95.37% |
| 3 | 93.64% | 96.15% |
| 4 | 94.00% | 95.79% |
| 5 | 94.44% | 96.01% |

### 2. MobileNetV3: NUI Evaluation

| Condition | Accuracy | F1 Score |
|---|---:|---:|
| Clean | 94.44% | 94.45% |
| Mask 1 | 78.15% | 79.06% |
| Mask 2 | 86.25% | 86.46% |
| Mask 3 | 85.34% | 85.67% |
| Mask 4 | 86.91% | 87.20% |
| Mask 5 | 64.54% | 64.96% |
| Mask 6 | 74.14% | 74.13% |
| Mask 7 | 91.28% | 91.39% |
| Mask 8 | 84.64% | 84.75% |
| Mask 9 | 93.87% | 93.89% |
| Mask 10 | 77.36% | 78.36% |
| Mask 11 | 85.93% | 86.37% |
| Mask 12 | 82.00% | 82.73% |

**Observation:** Mask 5 produced the lowest accuracy (64.54%), a decrease of 29.90 percentage points compared with clean accuracy.

### 3. ResNet-50: NUI Evaluation

| Condition | Accuracy | F1 Score |
|---|---:|---:|
| Clean | 96.01% | 96.02% |
| Mask 1 | 84.45% | 84.93% |
| Mask 2 | 91.15% | 91.24% |
| Mask 3 | 89.18% | 89.39% |
| Mask 4 | 91.28% | 91.43% |
| Mask 5 | 72.50% | 73.82% |

**Observation:** Mask 5 produced an accuracy of 72.50%, a decrease of 23.51 percentage points compared with clean accuracy.

**Evaluation status:** ResNet-50 evaluation is partial. Results for Masks 6–12 have not yet been obtained and are not included.

### 4. Key Findings

- ResNet-50 achieved 96.01% clean accuracy, compared with 94.44% for MobileNetV3.
- Both models experienced a substantial accuracy reduction under Mask 5.
- MobileNetV3's lowest recorded accuracy was 64.54%.
- ResNet-50's lowest accuracy among the evaluated masks was 72.50%.
- A complete comparison requires the remaining ResNet-50 mask evaluations.

### 5. Current Research Status

| Task | Status |
|---|---|
| CIFAR-10 MobileNetV3 training | Completed |
| CIFAR-10 MobileNetV3 evaluation | Completed |
| CIFAR-10 ResNet-50 training | Completed |
| CIFAR-10 ResNet-50 evaluation | Partially completed |
| VGG experiments | Pending |
| InceptionV3 experiments | Pending |
| Additional dataset experiments | Pending |
