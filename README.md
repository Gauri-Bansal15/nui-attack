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

## Results

Fill in after running the experiments (accuracy under attack, `strength = 0.6`):

| Dataset | Model | Clean | Mask 1 | … | Mask 12 |
|---|---|---|---|---|---|
| CIFAR-10 | MobileNetV3-small | | | | |
| … | | | | | |

## License

MIT – see [LICENSE](LICENSE).
