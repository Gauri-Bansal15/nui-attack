"""Render a grid: original image + the 12 NUI variants (no model needed).

Example:
    python -m nui.visualize --image photo.jpg
    python -m nui.visualize --dataset cifar10   # uses a few CIFAR-10 test images
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .masks import MASK_DESCRIPTIONS, MASKS, apply_nui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="*", default=[])
    ap.add_argument("--dataset", choices=["cifar10"], default=None)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--out", default="results/mask_grid.png")
    a = ap.parse_args()

    imgs = [Image.open(p).convert("RGB").resize((a.size, a.size)) for p in a.image]
    if a.dataset == "cifar10":
        from torchvision import datasets
        ds = datasets.CIFAR10(a.data_root, train=False, download=True)
        imgs += [ds[i][0].resize((a.size, a.size)) for i in range(4)]
    if not imgs:
        raise SystemExit("give --image PATH... or --dataset cifar10")

    cols = 1 + len(MASKS)
    fig, axes = plt.subplots(len(imgs), cols, figsize=(1.6 * cols, 1.7 * len(imgs)), squeeze=False)
    for r, im in enumerate(imgs):
        arr = np.asarray(im, dtype=np.float32) / 255.0
        axes[r][0].imshow(arr)
        if r == 0:
            axes[r][0].set_title("original", fontsize=7)
        for c, mid in enumerate(MASKS, start=1):
            axes[r][c].imshow(apply_nui(arr, mid, a.strength))
            if r == 0:
                axes[r][c].set_title(f"{mid}: {MASK_DESCRIPTIONS[mid]}", fontsize=6)
    for ax in axes.ravel():
        ax.axis("off")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(a.out, dpi=200)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
