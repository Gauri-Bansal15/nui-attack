"""t-SNE of deep features: clean vs NUI-attacked test samples.

Example:
    python -m nui.tsne --dataset cifar10 --model mobilenetv3 --mask 5
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from torch.utils.data import Subset

from .data import DATASETS, build_dataset, build_loader
from .models import MODEL_NAMES, build_model, strip_head
from .utils import get_device, set_seed


@torch.no_grad()
def extract(model, loader, device):
    model.eval()
    feats, ys = [], []
    for x, y in loader:
        feats.append(model(x.to(device)).flatten(1).cpu())
        ys.append(y)
    return torch.cat(feats).numpy(), torch.cat(ys).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    ap.add_argument("--model", choices=MODEL_NAMES, default="mobilenetv3")
    ap.add_argument("--mask", type=int, default=1)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--n-samples", type=int, default=2000)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    set_seed(a.seed)
    dev = get_device()
    ck = torch.load(Path(a.ckpt_dir) / f"{a.dataset}_{a.model}.pt", map_location="cpu")
    model = build_model(a.model, ck["num_classes"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model = strip_head(model, a.model).to(dev)

    clean_ds, _ = build_dataset(a.dataset, a.data_root, "test", ck["img_size"])
    adv_ds, _ = build_dataset(a.dataset, a.data_root, "test", ck["img_size"], a.mask, a.strength)
    idx = np.random.RandomState(a.seed).permutation(len(clean_ds))[: a.n_samples].tolist()
    fc, yc = extract(model, build_loader(Subset(clean_ds, idx), 64, False, a.workers), dev)
    fa, _ = extract(model, build_loader(Subset(adv_ds, idx), 64, False, a.workers), dev)

    out = Path(a.out_dir) / f"{a.dataset}_{a.model}"
    out.mkdir(parents=True, exist_ok=True)
    emb = TSNE(n_components=2, init="pca", perplexity=30, random_state=a.seed).fit_transform(
        np.concatenate([fc, fa]))
    ec, ea = emb[: len(fc)], emb[len(fc):]

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for axis, e, title in ((ax[0], ec, "Clean"), (ax[1], ea, f"NUI mask {a.mask}")):
        axis.scatter(e[:, 0], e[:, 1], c=yc, cmap="tab10" if len(set(yc)) <= 10 else "nipy_spectral",
                     s=6, alpha=0.8)
        axis.set_title(f"t-SNE: {title}")
        axis.set_xticks([]); axis.set_yticks([])
    plt.tight_layout()
    plt.savefig(out / f"tsne_mask{a.mask}.png", dpi=200)

    plt.figure(figsize=(6, 5))
    plt.scatter(ec[:, 0], ec[:, 1], s=6, alpha=0.6, label="clean")
    plt.scatter(ea[:, 0], ea[:, 1], s=6, alpha=0.6, label=f"NUI mask {a.mask}")
    plt.legend(); plt.title("Clean vs attacked (joint t-SNE)")
    plt.tight_layout()
    plt.savefig(out / f"tsne_joint_mask{a.mask}.png", dpi=200)
    print(f"saved t-SNE plots to {out}")


if __name__ == "__main__":
    main()
