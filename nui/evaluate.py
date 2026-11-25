"""Stages 2 & 3: evaluate on clean test data, then under each of the 12 NUI masks.

Example:
    python -m nui.evaluate --dataset cifar10 --model mobilenetv3
Writes results/<dataset>_<model>/{metrics.csv, per_class.csv, accuracy.png}.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from tqdm import tqdm

from .data import DATASETS, build_dataset, build_loader
from .masks import MASKS
from .models import MODEL_NAMES, build_model
from .utils import get_device, set_seed


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in tqdm(loader, leave=False):
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def summarize(y, p, n_classes):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    cm = confusion_matrix(y, p, labels=list(range(n_classes)))
    per_class = cm.diagonal() / np.maximum(cm.sum(1), 1)
    return {"accuracy": float((y == p).mean()), "precision": pr, "recall": rc, "f1": f1}, per_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    ap.add_argument("--model", choices=MODEL_NAMES, required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--strength", type=float, default=0.6, help="mask strength in (0,1]")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    set_seed(a.seed)
    dev = get_device()
    ck = torch.load(Path(a.ckpt_dir) / f"{a.dataset}_{a.model}.pt", map_location="cpu")
    n, classes, size = ck["num_classes"], ck["classes"], ck["img_size"]
    model = build_model(a.model, n, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(dev)

    rows, per_class = [], {}
    for mid in [None] + list(MASKS):
        name = "clean" if mid is None else f"mask_{mid}"
        ds, _ = build_dataset(a.dataset, a.data_root, "test", size, mid, a.strength)
        y, p = predict(model, build_loader(ds, a.batch_size, False, a.workers), dev)
        m, pc = summarize(y, p, n)
        rows.append({"condition": name, **m})
        per_class[name] = pc
        print(f"{name:8s} acc={m['accuracy']:.4f} f1={m['f1']:.4f}")

    out = Path(a.out_dir) / f"{a.dataset}_{a.model}"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(per_class, index=classes).to_csv(out / "per_class.csv")

    plt.figure(figsize=(9, 4))
    plt.bar(df["condition"], df["accuracy"], color=["#2a9d8f"] + ["#e76f51"] * len(MASKS))
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Accuracy")
    plt.title(f"{a.model} on {a.dataset}: clean vs NUI masks")
    plt.tight_layout()
    plt.savefig(out / "accuracy.png", dpi=200)
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
