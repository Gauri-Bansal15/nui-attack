"""Stage 1: train a CNN on the ORIGINAL (clean) training set.

Example:
    python -m nui.train --dataset cifar10 --model mobilenetv3 --epochs 5
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from .data import DATASETS, build_dataset, build_loader
from .models import MODEL_NAMES, build_model
from .utils import get_device, set_seed


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    set_seed(a.seed)
    dev = get_device()
    train_ds, classes = build_dataset(a.dataset, a.data_root, "train", a.img_size)
    test_ds, _ = build_dataset(a.dataset, a.data_root, "test", a.img_size)
    tr = build_loader(train_ds, a.batch_size, True, a.workers)
    te = build_loader(test_ds, a.batch_size, False, a.workers)

    model = build_model(a.model, len(classes), not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(1, a.epochs + 1):
        model.train()
        pbar = tqdm(tr, desc=f"epoch {ep}/{a.epochs}")
        for x, y in pbar:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        print(f"  clean test acc: {accuracy(model, te, dev):.4f}")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.dataset}_{a.model}.pt"
    torch.save({"state_dict": model.state_dict(), "num_classes": len(classes),
                "classes": classes, "img_size": a.img_size}, path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
