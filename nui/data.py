"""Dataset loaders for CIFAR-10, Caltech-256 and TinyImageNet."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .masks import apply_nui


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

DATASETS = ("cifar10", "caltech256", "tinyimagenet")

TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"


# --------------------------------------------------
# NUI TRANSFORM
# --------------------------------------------------

class NUITransform:
    """Apply NUI illumination attack to a torch tensor image."""

    def __init__(self, mask_id: int, strength: float = 0.6):
        self.mask_id = mask_id
        self.strength = strength

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # Tensor C x H x W -> NumPy H x W x C
        arr = x.permute(1, 2, 0).numpy()

        # Apply illumination mask
        out = apply_nui(arr, self.mask_id, self.strength)

        # NumPy H x W x C -> Tensor C x H x W
        return torch.from_numpy(
            np.ascontiguousarray(out)
        ).permute(2, 0, 1)


# --------------------------------------------------
# IMAGE TRANSFORMS
# --------------------------------------------------

def convert_to_rgb(image):
    """Convert any PIL image to RGB."""
    return image.convert("RGB")


def build_transform(
    img_size: int,
    train: bool,
    mask_id: int | None = None,
    strength: float = 0.6,
):
    """Build image preprocessing and augmentation pipeline."""

    t = [
        transforms.Lambda(convert_to_rgb),
        transforms.Resize((img_size, img_size)),
    ]

    if train:
        t.append(transforms.RandomHorizontalFlip())

    t.append(transforms.ToTensor())

    # Attack only test images, before normalization
    if mask_id is not None:
        t.append(NUITransform(mask_id, strength))

    t.append(transforms.Normalize(MEAN, STD))

    return transforms.Compose(t)


# --------------------------------------------------
# TINY IMAGENET PREPARATION
# --------------------------------------------------

def _prepare_tiny(root: Path) -> Path:
    """Download and prepare TinyImageNet dataset."""

    base = root / "tiny-imagenet-200"

    if not base.exists():
        root.mkdir(parents=True, exist_ok=True)

        zpath = root / "tiny-imagenet-200.zip"

        print(f"Downloading TinyImageNet to {zpath} ...")

        urllib.request.urlretrieve(TINY_URL, zpath)

        with zipfile.ZipFile(zpath) as z:
            z.extractall(root)

    val = base / "val"
    ann = val / "val_annotations.txt"

    # Organize validation images into class folders
    if ann.exists():

        for line in ann.read_text().splitlines():
            fname, cls = line.split("\t")[:2]

            class_dir = val / cls
            class_dir.mkdir(exist_ok=True)

            src = val / "images" / fname

            if src.exists():
                shutil.move(str(src), str(class_dir / fname))

        shutil.rmtree(val / "images", ignore_errors=True)
        ann.unlink()

    return base


# --------------------------------------------------
# CALTECH-256 SPLIT
# --------------------------------------------------

def _caltech_split_indices(
    n: int,
    split: str,
    seed: int = 0,
    test_frac: float = 0.2,
):
    """Create reproducible train/test indices."""

    perm = np.random.RandomState(seed).permutation(n)

    cut = int(n * (1 - test_frac))

    if split == "train":
        return perm[:cut].tolist()

    return perm[cut:].tolist()


# --------------------------------------------------
# DATASET LOADER
# --------------------------------------------------

def build_dataset(
    name: str,
    root: str,
    split: str,
    img_size: int = 224,
    mask_id: int | None = None,
    strength: float = 0.6,
):
    """Return dataset and class names."""

    assert split in ("train", "test")

    assert mask_id is None or split == "test", (
        "NUI attacks are only allowed on test data."
    )

    root_p = Path(root)

    tf = build_transform(
        img_size=img_size,
        train=(split == "train"),
        mask_id=mask_id,
        strength=strength,
    )

    # CIFAR-10
    if name == "cifar10":

        ds = datasets.CIFAR10(
            root=root,
            train=(split == "train"),
            download=True,
            transform=tf,
        )

        return ds, list(ds.classes)

    # Caltech-256
    if name == "caltech256":

        ds = datasets.Caltech256(
            root=root,
            download=True,
            transform=tf,
        )

        idx = _caltech_split_indices(
            len(ds),
            split,
        )

        return Subset(ds, idx), list(ds.categories)

    # TinyImageNet
    if name == "tinyimagenet":

        base = _prepare_tiny(root_p)

        folder = base / (
            "train" if split == "train" else "val"
        )

        ds = datasets.ImageFolder(
            folder,
            transform=tf,
        )

        return ds, list(ds.classes)

    raise ValueError(
        f"Unknown dataset {name!r}. "
        f"Choose from {DATASETS}."
    )


# --------------------------------------------------
# DATALOADER
# --------------------------------------------------

def build_loader(
    ds,
    batch_size: int,
    shuffle: bool,
    workers: int = 0,
) -> DataLoader:
    """Build a DataLoader safe for macOS."""

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )