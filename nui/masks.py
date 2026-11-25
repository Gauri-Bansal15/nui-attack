"""
Twelve non-linear, spatially varying illumination masks (pure NumPy).

Each mask function maps normalised pixel coordinates X, Y in [-1, 1] to a
coefficient map M in [-1, 1]. The attack is

    out = clip(img * (1 + strength * M), 0, 1)

so M > 0 brightens a region and M < 0 darkens it, while the image content
stays recognisable. No access to any model (weights/gradients) is needed.

NOTE: These are our own parameterised non-linear families written for this
course project. The original paper (Jain et al., IEEE TAI 2025) defines its own
12 equations; to reproduce the paper exactly, replace the bodies of the
functions below (keep the signature and the MASKS registry).
"""
from __future__ import annotations

import numpy as np


def _grid(h: int, w: int):
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    return np.meshgrid(xs, ys)  # X, Y each of shape (h, w)


def _norm(m: np.ndarray) -> np.ndarray:
    peak = float(np.abs(m).max())
    return (m / peak).astype(np.float32) if peak > 1e-8 else m.astype(np.float32)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---- the 12 mask families ---------------------------------------------------
def mask_1(X, Y):   # checker-like sinusoidal lighting
    return np.sin(np.pi * 1.5 * X) * np.cos(np.pi * 1.5 * Y)

def mask_2(X, Y):   # central spotlight (bright centre, dark corners)
    return 2.0 * np.exp(-(X**2 + Y**2) / (2 * 0.45**2)) - 1.0

def mask_3(X, Y):   # inverse vignette (dark centre, bright edges)
    return -mask_2(X, Y)

def mask_4(X, Y):   # smooth diagonal light gradient
    return np.tanh(2.0 * (X + Y))

def mask_5(X, Y):   # horizontal light/dark bands
    return np.sin(2 * np.pi * 1.0 * X + 0.5)

def mask_6(X, Y):   # vertical light/dark bands
    return np.sin(2 * np.pi * 1.0 * Y - 0.5)

def mask_7(X, Y):   # saddle (quadratic): bright left/right, dark top/bottom
    return X**2 - Y**2

def mask_8(X, Y):   # off-centre spotlight (upper-right)
    return 2.0 * np.exp(-((X - 0.5) ** 2 + (Y + 0.5) ** 2) / (2 * 0.35**2)) - 1.0

def mask_9(X, Y):   # cubic gradient
    return X**3 + Y**3

def mask_10(X, Y):  # radial ripples fading outwards
    r = np.sqrt(X**2 + Y**2)
    return np.cos(2 * np.pi * 1.5 * r) / (1.0 + 2.0 * r)

def mask_11(X, Y):  # soft-edged cast shadow along a tilted line
    t = np.deg2rad(30.0)
    return 2.0 * _sigmoid(6.0 * (X * np.cos(t) + Y * np.sin(t))) - 1.0

def mask_12(X, Y):  # hybrid: spotlight modulated by sinusoid
    return np.exp(-(X**2 + Y**2)) * np.sin(np.pi * 2.0 * X) + 0.5 * np.tanh(2.0 * Y)


MASKS = {i: f for i, f in enumerate(
    [mask_1, mask_2, mask_3, mask_4, mask_5, mask_6,
     mask_7, mask_8, mask_9, mask_10, mask_11, mask_12], start=1)}

MASK_DESCRIPTIONS = {
    1: "sinusoidal checker", 2: "central spotlight", 3: "inverse vignette",
    4: "diagonal tanh gradient", 5: "horizontal bands", 6: "vertical bands",
    7: "quadratic saddle", 8: "off-centre spotlight", 9: "cubic gradient",
    10: "radial ripples", 11: "tilted soft shadow", 12: "spotlight x sinusoid",
}


def get_mask(mask_id: int, h: int, w: int) -> np.ndarray:
    """Return the (h, w) coefficient map in [-1, 1] for mask `mask_id` (1..12)."""
    if mask_id not in MASKS:
        raise ValueError(f"mask_id must be in 1..12, got {mask_id}")
    X, Y = _grid(h, w)
    return _norm(MASKS[mask_id](X, Y))


def apply_nui(img: np.ndarray, mask_id: int, strength: float = 0.6) -> np.ndarray:
    """Apply NUI mask to an HxWxC float image in [0, 1]."""
    h, w = img.shape[:2]
    m = get_mask(mask_id, h, w)
    if img.ndim == 3:
        m = m[..., None]
    return np.clip(img * (1.0 + strength * m), 0.0, 1.0).astype(img.dtype)
