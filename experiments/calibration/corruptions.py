"""Re-implementation of six CIFAR-10-C corruptions (Hendrycks & Dietterich, ICLR 2019).

Severity constants are copied verbatim from
https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_cifar_c.py
(fetched 2026-12-16, latest commit touching the file ca360085d57889288c4143fddd8a707bbcae01bd,
file sha256 f865ae91dffb2b4834292ce05c876bf3d77f36417f70075a2b5259348b0c83a5).

Deviations from the original script (also recorded in the run artifact):
* No PIL / scikit-image / Wand. ``gaussian_blur`` uses ``scipy.ndimage.gaussian_filter`` with
  the same defaults skimage.filters.gaussian passes to it (mode="nearest", truncate=4.0, no blur
  across channels). ``brightness`` uses the closed form of skimage's rgb2hsv -> V+c -> hsv2rgb
  round trip (with H and S fixed, RGB scales linearly with V). ``pixelate`` re-implements Pillow's
  BOX resampling coefficient rule (two separable passes, uint8 rounding after each pass).
* Noise is drawn from a seeded ``numpy.random.Generator`` per (corruption, severity), so the
  realisations differ from the released CIFAR-10-C .npy files (same distribution).
* Output is cast with ``np.uint8`` truncation exactly as the original save loop does.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter

SOURCE_URL = "https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_cifar_c.py"
SOURCE_COMMIT = "ca360085d57889288c4143fddd8a707bbcae01bd"
SOURCE_SHA256 = "f865ae91dffb2b4834292ce05c876bf3d77f36417f70075a2b5259348b0c83a5"

SEVERITY_PARAMS: dict[str, tuple[float, ...]] = {
    "gaussian_noise": (0.04, 0.06, 0.08, 0.09, 0.10),  # std of additive N(0, c^2) on [0,1] pixels
    "shot_noise": (500, 250, 100, 75, 50),  # Poisson rate multiplier
    "gaussian_blur": (0.4, 0.6, 0.7, 0.8, 1.0),  # sigma in pixels
    "contrast": (0.75, 0.5, 0.4, 0.3, 0.15),  # contrast factor around per-channel mean
    "brightness": (0.05, 0.1, 0.15, 0.2, 0.3),  # additive shift of HSV value channel
    "pixelate": (0.95, 0.9, 0.85, 0.75, 0.65),  # downscale factor, BOX down then BOX up
}
CORRUPTIONS = tuple(SEVERITY_PARAMS)


def _param(name: str, severity: int) -> float:
    if not 1 <= severity <= 5:
        raise ValueError("severity must be in 1..5")
    return SEVERITY_PARAMS[name][severity - 1]


def _to_uint8(x01: np.ndarray) -> np.ndarray:
    return np.uint8(np.clip(x01, 0, 1) * 255)


def gaussian_noise(x: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    c = _param("gaussian_noise", severity)
    xf = x / 255.0
    return _to_uint8(xf + rng.normal(size=xf.shape, scale=c))


def shot_noise(x: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    c = _param("shot_noise", severity)
    xf = x / 255.0
    return _to_uint8(rng.poisson(xf * c) / c)


def gaussian_blur(x: np.ndarray, severity: int, rng: np.random.Generator | None = None) -> np.ndarray:
    c = _param("gaussian_blur", severity)
    xf = x / 255.0
    sigma = (0, c, c, 0) if xf.ndim == 4 else (c, c, 0)
    return _to_uint8(gaussian_filter(xf, sigma=sigma, mode="nearest", truncate=4.0))


def contrast(x: np.ndarray, severity: int, rng: np.random.Generator | None = None) -> np.ndarray:
    c = _param("contrast", severity)
    xf = x / 255.0
    axes = (-3, -2)  # per image, per channel mean (original: np.mean(x, axis=(0, 1)) on HxWxC)
    means = xf.mean(axis=axes, keepdims=True)
    return _to_uint8((xf - means) * c + means)


def brightness(x: np.ndarray, severity: int, rng: np.random.Generator | None = None) -> np.ndarray:
    c = _param("brightness", severity)
    xf = x / 255.0
    v = xf.max(axis=-1, keepdims=True)
    v_new = np.clip(v + c, 0, 1)
    safe_v = np.where(v > 0, v, 1.0)
    # H,S fixed => RGB scales with V; for black pixels skimage gives S=0, so output is gray v_new.
    out = np.where(v > 0, xf * (v_new / safe_v), np.broadcast_to(v_new, xf.shape))
    return _to_uint8(out)


def _box_coeffs(in_size: int, out_size: int) -> np.ndarray:
    """Pillow ImagingResample coefficient rule for the BOX filter, as a dense (out, in) matrix."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 0.5 * filterscale
    w = np.zeros((out_size, in_size))
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size)
        for xi in range(xmin, xmax):
            t = (xi - center + 0.5) / filterscale
            w[xx, xi] = 1.0 if -0.5 < t <= 0.5 else 0.0
        total = w[xx].sum()
        if total > 0:
            w[xx] /= total
    return w


def _resize_box(x: np.ndarray, out_size: int) -> np.ndarray:
    """Separable Pillow-style BOX resize of uint8 (..., H, W, C): horizontal pass then vertical."""
    h, w = x.shape[-3], x.shape[-2]
    cw = _box_coeffs(w, out_size)
    ch = _box_coeffs(h, out_size)
    tmp = np.einsum("ow,...hwc->...hoc", cw, x.astype(np.float64))
    tmp = np.clip(np.floor(tmp + 0.5), 0, 255)
    out = np.einsum("oh,...hwc->...owc", ch, tmp)
    return np.clip(np.floor(out + 0.5), 0, 255).astype(np.uint8)


def pixelate(x: np.ndarray, severity: int, rng: np.random.Generator | None = None) -> np.ndarray:
    c = _param("pixelate", severity)
    size = x.shape[-2]
    small = _resize_box(x, int(size * c))
    return _resize_box(small, size)


FUNCS: dict[str, Callable[..., np.ndarray]] = {
    "gaussian_noise": gaussian_noise,
    "shot_noise": shot_noise,
    "gaussian_blur": gaussian_blur,
    "contrast": contrast,
    "brightness": brightness,
    "pixelate": pixelate,
}


def corrupt(x: np.ndarray, name: str, severity: int, seed: int, chunk: int = 2000) -> np.ndarray:
    """Apply corruption ``name`` at ``severity`` to uint8 images (N, H, W, C); deterministic in seed."""
    if x.dtype != np.uint8 or x.ndim != 4:
        raise ValueError("expected uint8 array of shape (N, H, W, C)")
    rng = np.random.default_rng([seed, CORRUPTIONS.index(name), severity])
    fn = FUNCS[name]
    return np.concatenate([fn(x[i : i + chunk], severity, rng) for i in range(0, len(x), chunk)])
