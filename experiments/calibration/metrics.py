"""Calibration metrics (numpy only) with a fast paired bootstrap.

Every metric used here is a mean over examples of a per-example vector (accuracy, NLL, Brier),
or a sum over bins of |sum over examples in bin of (confidence - correct)| / n (ECE variants).
Both are linear in the example weights, so a bootstrap resample with multiplicity counts
``W`` (B x n) is evaluated with one matrix product ``W @ S`` where ``S`` stacks the per-example
columns. Bin membership is fixed from the full sample (for equal-mass bins this means the bin
edges are not re-estimated inside each resample; recorded as a design choice).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-12
METRICS = ("accuracy", "nll", "brier", "ece", "ace")


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def clip_renorm(probs: np.ndarray, eps: float = EPS) -> np.ndarray:
    p = np.clip(probs, eps, None)
    return p / p.sum(axis=1, keepdims=True)


def per_example(probs: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-example correctness, top-label confidence, NLL and multiclass Brier score."""
    p = clip_renorm(probs)
    n, k = p.shape
    pred = p.argmax(axis=1)
    onehot = np.zeros((n, k))
    onehot[np.arange(n), y] = 1.0
    return {
        "correct": (pred == y).astype(float),
        "conf": p[np.arange(n), pred],
        "nll": -np.log(p[np.arange(n), y]),
        "brier": ((p - onehot) ** 2).sum(axis=1),
    }


def equal_width_bins(conf: np.ndarray, n_bins: int = 15) -> np.ndarray:
    """Bin index for intervals ((m-1)/M, m/M] as in Guo et al. (2017); conf == 0 goes to bin 0."""
    return np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)


def equal_mass_bins(conf: np.ndarray, n_bins: int = 15) -> np.ndarray:
    """Bin index for n_bins groups of (nearly) equal size after sorting by confidence."""
    order = np.argsort(conf, kind="stable")
    bins = np.empty(len(conf), dtype=int)
    for m, chunk in enumerate(np.array_split(order, n_bins)):
        bins[chunk] = m
    return bins


def binned_ce(conf: np.ndarray, correct: np.ndarray, bins: np.ndarray, n_bins: int) -> float:
    gap = np.bincount(bins, weights=conf - correct, minlength=n_bins)
    return float(np.abs(gap).sum() / len(conf))


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    return binned_ce(conf, correct, equal_width_bins(conf, n_bins), n_bins)


def adaptive_ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    return binned_ce(conf, correct, equal_mass_bins(conf, n_bins), n_bins)


def stat_matrix(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> np.ndarray:
    """Columns: correct, nll, brier, then n_bins ECE gap columns, then n_bins ACE gap columns."""
    e = per_example(probs, y)
    n = len(y)
    gap = e["conf"] - e["correct"]
    d_ece = np.zeros((n, n_bins))
    d_ece[np.arange(n), equal_width_bins(e["conf"], n_bins)] = gap
    d_ace = np.zeros((n, n_bins))
    d_ace[np.arange(n), equal_mass_bins(e["conf"], n_bins)] = gap
    return np.column_stack([e["correct"], e["nll"], e["brier"], d_ece, d_ace])


def metrics_from_sums(sums: np.ndarray, n: int, n_bins: int = 15) -> dict[str, np.ndarray]:
    """``sums`` = W @ S with shape (..., 3 + 2 * n_bins); returns metric arrays of shape (...)."""
    return {
        "accuracy": sums[..., 0] / n,
        "nll": sums[..., 1] / n,
        "brier": sums[..., 2] / n,
        "ece": np.abs(sums[..., 3 : 3 + n_bins]).sum(-1) / n,
        "ace": np.abs(sums[..., 3 + n_bins : 3 + 2 * n_bins]).sum(-1) / n,
    }


def all_metrics(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    s = stat_matrix(probs, y, n_bins).sum(axis=0)
    return {k: float(v) for k, v in metrics_from_sums(s, len(y), n_bins).items()}


def bootstrap_weights(n: int, b: int, seed: int) -> np.ndarray:
    """(b, n) multiplicity counts of b nonparametric bootstrap resamples of n examples."""
    rng = np.random.default_rng(seed)
    w = np.empty((b, n), dtype=np.float64)
    for i in range(b):
        w[i] = np.bincount(rng.integers(0, n, n), minlength=n)
    return w


@dataclass(frozen=True)
class BootResult:
    point: dict[str, float]
    draws: dict[str, np.ndarray]  # each (B,)


def bootstrap_metrics(probs: np.ndarray, y: np.ndarray, weights: np.ndarray, n_bins: int = 15) -> BootResult:
    s = stat_matrix(probs, y, n_bins)
    n = len(y)
    point = {k: float(v) for k, v in metrics_from_sums(s.sum(0), n, n_bins).items()}
    draws = metrics_from_sums(weights @ s, n, n_bins)
    return BootResult(point, draws)


def percentile_ci(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, [a, 1 - a])
    return float(lo), float(hi)


def reliability_curve(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> dict[str, list[float]]:
    bins = equal_width_bins(conf, n_bins)
    cnt = np.bincount(bins, minlength=n_bins)
    acc = np.bincount(bins, weights=correct, minlength=n_bins)
    cf = np.bincount(bins, weights=conf, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"count": cnt.tolist(), "accuracy": np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan).tolist(),
                "confidence": np.where(cnt > 0, cf / np.maximum(cnt, 1), np.nan).tolist()}
