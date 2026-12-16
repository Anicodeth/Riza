"""Representation-collapse metrics and bootstrap statistics."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from torch import Tensor


def dirichlet_energy(x: Tensor, adj) -> float:
    """Normalized Dirichlet energy  tr(X^T (I - Â) X) / ||X||_F^2.

    ``adj`` (a ``models.SparseOp`` or anything with ``csr()``) is the GCN operator Â = D̃^-1/2 (A+I) D̃^-1/2, so the value is the Rayleigh quotient
    of the normalized Laplacian (with self loops) averaged over feature columns, in [0, 2).
    It equals 0 exactly when every column lies in the dominant eigenspace of Â, i.e. the
    Oono & Suzuki (2020) collapse subspace. Computed in float64. Returns 0.0 for X = 0.
    """
    x = x.detach().double().numpy()
    norm = float((x * x).sum())
    if norm == 0.0:
        return 0.0
    ax = adj.csr().astype(np.float64) @ x
    return float(norm - (x * ax).sum()) / norm


def singular_values(x: Tensor) -> np.ndarray:
    return torch.linalg.svdvals(x.detach().double()).numpy()


def numerical_rank(x: Tensor, rtol: float = 1e-5) -> int:
    """Number of singular values above ``rtol * sigma_max`` (float64 SVD of the raw matrix)."""
    s = singular_values(x)
    if s.size == 0 or s[0] == 0:
        return 0
    return int((s > rtol * s[0]).sum())


def effective_rank(x: Tensor) -> float:
    """Roy & Vetterli (2007): exp of the Shannon entropy of normalized singular values."""
    s = singular_values(x)
    total = s.sum()
    if total == 0:
        return 0.0
    p = s / total
    p = p[p > 0]
    return float(math.exp(-(p * np.log(p)).sum()))


def collapse_metrics(x: Tensor, adj) -> dict[str, float]:
    return {"dirichlet": dirichlet_energy(x, adj), "num_rank": numerical_rank(x),
            "eff_rank": effective_rank(x)}


def bootstrap_ci(values: Sequence[float], n_boot: int = 10000, level: float = 0.95,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    v = np.asarray(values, dtype=np.float64)
    if v.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (n_boot, v.size))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def bootstrap_diff_ci(a: Sequence[float], b: Sequence[float], n_boot: int = 10000,
                      level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of mean(a) - mean(b) for independent samples."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = (x[rng.integers(0, x.size, (n_boot, x.size))].mean(1)
         - y[rng.integers(0, y.size, (n_boot, y.size))].mean(1))
    lo, hi = np.quantile(d, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def summarize(values: Sequence[float], seed: int = 0) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    lo, hi = bootstrap_ci(v, seed=seed)
    return {"n": int(v.size), "mean": float(v.mean()) if v.size else float("nan"),
            "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
            "ci95_low": lo, "ci95_high": hi}
