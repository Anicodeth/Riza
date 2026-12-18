"""Graded, seeded corruptions of a node-classification graph (EXP-009 executed design).

These play the role CIFAR-10-C corruptions played in EXP-004: a family of synthetic covariate
shifts with five severities, applied at test time to a model trained on the clean graph. They
are our own construction (no published benchmark is reproduced); parameters were fixed in
research/active/selective-shift/PREREGISTRATION.md before any model was trained.

Feature corruptions act on the raw feature matrix (binary bag-of-words for Cora/CiteSeer,
TF-IDF for PubMed) before the usual row normalisation. Edge corruptions act on the undirected
edge set. Every corruption is applied to the whole graph (all nodes), because a transductive
GCN aggregates neighbours from every split.
"""
from __future__ import annotations

import numpy as np

SEVERITY_PARAMS: dict[str, tuple[float, ...]] = {
    # fraction of non-zero feature entries set to zero, independently per entry
    "feature_drop": (0.2, 0.4, 0.6, 0.8, 0.9),
    # expected number of spurious words added per node, as a multiple of its word count
    "feature_add": (0.5, 1.0, 2.0, 4.0, 8.0),
    # fraction of feature columns (vocabulary entries) zeroed for every node
    "column_mask": (0.2, 0.4, 0.6, 0.8, 0.9),
    # fraction of undirected edges removed
    "edge_drop": (0.2, 0.4, 0.6, 0.8, 0.95),
    # random undirected edges added, as a multiple of the number of undirected edges
    "edge_add": (0.25, 0.5, 1.0, 2.0, 4.0),
}
CORRUPTIONS = tuple(SEVERITY_PARAMS)


def _undirected(edges: np.ndarray) -> np.ndarray:
    """(2, E) both-direction edge list -> (2, E/2) with src < dst."""
    keep = edges[0] < edges[1]
    return edges[:, keep]


def _both_directions(und: np.ndarray, n: int) -> np.ndarray:
    src = np.concatenate([und[0], und[1]])
    dst = np.concatenate([und[1], und[0]])
    key = np.unique(src * n + dst)
    return np.vstack([key // n, key % n]).astype(np.int64)


def feature_drop(x: np.ndarray, q: float, rng: np.random.Generator) -> np.ndarray:
    out = x.copy()
    nz = np.nonzero(out)
    drop = rng.random(len(nz[0])) < q
    out[nz[0][drop], nz[1][drop]] = 0
    return out


def feature_add(x: np.ndarray, r: float, rng: np.random.Generator) -> np.ndarray:
    """Each zero entry of node i becomes non-zero with prob r * nnz_i / (F - nnz_i).

    The new value is 1 for binary features and the node's mean non-zero value otherwise.
    """
    out = x.copy()
    f = x.shape[1]
    nnz = (x != 0).sum(1)
    p = np.clip(r * nnz / np.maximum(f - nnz, 1), 0.0, 1.0)
    binary = bool(np.all((x == 0) | (x == 1)))
    mean_nz = np.where(nnz > 0, x.sum(1) / np.maximum(nnz, 1), 1.0)
    add = (rng.random(x.shape) < p[:, None]) & (x == 0)
    vals = np.ones(x.shape[0]) if binary else mean_nz
    rows, cols = np.nonzero(add)
    out[rows, cols] = vals[rows]
    return out


def column_mask(x: np.ndarray, q: float, rng: np.random.Generator) -> np.ndarray:
    out = x.copy()
    cols = rng.permutation(x.shape[1])[: int(round(q * x.shape[1]))]
    out[:, cols] = 0
    return out


def edge_drop(edges: np.ndarray, n: int, q: float, rng: np.random.Generator) -> np.ndarray:
    und = _undirected(edges)
    keep = rng.random(und.shape[1]) >= q
    return _both_directions(und[:, keep], n)


def edge_add(edges: np.ndarray, n: int, r: float, rng: np.random.Generator) -> np.ndarray:
    und = _undirected(edges)
    k = int(round(r * und.shape[1]))
    a = rng.integers(0, n, k)
    b = rng.integers(0, n, k)
    ok = a != b
    new = np.vstack([np.minimum(a, b)[ok], np.maximum(a, b)[ok]])
    return _both_directions(np.hstack([und, new]), n)


def corrupt(features: np.ndarray, edges: np.ndarray, name: str, severity: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (features, edges) of the corrupted graph. Deterministic in (name, severity, seed)."""
    if name not in SEVERITY_PARAMS or not 1 <= severity <= 5:
        raise ValueError(f"unknown corruption {name!r} or severity {severity}")
    param = SEVERITY_PARAMS[name][severity - 1]
    rng = np.random.default_rng([seed, CORRUPTIONS.index(name), severity])
    n = features.shape[0]
    if name == "feature_drop":
        return feature_drop(features, param, rng), edges
    if name == "feature_add":
        return feature_add(features, param, rng), edges
    if name == "column_mask":
        return column_mask(features, param, rng), edges
    if name == "edge_drop":
        return features, edge_drop(edges, n, param, rng)
    return features, edge_add(edges, n, param, rng)
