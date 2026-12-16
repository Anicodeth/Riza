"""Load the raw Planetoid files (Yang, Cohen, Salakhutdinov 2016) with a RESTRICTED unpickler.

The raw files are Python pickles. Unpickling untrusted data can execute code, so only an explicit
allow-list of numpy/scipy/collections constructors may be resolved; anything else raises.
Follows the index conventions of Kipf & Welling's reference loader (test.index reordering;
Citeseer's isolated test nodes are zero-filled and left unlabeled, label = -1).
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

ALLOWED = {
    ("collections", "defaultdict"), ("builtins", "list"), ("builtins", "set"), ("builtins", "int"),
    ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor"), ("builtins", "object"),
    ("__builtin__", "object"), ("__builtin__", "list"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("scipy.sparse.csr", "csr_matrix"), ("scipy.sparse._csr", "csr_matrix"),
    ("scipy.sparse.csc", "csc_matrix"), ("scipy.sparse._csc", "csc_matrix"),
    ("scipy.sparse.lil", "lil_matrix"), ("scipy.sparse._lil", "lil_matrix"),
}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def _load(path: Path):
    with open(path, "rb") as fh:
        return RestrictedUnpickler(fh, encoding="latin1").load()


def sha256_files(root: Path, name: str) -> dict:
    out = {}
    for suf in ("x", "y", "tx", "ty", "allx", "ally", "graph", "test.index"):
        p = root / f"ind.{name}.{suf}"
        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def load_planetoid(root, name: str):
    """Return dict(A=csr adjacency, X=csr features, y=int labels (-1 unlabeled), idx_train/val/test)."""
    import numpy as np
    import scipy.sparse as sp
    root = Path(root)
    objs = {k: _load(root / f"ind.{name}.{k}") for k in ("x", "y", "tx", "ty", "allx", "ally", "graph")}
    test_idx = [int(line) for line in (root / f"ind.{name}.test.index").read_text().split()]
    test_sorted = np.sort(test_idx)
    tx, ty = objs["tx"], objs["ty"]
    if name == "citeseer":
        full = range(min(test_idx), max(test_idx) + 1)
        tx_ext = sp.lil_matrix((len(full), objs["x"].shape[1]))
        tx_ext[test_sorted - min(test_sorted), :] = tx
        tx = tx_ext
        ty_ext = np.zeros((len(full), objs["y"].shape[1]))
        ty_ext[test_sorted - min(test_sorted), :] = ty
        ty = ty_ext
    X = sp.vstack((objs["allx"], tx)).tolil()
    X[test_idx, :] = X[test_sorted, :]
    Y = np.vstack((objs["ally"], ty))
    Y[test_idx, :] = Y[test_sorted, :]
    labels = np.where(Y.sum(axis=1) > 0, Y.argmax(axis=1), -1)
    graph = objs["graph"]
    n = X.shape[0]
    rows, cols = [], []
    for u, nbrs in graph.items():
        for v in nbrs:
            if u < n and v < n and u != v:
                rows.append(u); cols.append(v)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64)
    idx_train = np.arange(objs["y"].shape[0])
    idx_val = np.arange(objs["y"].shape[0], objs["y"].shape[0] + 500)
    return {"A": A.tocsr(), "X": sp.csr_matrix(X), "y": labels.astype(np.int64),
            "idx_train": idx_train, "idx_val": idx_val, "idx_test": test_sorted,
            "sha256": sha256_files(root, name)}
