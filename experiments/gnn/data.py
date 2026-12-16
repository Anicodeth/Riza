"""Dataset loaders for the graph experiments (EXP-003, EXP-005).

Raw files are downloaded into a gitignored cache (``data-cache/``) and every file's
sha256 is recorded so artifacts can name the exact bytes they were computed from.

Planetoid files (Yang et al. 2016) are Python-2 pickles. They are untrusted downloads, so
they are read with a restricted unpickler that only resolves numpy / scipy.sparse /
defaultdict classes; anything else raises ``pickle.UnpicklingError``.
"""
from __future__ import annotations

import collections
import hashlib
import io
import pickle
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data-cache"
PLANETOID_URL = "https://github.com/kimiyoung/planetoid/raw/master/data/"
GEOM_URL = "https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/"
PLANETOID_PARTS = ("x", "y", "tx", "ty", "allx", "ally", "graph", "test.index")


@dataclass
class Graph:
    """A node-classification graph with a fixed split.

    ``edges`` is a (2, E) int64 array of undirected edges listed in both directions, without
    self loops and without duplicates.
    """

    name: str
    features: np.ndarray  # (n, f) float32, raw (not yet normalized)
    labels: np.ndarray  # (n,) int64
    edges: np.ndarray  # (2, E) int64
    train: np.ndarray  # int64 indices
    val: np.ndarray
    test: np.ndarray
    sha256: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    # nodes whose raw adjacency lists contain themselves (kept so the GCN reproduction can
    # weight them as networkx/Kipf do: A_ii = 1 before adding I)
    self_loop_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def num_nodes(self) -> int:
        return int(self.features.shape[0])

    @property
    def num_classes(self) -> int:
        return int(self.labels.max()) + 1

    def with_split(self, train: np.ndarray, val: np.ndarray, test: np.ndarray) -> "Graph":
        return Graph(self.name, self.features, self.labels, self.edges, train, val, test,
                     dict(self.sha256), list(self.notes), self.self_loop_nodes)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` unless it is already cached."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 (fixed https URLs)
            data = response.read()
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
    return dest


class _RestrictedUnpickler(pickle.Unpickler):
    _ALLOWED = {
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
        ("scipy.sparse.csr", "csr_matrix"), ("scipy.sparse._csr", "csr_matrix"),
        ("scipy.sparse.csr", "csr_matrix"), ("scipy.sparse.lil", "lil_matrix"),
        ("scipy.sparse._lil", "lil_matrix"),
        ("collections", "defaultdict"), ("__builtin__", "list"), ("builtins", "list"),
        ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor"),
        ("__builtin__", "object"), ("builtins", "object"),
    }

    def find_class(self, module: str, name: str):  # noqa: D401
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"blocked class {module}.{name}")
        if module.startswith("scipy.sparse"):
            return getattr(sp, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray"):
            from numpy._core import multiarray
            return getattr(multiarray, name)
        if module in ("copy_reg", "copyreg"):
            import copyreg
            return getattr(copyreg, name)
        if module in ("__builtin__", "builtins"):
            import builtins
            return getattr(builtins, name)
        if module == "collections":
            return collections.defaultdict
        return getattr(np, name)


def safe_unpickle(data: bytes):
    return _RestrictedUnpickler(io.BytesIO(data), encoding="latin1").load()


def _to_dense(m) -> np.ndarray:
    return np.asarray(m.todense() if sp.issparse(m) else m, dtype=np.float32)


def _undirected_edges(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    a = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n)).tocsr()
    a = ((a + a.T) > 0).astype(np.float32).tolil()
    a.setdiag(0)
    a = a.tocoo()
    order = np.lexsort((a.col, a.row))
    return np.vstack([a.row[order], a.col[order]]).astype(np.int64)


def load_planetoid(name: str, cache: Path = CACHE) -> Graph:
    """Load Cora/Citeseer/Pubmed exactly as Kipf & Welling's ``gcn/utils.py:load_data``.

    Public split: train = first ``len(y)`` nodes (20 per class), val = next 500, test = the
    1000 nodes in ``test.index``. For Citeseer, isolated test-index gaps are filled with
    zero feature/label rows (the original code's ``tx_extended``/``ty_extended``); those
    rows have an all-zero label so they never appear in the test set.
    """
    root = cache / "planetoid"
    blobs, hashes = {}, {}
    for part in PLANETOID_PARTS:
        fname = f"ind.{name}.{part}"
        path = fetch(PLANETOID_URL + fname, root / fname)
        hashes[fname] = file_sha256(path)
        blobs[part] = path.read_bytes()
    objs = {p: safe_unpickle(blobs[p]) for p in PLANETOID_PARTS if p != "test.index"}
    test_idx_reorder = np.array([int(line) for line in blobs["test.index"].decode().split()])
    test_idx_range = np.sort(test_idx_reorder)
    x, y, tx, ty, allx, ally = (objs[k] for k in ("x", "y", "tx", "ty", "allx", "ally"))
    notes = []
    if name == "citeseer":
        full_range = np.arange(test_idx_range.min(), test_idx_range.max() + 1)
        tx_ext = sp.lil_matrix((len(full_range), x.shape[1]))
        tx_ext[test_idx_range - test_idx_range.min(), :] = tx
        tx = tx_ext
        ty_ext = np.zeros((len(full_range), y.shape[1]))
        ty_ext[test_idx_range - test_idx_range.min(), :] = ty
        ty = ty_ext
        notes.append(f"citeseer: {len(full_range) - len(test_idx_range)} isolated test-range "
                     "nodes added as zero feature/label rows (Kipf & Welling tx_extended)")
    features = sp.vstack((allx, tx)).tolil()
    features[test_idx_reorder, :] = features[test_idx_range, :]
    onehot = np.vstack((ally, ty))
    onehot[test_idx_reorder, :] = onehot[test_idx_range, :]
    labels = onehot.argmax(1).astype(np.int64)
    n = features.shape[0]
    graph = objs["graph"]
    src = np.array([i for i, nb in graph.items() for _ in nb], dtype=np.int64)
    dst = np.array([j for _, nb in graph.items() for j in nb], dtype=np.int64)
    edges = _undirected_edges(src, dst, max(n, int(max(src.max(), dst.max())) + 1))
    if edges.max() >= n:
        raise ValueError("graph references nodes beyond the feature matrix")
    loops = np.array(sorted(i for i, nb in graph.items() if i in nb), dtype=np.int64)
    if len(loops):
        notes.append(f"{len(loops)} raw self loops (kept as A_ii=1 for the GCN reproduction)")
    no_label = onehot.sum(1) == 0
    if no_label.any():
        notes.append(f"{int(no_label.sum())} nodes have no label (all-zero one-hot)")
    return Graph(name, _to_dense(features), labels, edges,
                 np.arange(len(y)), np.arange(len(y), len(y) + 500), test_idx_range.astype(np.int64),
                 hashes, notes, loops)


def load_geom_gcn(name: str, split: int = 0, cache: Path = CACHE) -> Graph:
    """Load a WebKB/Wikipedia graph and split ``split`` (60/20/20) from Pei et al. 2020."""
    root = cache / "geom-gcn"
    hashes = {}
    feat_path = fetch(f"{GEOM_URL}new_data/{name}/out1_node_feature_label.txt",
                      root / f"{name}_node_feature_label.txt")
    edge_path = fetch(f"{GEOM_URL}new_data/{name}/out1_graph_edges.txt",
                      root / f"{name}_graph_edges.txt")
    split_paths = [fetch(f"{GEOM_URL}splits/{name}_split_0.6_0.2_{i}.npz",
                         root / f"{name}_split_0.6_0.2_{i}.npz") for i in range(10)]
    for p in (feat_path, edge_path, *split_paths):
        hashes[p.name] = file_sha256(p)
    rows = feat_path.read_text().strip().splitlines()[1:]
    ids, feats, labs = [], [], []
    for row in rows:
        i, f, lab = row.split("\t")
        ids.append(int(i))
        feats.append([float(v) for v in f.split(",")])
        labs.append(int(lab))
    order = np.argsort(ids)
    features = np.asarray(feats, dtype=np.float32)[order]
    labels = np.asarray(labs, dtype=np.int64)[order]
    pairs = np.array([[int(v) for v in line.split("\t")]
                      for line in edge_path.read_text().strip().splitlines()[1:]], dtype=np.int64)
    edges = _undirected_edges(pairs[:, 0], pairs[:, 1], len(labels))
    with np.load(split_paths[split], allow_pickle=False) as z:
        train, val, test = (np.flatnonzero(z[k]).astype(np.int64)
                            for k in ("train_mask", "val_mask", "test_mask"))
    notes = [f"geom-gcn split {split}; directed edges symmetrized, self loops removed"]
    return Graph(name, features, labels, edges, train, val, test, hashes, notes)


def load(name: str, split: int = 0, cache: Path = CACHE) -> Graph:
    if name in ("cora", "citeseer", "pubmed"):
        return load_planetoid(name, cache)
    if name in ("texas", "cornell", "wisconsin", "chameleon", "squirrel"):
        return load_geom_gcn(name, split, cache)
    raise KeyError(name)


def edge_homophily(g: Graph) -> float:
    s, d = g.edges
    return float((g.labels[s] == g.labels[d]).mean())
