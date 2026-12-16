"""Training loops: the two paper protocols (EXP-003) and the common depth protocol (EXP-005)."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .data import Graph
from .metrics import collapse_metrics
from .models import (DepthModel, KipfGCN, PaperGAT, edges_with_self_loops, gcn_adjacency,
                     features_op, laplacian_pe, row_normalize, seed_dropout)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    seed_dropout(seed)


def _acc(logits: Tensor, labels: Tensor, idx: Tensor) -> float:
    return float((logits[idx].argmax(1) == labels[idx]).float().mean())


def _tensors(g: Graph):
    """Row-normalized features as a scipy-backed ``SparseOp`` (bag-of-words / TF-IDF)."""
    x = features_op(row_normalize(g.features))
    y = torch.from_numpy(g.labels)
    idx = {k: torch.from_numpy(getattr(g, k)) for k in ("train", "val", "test")}
    return x, y, idx


# --------------------------------------------------------------------------- EXP-003: GCN
@dataclass(frozen=True)
class GCNConfig:
    hidden: int = 16
    dropout: float = 0.5
    lr: float = 0.01
    weight_decay: float = 5e-4  # on first-layer weights only, as tf.nn.l2_loss (sum w^2 / 2)
    epochs: int = 200
    early_stopping: int = 10


def train_kipf_gcn(g: Graph, seed: int, cfg: GCNConfig = GCNConfig()) -> dict:
    """Kipf & Welling's ``gcn/train.py`` loop. The model at the stopping epoch is tested
    (no checkpoint restore), and the early-stopping signal is the validation loss including
    the L2 term, as in the original code."""
    set_seed(seed)
    x, y, idx = _tensors(g)
    adj = gcn_adjacency(g, keep_raw_self_loops=True)
    model = KipfGCN(x.shape[1], cfg.hidden, g.num_classes, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    def loss_fn(logits: Tensor, which: Tensor) -> Tensor:
        l2 = cfg.weight_decay * model.layer1.weight.pow(2).sum() / 2
        return F.cross_entropy(logits[which], y[which]) + l2

    cost_val: list[float] = []
    t0 = time.perf_counter()
    epoch = 0
    for epoch in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(x, adj)[0], idx["train"])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            cost_val.append(float(loss_fn(model(x, adj)[0], idx["val"])))
        if epoch > cfg.early_stopping and cost_val[-1] > np.mean(cost_val[-(cfg.early_stopping + 1):-1]):
            break
    model.eval()
    with torch.no_grad():
        logits = model(x, adj)[0]
    return {"seed": seed, "test_acc": _acc(logits, y, idx["test"]), "val_acc": _acc(logits, y, idx["val"]),
            "train_acc": _acc(logits, y, idx["train"]), "epochs": epoch + 1,
            "seconds": time.perf_counter() - t0}


# --------------------------------------------------------------------------- EXP-003: GAT
@dataclass(frozen=True)
class GATConfig:
    hidden: int = 8
    heads: int = 8
    out_heads: int = 1
    dropout: float = 0.6
    lr: float = 0.005
    weight_decay: float = 5e-4  # L2 on all parameters, as tf.nn.l2_loss
    patience: int = 100
    max_epochs: int = 100000


GAT_PUBMED = GATConfig(out_heads=8, lr=0.01, weight_decay=1e-3)


def train_paper_gat(g: Graph, seed: int, cfg: GATConfig = GATConfig()) -> dict:
    """Velickovic et al.'s ``execute_cora.py`` loop: patience on (val acc, val loss); the
    checkpoint saved when both improve simultaneously is restored for testing."""
    set_seed(seed)
    x, y, idx = _tensors(g)
    ei = edges_with_self_loops(g)
    model = PaperGAT(x.shape[1], g.num_classes, cfg.hidden, cfg.heads, cfg.out_heads, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    vacc_mx, vlss_mn, curr = 0.0, float("inf"), 0
    best_state, best_epoch = copy.deepcopy(model.state_dict()), 0
    t0 = time.perf_counter()
    epoch = 0
    for epoch in range(cfg.max_epochs):
        model.train()
        opt.zero_grad()
        logits = model(x, ei)[0]
        l2 = sum(p.pow(2).sum() for p in model.parameters()) * cfg.weight_decay / 2
        (F.cross_entropy(logits[idx["train"]], y[idx["train"]]) + l2).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(x, ei)[0]
            vl = float(F.cross_entropy(logits[idx["val"]], y[idx["val"]]))
            va = _acc(logits, y, idx["val"])
        if va >= vacc_mx or vl <= vlss_mn:
            if va >= vacc_mx and vl <= vlss_mn:
                best_state, best_epoch = copy.deepcopy(model.state_dict()), epoch
            vacc_mx, vlss_mn, curr = max(va, vacc_mx), min(vl, vlss_mn), 0
        else:
            curr += 1
            if curr == cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(x, ei)[0]
    return {"seed": seed, "test_acc": _acc(logits, y, idx["test"]), "val_acc": _acc(logits, y, idx["val"]),
            "train_acc": _acc(logits, y, idx["train"]), "epochs": epoch + 1, "best_epoch": best_epoch + 1,
            "seconds": time.perf_counter() - t0}


# --------------------------------------------------------------------------- EXP-005
@dataclass(frozen=True)
class DepthConfig:
    hidden: int = 64
    dropout: float = 0.5
    lr: float = 0.01
    weight_decay: float = 5e-4  # torch Adam weight_decay (coupled L2) on all parameters
    max_epochs: int = 200
    patience: int = 30
    gcnii_alpha: float = 0.1
    gcnii_lambda: float = 0.5
    pe_dim: int = 8
    heads: int = 8


def graph_inputs(g: Graph, kind: str, pe_dim: int = 8) -> dict:
    out = {"adj": gcn_adjacency(g)}
    if kind == "gat":
        out["edge_index"] = edges_with_self_loops(g)
    if kind == "transformer":
        out["pe"] = torch.from_numpy(laplacian_pe(g, pe_dim))
    return out


def train_depth(g: Graph, kind: str, depth: int, seed: int, cfg: DepthConfig = DepthConfig(),
                inputs: dict | None = None) -> dict:
    """Common protocol: Adam, early stopping on val loss with best-checkpoint restore.
    Collapse metrics are computed in eval mode on all nodes, at init and after training."""
    set_seed(seed)
    x, y, idx = _tensors(g)
    inputs = inputs if inputs is not None else graph_inputs(g, kind, cfg.pe_dim)
    adj = inputs["adj"]
    model = DepthModel(kind, x.shape[1], cfg.hidden, g.num_classes, depth, cfg.dropout,
                       cfg.gcnii_alpha, cfg.gcnii_lambda, cfg.pe_dim, cfg.heads)
    model.eval()
    with torch.no_grad():
        init = collapse_metrics(model(x, inputs)[1], adj)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_vl, best_state, best_epoch, bad = float("inf"), copy.deepcopy(model.state_dict()), 0, 0
    t0 = time.perf_counter()
    status, epoch = "ok", 0
    for epoch in range(cfg.max_epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, inputs)[0][idx["train"]], y[idx["train"]])
        if not torch.isfinite(loss):
            status = "non-finite training loss"
            break
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(model(x, inputs)[0][idx["val"]], y[idx["val"]]))
        if vl < best_vl:
            best_vl, best_state, best_epoch, bad = vl, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, rep = model(x, inputs)
    final = collapse_metrics(rep, adj)
    return {"dataset": g.name, "model": kind, "depth": depth, "seed": seed, "status": status,
            "test_acc": _acc(logits, y, idx["test"]), "val_acc": _acc(logits, y, idx["val"]),
            "train_acc": _acc(logits, y, idx["train"]), "best_val_loss": best_vl,
            "epochs": epoch + 1, "best_epoch": best_epoch + 1, "seconds": time.perf_counter() - t0,
            **final, **{f"init_{k}": v for k, v in init.items()}}


def config_dict(cfg) -> dict:
    return asdict(cfg)
