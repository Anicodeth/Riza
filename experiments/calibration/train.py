"""Training and inference for the CIFAR ResNet (CPU, deterministic per seed)."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .data import to_tensor_batch
from .models import ResNetCifar


@dataclass(frozen=True)
class TrainConfig:
    depth: int = 20
    width: int = 8
    epochs: int = 10
    batch_size: int = 128
    lr: float = 0.1  # peak of a one-cycle schedule (linear warm-up 15%, cosine anneal to 0)
    momentum: float = 0.9
    weight_decay: float = 5e-4
    nesterov: bool = True
    warmup_frac: float = 0.15
    crop_padding: int = 4
    threads: int = 3

    def to_dict(self) -> dict:
        return asdict(self)


def augment(x: torch.Tensor, gen: torch.Generator, pad: int) -> torch.Tensor:
    """Random crop with zero padding + random horizontal flip, on a normalised NCHW batch."""
    n, _, h, w = x.shape
    padded = F.pad(x, (pad, pad, pad, pad))
    dx = torch.randint(0, 2 * pad + 1, (n,), generator=gen)
    dy = torch.randint(0, 2 * pad + 1, (n,), generator=gen)
    rows = (dy.view(n, 1) + torch.arange(h).view(1, h))  # (n, h)
    cols = (dx.view(n, 1) + torch.arange(w).view(1, w))  # (n, w)
    idx_n = torch.arange(n).view(n, 1, 1)
    out = padded.permute(0, 2, 3, 1)[idx_n, rows.view(n, h, 1), cols.view(n, 1, w)]  # n,h,w,c
    out = out.permute(0, 3, 1, 2)
    flip = torch.rand(n, generator=gen) < 0.5
    out = torch.where(flip.view(n, 1, 1, 1), out.flip(3), out)
    return out.contiguous(memory_format=torch.channels_last)


def lr_at(step: int, total: int, cfg: TrainConfig) -> float:
    warm = max(1, int(cfg.warmup_frac * total))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    return 0.5 * cfg.lr * (1 + np.cos(np.pi * progress))


def train_model(x_train: np.ndarray, y_train: np.ndarray, cfg: TrainConfig, seed: int, log=print) -> tuple[ResNetCifar, dict]:
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = ResNetCifar(cfg.depth, cfg.width).to(memory_format=torch.channels_last)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov,
    )
    x_all = to_tensor_batch(x_train)
    y_all = torch.from_numpy(y_train)
    n = len(y_all)
    steps_per_epoch = n // cfg.batch_size  # drop last partial batch
    total = steps_per_epoch * cfg.epochs
    history = []
    step = 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        loss_sum = correct = seen = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * cfg.batch_size : (b + 1) * cfg.batch_size]
            xb = augment(x_all[idx], gen, cfg.crop_padding)
            yb = y_all[idx]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, cfg)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += len(yb)
        rec = {"epoch": epoch + 1, "train_loss": loss_sum / seen, "train_acc": correct / seen, "elapsed_s": time.time() - t0}
        history.append(rec)
        log(f"  seed {seed} epoch {epoch + 1}/{cfg.epochs} loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f} t={rec['elapsed_s']:.0f}s")
    return model, {"history": history, "train_seconds": time.time() - t0, "steps": total}


@torch.no_grad()
def predict_logits(model: torch.nn.Module, x_uint8: np.ndarray, batch: int = 1000) -> np.ndarray:
    model.eval()
    out = [model(to_tensor_batch(x_uint8[i : i + batch])).double().numpy() for i in range(0, len(x_uint8), batch)]
    return np.concatenate(out)
