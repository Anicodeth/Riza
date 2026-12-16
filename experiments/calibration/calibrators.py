"""Post-hoc calibration maps.

ID-fitted (fit on labeled in-distribution validation logits):
    TemperatureScaling, VectorScaling (Guo et al. 2017; LBFGS on NLL),
    HistogramBinning, Isotonic (one-vs-rest, renormalised, as Guo et al. extend binary methods).
Label-free target adaptation (uses unlabeled target logits only):
    ATCTemperature: ATC accuracy estimate (Garg et al., ICLR 2022) + confidence matching.
Oracle (uses target labels; reference upper bound only):
    oracle temperature = TemperatureScaling fitted on the labeled target set.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import isotonic_regression

from .metrics import softmax


def _lbfgs_nll(params: list, logits: np.ndarray, y: np.ndarray, transform, max_iter: int = 200) -> None:
    import torch
    import torch.nn.functional as F

    z = torch.as_tensor(logits, dtype=torch.float64)
    t = torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, tolerance_grad=1e-10, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(transform(z), t)
        loss.backward()
        return loss

    opt.step(closure)


class TemperatureScaling:
    name = "ts"

    def __init__(self) -> None:
        self.temperature = 1.0

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "TemperatureScaling":
        import torch

        log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)  # optimise log T > 0
        _lbfgs_nll([log_t], logits, y, lambda z: z / torch.exp(log_t))
        self.temperature = float(torch.exp(log_t).item())
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits / self.temperature)


class VectorScaling:
    name = "vs"

    def __init__(self) -> None:
        self.w: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "VectorScaling":
        import torch

        k = logits.shape[1]
        w = torch.ones(k, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(k, dtype=torch.float64, requires_grad=True)
        _lbfgs_nll([w, b], logits, y, lambda z: z * w + b)
        self.w, self.b = w.detach().numpy().copy(), b.detach().numpy().copy()
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        assert self.w is not None and self.b is not None
        return softmax(logits * self.w + self.b)


def _renormalise(q: np.ndarray) -> np.ndarray:
    s = q.sum(axis=1, keepdims=True)
    k = q.shape[1]
    return np.where(s > 0, q / np.where(s > 0, s, 1.0), 1.0 / k)


class HistogramBinning:
    """One-vs-rest histogram binning (Zadrozny & Elkan 2001) with equal-width bins on p_k.

    Implementation choice (disclosed in the manuscript): a bin with no validation examples is
    assigned its bin centre as the calibrated value.
    """

    name = "hist"

    def __init__(self, n_bins: int = 15) -> None:
        self.n_bins = n_bins
        self.values: np.ndarray | None = None  # (K, n_bins)

    def _bin(self, p: np.ndarray) -> np.ndarray:
        return np.clip(np.ceil(p * self.n_bins).astype(int) - 1, 0, self.n_bins - 1)

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "HistogramBinning":
        p = softmax(logits)
        k = p.shape[1]
        centers = (np.arange(self.n_bins) + 0.5) / self.n_bins
        vals = np.empty((k, self.n_bins))
        for c in range(k):
            b = self._bin(p[:, c])
            cnt = np.bincount(b, minlength=self.n_bins)
            pos = np.bincount(b, weights=(y == c).astype(float), minlength=self.n_bins)
            vals[c] = np.where(cnt > 0, pos / np.maximum(cnt, 1), centers)  # empty bin -> bin centre
        self.values = vals
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        assert self.values is not None
        p = softmax(logits)
        q = np.stack([self.values[c][self._bin(p[:, c])] for c in range(p.shape[1])], axis=1)
        return _renormalise(q)


class Isotonic:
    """One-vs-rest isotonic regression of 1[y=k] on p_k.

    Prediction interpolates linearly between the fitted knots (piecewise-linear) and is constant
    beyond the end knots; inputs below the lowest knot can therefore map to exactly 0.
    """

    name = "iso"

    def __init__(self) -> None:
        self.knots: list[tuple[np.ndarray, np.ndarray]] = []

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "Isotonic":
        p = softmax(logits)
        self.knots = []
        for c in range(p.shape[1]):
            order = np.argsort(p[:, c], kind="stable")
            x = p[order, c]
            fitted = isotonic_regression((y[order] == c).astype(float), increasing=True).x
            ux, inv = np.unique(x, return_inverse=True)  # average fitted value over tied x
            uy = np.bincount(inv, weights=fitted) / np.bincount(inv)
            self.knots.append((ux, uy))
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        p = softmax(logits)
        q = np.stack([np.interp(p[:, c], *self.knots[c]) for c in range(p.shape[1])], axis=1)
        return _renormalise(q)


def mean_confidence(logits: np.ndarray, temperature: float) -> float:
    return float(softmax(logits / temperature).max(axis=1).mean())


def temperature_for_confidence(logits: np.ndarray, target: float, lo: float = 0.05, hi: float = 100.0, iters: int = 100) -> float:
    """Temperature T with mean max-softmax(logits / T) == target (bisection on log T).

    Mean top-label confidence is non-increasing in T, so bisection is valid; targets outside the
    reachable range are clipped to the boundary temperature.
    """
    a, b = np.log(lo), np.log(hi)
    if mean_confidence(logits, lo) <= target:
        return lo
    if mean_confidence(logits, hi) >= target:
        return hi
    for _ in range(iters):
        m = 0.5 * (a + b)
        if mean_confidence(logits, float(np.exp(m))) > target:
            a = m
        else:
            b = m
    return float(np.exp(0.5 * (a + b)))


@dataclass
class ATCTemperature:
    """Label-free target recalibration.

    1. ATC-MC (Garg et al. 2022): on TS-calibrated validation probabilities, choose threshold t so the
       fraction of validation examples with max-softmax > t equals validation accuracy.
    2. Estimated target accuracy = fraction of (unlabeled) target examples with TS max-softmax > t.
    3. Choose a new temperature so the target mean max-softmax equals that estimate.
    """

    base_temperature: float = 1.0
    threshold: float = field(default=float("nan"))
    val_accuracy: float = field(default=float("nan"))
    name: str = "atc_ts"

    def fit(self, val_logits: np.ndarray, val_y: np.ndarray, base_temperature: float) -> "ATCTemperature":
        self.base_temperature = base_temperature
        conf = softmax(val_logits / base_temperature).max(axis=1)
        self.val_accuracy = float((val_logits.argmax(1) == val_y).mean())
        self.threshold = float(np.quantile(conf, 1.0 - self.val_accuracy))
        return self

    def estimate_accuracy(self, target_logits: np.ndarray) -> float:
        conf = softmax(target_logits / self.base_temperature).max(axis=1)
        return float((conf > self.threshold).mean())

    def adapt(self, target_logits: np.ndarray) -> tuple[float, float]:
        """Return (estimated target accuracy, adapted temperature) using unlabeled target logits."""
        acc_hat = self.estimate_accuracy(target_logits)
        return acc_hat, temperature_for_confidence(target_logits, acc_hat)
