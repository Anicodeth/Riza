"""Selective-prediction metrics: risk-coverage curve, AURC, E-AURC, AUROC, thresholds.

Conventions
-----------
``scores``: confidence, higher = accept first. ``errors``: 1 if the prediction is wrong, else 0.
The selective classifier accepts every example with ``score >= tau``.

Ties. A threshold cannot split examples with equal scores, so the risk-coverage curve is
evaluated only at the end of each tie group (all examples with one score value are accepted
together). With no ties this equals the per-example definition of Geifman, Uziel & El-Yaniv
(ICLR 2019), AURC = (1/n) sum_{k=1..n} risk(top k). With ties it is the curve that a
deployable threshold can actually realise (histogram binning and isotonic regression produce
many ties). The ``*_ref`` functions are slow pure-Python implementations of the same
definitions, used by the tests (CI runs them without numpy).

Optimal AURC (Geifman et al. 2019, eq. 3): an oracle ranking puts all n_c correct examples
first, so AURC* = (1/n) sum_{i=1..n_e} i / (n_c + i). E-AURC = AURC - AURC*.
"""
from __future__ import annotations

import math
from typing import Sequence

# --------------------------------------------------------------------------- pure Python


def _groups_desc(scores: Sequence[float], errors: Sequence[float]) -> list[tuple[float, int, float]]:
    """(score, count, error count) per distinct score, in descending score order."""
    acc: dict[float, list[float]] = {}
    for s, e in zip(scores, errors):
        g = acc.setdefault(float(s), [0, 0.0])
        g[0] += 1
        g[1] += float(e)
    return [(s, int(c), err) for s, (c, err) in sorted(acc.items(), key=lambda kv: -kv[0])]


def rc_curve_ref(scores: Sequence[float], errors: Sequence[float]) -> tuple[list[float], list[float]]:
    """Coverage and selective risk at the end of every tie group (descending score)."""
    n = len(scores)
    if n == 0 or n != len(errors):
        raise ValueError("scores and errors must be non-empty and of equal length")
    cov, risk = [], []
    m = e = 0.0
    for _, c, err in _groups_desc(scores, errors):
        m += c
        e += err
        cov.append(m / n)
        risk.append(e / m)
    return cov, risk


def aurc_ref(scores: Sequence[float], errors: Sequence[float]) -> float:
    """Brute force: sum over distinct thresholds t of P(score == t) * risk(score >= t)."""
    n = len(scores)
    if n == 0 or n != len(errors):
        raise ValueError("scores and errors must be non-empty and of equal length")
    total = 0.0
    for t in set(float(s) for s in scores):
        acc = [e for s, e in zip(scores, errors) if s >= t]
        total += sum(1 for s in scores if s == t) / n * (sum(acc) / len(acc))
    return total


def aurc_optimal(n_errors: int, n: int) -> float:
    """Exact AURC of the oracle ranking (Geifman et al. 2019, eq. 3)."""
    if not 0 <= n_errors <= n or n == 0:
        raise ValueError("need 0 <= n_errors <= n, n > 0")
    n_c = n - n_errors
    return sum(i / (n_c + i) for i in range(1, n_errors + 1)) / n


def aurc_optimal_approx(error_rate: float) -> float:
    """Large-n approximation r + (1 - r) ln(1 - r) (Geifman et al. 2019, Sec. 3)."""
    r = error_rate
    return r + (1 - r) * math.log(1 - r) if r < 1 else 1.0


def auroc_ref(scores: Sequence[float], errors: Sequence[float]) -> float:
    """P(score of a correct example > score of an error), ties counted 1/2 (failure-detection AUROC)."""
    pos = [s for s, e in zip(scores, errors) if not e]
    neg = [s for s, e in zip(scores, errors) if e]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


# --------------------------------------------------------------------------- numpy


def _np():
    import numpy as np

    return np


def _sorted_groups(scores, errors):
    """Group ends (exclusive cumulative counts), cumulative errors and scores, descending."""
    np = _np()
    s = np.asarray(scores, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    if s.ndim != 1 or s.shape != e.shape or len(s) == 0:
        raise ValueError("scores and errors must be equal-length non-empty 1-d arrays")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    order = np.argsort(-s, kind="stable")
    s, e = s[order], e[order]
    last = np.ones(len(s), dtype=bool)
    last[:-1] = s[1:] != s[:-1]  # last element of each tie group
    ends = np.flatnonzero(last) + 1  # accepted count at each group end
    cum_err = np.cumsum(e)[ends - 1]
    return ends, cum_err, s[ends - 1]


def rc_curve(scores, errors):
    """(coverage, risk, threshold) at the end of each tie group, by decreasing threshold."""
    ends, cum_err, thr = _sorted_groups(scores, errors)
    n = float(len(scores))
    return ends / n, cum_err / ends, thr


def aurc(scores, errors) -> float:
    np = _np()
    ends, cum_err, _ = _sorted_groups(scores, errors)
    sizes = np.diff(np.concatenate([[0], ends]))
    return float(np.sum(sizes * (cum_err / ends)) / ends[-1])


def e_aurc(scores, errors) -> float:
    np = _np()
    e = np.asarray(errors)
    return aurc(scores, errors) - aurc_optimal(int(round(float(e.sum()))), len(e))


def auroc(scores, errors) -> float:
    """Mann-Whitney AUROC for separating correct (positive) from wrong predictions; ties = 1/2."""
    np = _np()
    s = np.asarray(scores, dtype=np.float64)
    e = np.asarray(errors).astype(bool)
    n_pos, n_neg = int((~e).sum()), int(e.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    ss = s[order]
    # average ranks over ties (1-based)
    starts = np.flatnonzero(np.concatenate([[True], ss[1:] != ss[:-1]]))
    ends = np.concatenate([starts[1:], [len(ss)]])
    avg = (starts + ends + 1) / 2.0
    ranks[order] = np.repeat(avg, ends - starts)
    return float((ranks[~e].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def threshold_for_coverage(scores, coverage: float) -> float:
    """Largest tau with coverage(score >= tau) >= ``coverage`` (ties may push coverage higher)."""
    np = _np()
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    s = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    k = int(math.ceil(coverage * len(s) - 1e-9))
    return float(s[max(k, 1) - 1])


def threshold_for_risk(scores, errors, target_risk: float) -> float:
    """tau giving the largest coverage whose selective risk is <= ``target_risk``; +inf if none."""
    np = _np()
    cov, risk, thr = rc_curve(scores, errors)
    ok = np.flatnonzero(risk <= target_risk + 1e-12)
    return float(thr[ok[-1]]) if len(ok) else float("inf")


def selective_at(scores, errors, tau: float) -> dict:
    """Coverage and selective risk when accepting ``score >= tau`` (risk is None if nothing accepted)."""
    np = _np()
    s = np.asarray(scores, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    acc = s >= tau
    k = int(acc.sum())
    return {"coverage": k / len(s), "risk": float(e[acc].mean()) if k else None, "accepted": k}


def risk_at_coverage(scores, errors, coverage: float) -> float:
    return selective_at(scores, errors, threshold_for_coverage(scores, coverage))["risk"]


# --------------------------------------------------------------------------- confidence scores


def msp(probs):
    return _np().asarray(probs).max(axis=1)


def neg_entropy(probs, eps: float = 1e-12):
    np = _np()
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    return (p * np.log(p)).sum(axis=1)


def max_logit(logits):
    return _np().asarray(logits).max(axis=1)


def logit_margin(logits):
    np = _np()
    z = np.sort(np.asarray(logits), axis=1)
    return z[:, -1] - z[:, -2]
