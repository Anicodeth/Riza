"""Reviewer t3 (round 1): independent checks of Theorem A and Theorem B implementations, inside lab.registry.

Check A (Theorem A): on a fresh CSBM graph (n=400, dbar=6, gamma=0.6, seed 4001), compute J_L straight from the
definition with dense matrix powers, for f = mu * P y and white noise sigma^2 = 1:
    C = (1/n) y^T P B^L f,  V = (1/n) f^T B^L P B^L f + (sigma^2/n) tr(B^L P B^L),
    J = C^2 / (var_y V - C^2),
and compare with usefuldepth.exact_J_curve for L in {0, 1, 2, 4, 8, 16, 32}.

Check B (Theorem B): on a fresh CSBM graph (n=300, dbar=6, gamma=0.6, s=1, seed 4002), at L in {0, 3, 10, 25}:
  * usefuldepth.node_moments vs empirical per-node mean and variance of P B^L (f + g) over 20000 draws;
  * best_fixed_readout's predicted accuracy vs the Monte Carlo accuracy of that same fixed readout;
  * best_fixed_readout vs a brute-force scan of the analytic accuracy A(t) over 20001 thresholds per orientation.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = Path(__file__).resolve().parents[5]
NUM = ROOT / "mathematical-proofs" / "useful-depth" / "numerical"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(NUM))

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402
import usefuldepth as ud  # noqa: E402
from lab import registry  # noqa: E402

LS_A = [0, 1, 2, 4, 8, 16, 32]
LS_B = [0, 3, 10, 25]
DRAWS = 20000
SEED_A, SEED_B, SEED_MC = 4001, 4002, 4003


def lf_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_a():
    rng = np.random.default_rng(SEED_A)
    A, y, _, _ = ud.sample_csbm(400, 6, 0.6, rng)
    n = len(y); mu, sigma2 = 1.0, 1.0
    Ah = ud.normalized_adjacency(A); B = Ah.toarray()
    P = np.eye(n) - np.ones((n, n)) / n
    yv = y.astype(float); f = mu * (P @ yv)
    pi = float(yv.mean()); var_y = float(yv @ P @ yv) / n
    S2 = pi * (1 - pi) * mu * mu / sigma2
    ref = ud.exact_J_curve(Ah, y, S2, LS_A)["J"]
    rows = []
    for i, L in enumerate(LS_A):
        BL = np.linalg.matrix_power(B, L)
        BLf = BL @ f
        C = float((P @ yv) @ BLf) / n
        V = float(BLf @ (P @ BLf)) / n + sigma2 * float(np.trace(BL @ P @ BL)) / n
        J = C * C / (var_y * V - C * C)
        rows.append({"L": L, "J_dense": J, "J_exact_J_curve": float(ref[i]), "rel_diff": abs(J - ref[i]) / abs(J)})
        print("A", L, J, ref[i], rows[-1]["rel_diff"], flush=True)
    return rows


def check_b():
    rng = np.random.default_rng(SEED_B)
    A, y, _, _ = ud.sample_csbm(300, 6, 0.6, rng)
    n = len(y); s, sigma2 = 1.0, 1.0
    f = s * (y - 0.5)
    B = ud.normalized_adjacency(A).toarray()
    lam, U = np.linalg.eigh(B)
    P = np.eye(n) - np.ones((n, n)) / n
    sgn = np.where(y == 1, 1.0, -1.0)
    mc = np.random.default_rng(SEED_MC)
    rows = []
    for L in LS_B:
        m, v = ud.node_moments(lam, U, f, sigma2, L)
        sd = np.sqrt(v)
        acc, t, orient = ud.best_fixed_readout(m, sd, y)
        M = P @ np.linalg.matrix_power(B, L)
        W = (f[None, :] + np.sqrt(sigma2) * mc.standard_normal((DRAWS, n))) @ M.T
        mean_err = float(np.max(np.abs(W.mean(axis=0) - m)) / np.sqrt(np.max(v)))
        var_rel = float(np.max(np.abs(W.var(axis=0) - v) / v))
        if t is None:
            acc_mc = max(float(np.mean(y == 1)), float(np.mean(y == 0)))
        else:
            acc_mc = float(np.mean((orient * sgn[None, :] * (W - t)) > 0))
        lo = float(np.min(m - 8 * sd)); hi = float(np.max(m + 8 * sd))
        ts = np.linspace(lo, hi, 20001)
        scan = np.array([norm.cdf(sgn * (m - tt) / sd).mean() for tt in ts])
        brute = max(float(scan.max()), float((1 - scan).max()), float(max(np.mean(y == 1), np.mean(y == 0))))
        row = {"L": L, "acc_theorem_B": float(acc), "threshold": t, "orientation": int(orient), "acc_monte_carlo": acc_mc,
               "abs_diff_mc": abs(acc_mc - acc), "brute_force_max": brute, "brute_minus_readout": brute - acc,
               "max_mean_err_in_sd": mean_err, "max_var_rel_err": var_rel}
        rows.append(row)
        print("B", row, flush=True)
    return rows


def main():
    config = {"theorem_A": {"n": 400, "dbar": 6, "gamma": 0.6, "mu": 1.0, "sigma2": 1.0, "seed": SEED_A, "Ls": LS_A},
              "theorem_B": {"n": 300, "dbar": 6, "gamma": 0.6, "s": 1.0, "sigma2": 1.0, "seed": SEED_B, "mc_seed": SEED_MC,
                            "draws": DRAWS, "Ls": LS_B, "brute_force_thresholds": 20001},
              "blas_threads": 2,
              "code_sha256_lf": {"usefuldepth.py": lf_sha(NUM / "usefuldepth.py"), "t3_theorem_check.py": lf_sha(Path(__file__))}}
    with registry.run("EXP-006-theorem-check-t3", hypothesis="usefuldepth.exact_J_curve and node_moments/best_fixed_readout implement Theorems A and B (review round 1, t3)",
                      sources=[], config=config, seeds=[SEED_A, SEED_B, SEED_MC], packages=["numpy", "scipy"],
                      title="Reviewer t3: dense Theorem A check and Monte Carlo Theorem B check") as run:
        a = check_a(); b = check_b()
        run.log_metric("theorem_A_max_rel_diff", max(r["rel_diff"] for r in a))
        run.log_metric("theorem_B_max_abs_diff_mc", max(r["abs_diff_mc"] for r in b))
        run.log_metric("theorem_B_max_brute_minus_readout", max(r["brute_minus_readout"] for r in b))
        run.add_limitation("One graph per check; Monte Carlo error at 20000 draws is about 1e-4 to 3e-4 in accuracy.")
        run.attach_result({"theorem_A": a, "theorem_B": b,
                           "theorem_A_max_rel_diff": max(r["rel_diff"] for r in a),
                           "theorem_B_max_abs_diff_mc": max(r["abs_diff_mc"] for r in b),
                           "theorem_B_max_brute_minus_readout": max(r["brute_minus_readout"] for r in b)})
    print("wrote", run.path, run.sha256, run.record["status"])


if __name__ == "__main__":
    main()
