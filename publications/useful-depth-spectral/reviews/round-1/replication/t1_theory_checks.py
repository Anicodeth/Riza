"""Reviewer t1 (spectral theory): independent checks of the useful-depth-spectral theory.

Run from the repository root:
    python publications/useful-depth-spectral/reviews/round-1/replication/t1_theory_checks.py

Recorded through lab.registry as EXP-006-theory-check-t1. Exact checks use fractions.Fraction
and compute J_L from its *definition* (Lemma 2 expectations, matrix level, no eigendecomposition):
    C_L = (1/n) y_c^T B f,  V_L = (1/n)||P B f||^2 + (sigma^2/n) tr(B P B),  B = A_hat^L,
    J_L = C_L^2 / (Var_n(y) V_L - C_L^2),  f = mu * y_c.
Float checks compare the spectral forms (Theorem 1, Theorem 3, Proposition 2) with matrix forms.
"""
from __future__ import annotations

import itertools
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from lab import registry  # noqa: E402

FLOAT_SEED = 1
N_RANDOM = 200


# ---------- exact (Fraction) helpers ----------
def mm(A, B):
    k = len(B)
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(len(B[0]))] for i in range(len(A))]


def mv(A, x):
    return [sum(a * b for a, b in zip(r, x)) for r in A]


def eye(n):
    return [[F(int(i == j)) for j in range(n)] for i in range(n)]


def J_def(Ah, y, mu, sig2, L):
    n = len(y)
    B = eye(n)
    for _ in range(L):
        B = mm(B, Ah)
    P = [[F(int(i == j)) - F(1, n) for j in range(n)] for i in range(n)]
    yc = mv(P, y)
    f = [mu * v for v in yc]
    Bf = mv(B, f)
    C = F(1, n) * sum(a * b for a, b in zip(yc, Bf))
    PBf = mv(P, Bf)
    BPB = mm(mm(B, P), B)
    V = F(1, n) * sum(a * a for a in PBf) + sig2 * F(1, n) * sum(BPB[i][i] for i in range(n))
    vy = F(1, n) * sum(a * a for a in yc)
    return C * C / (vy * V - C * C)


def self_looped(A, d_tilde):
    n = len(A)
    return [[(A[i][j] + F(int(i == j))) / d_tilde for j in range(n)] for i in range(n)]


def cycle(n):
    return [[F(int((i - j) % n in (1, n - 1))) for j in range(n)] for i in range(n)]


def exact_checks():
    out = {}
    # Six-cycle, alternating label (Counterexample E.1)
    Ah6 = self_looped(cycle(6), 3)
    y = [F(v) for v in (1, 0, 1, 0, 1, 0)]
    rows = []
    for sig2 in (F(1), F(3, 7)):
        S2 = F(1, 4) / sig2
        for L in range(0, 7):
            J = J_def(Ah6, y, F(1), sig2, L)
            rows.append({"sigma2": str(sig2), "L": L, "J": str(J),
                         "formula_6S2_over_2_4L_plus_1": str(6 * S2 / (2 * 4 ** L + 1)),
                         "formula_holds": J == 6 * S2 / (2 * 4 ** L + 1),
                         "J0_equals_6S2_over_5": (J == S2 * F(6, 5)) if L == 0 else None})
    out["c6_alternating"] = rows
    out["c6_formula_holds_all_L_ge_1"] = all(r["formula_holds"] for r in rows if r["L"] >= 1)
    out["c6_formula_fails_at_L0"] = all(not r["formula_holds"] for r in rows if r["L"] == 0)
    out["c6_J0_correct"] = all(r["J0_equals_6S2_over_5"] for r in rows if r["L"] == 0)

    # Six-cycle, block label (positive case): limit 16/29
    yb = [F(v) for v in (1, 1, 1, 0, 0, 0)]
    blk = [J_def(Ah6, yb, F(1), F(1), L) for L in range(0, 13)]
    out["c6_block_J"] = [str(v) for v in blk]
    out["c6_block_J12_float"] = float(blk[12])
    rp, mN, n, S2 = F(8, 9), 2, 6, F(1, 4)
    out["c6_block_predicted_limit"] = str(rp ** 2 / (rp * (1 - rp) + mN / (n * S2)))

    # C4 self-looped, y = (1,0,0,0): parity limits
    Ah4 = self_looped(cycle(4), 3)
    y4 = [F(1), F(0), F(0), F(0)]
    c4 = [J_def(Ah4, y4, F(1), F(1), L) for L in range(0, 7)]
    rp, rm, mN, n, S2 = F(2, 3), F(1, 3), 3, 4, F(3, 16)
    even = (rp + rm) ** 2 / ((rp + rm) * (1 - rp - rm) + mN / (n * S2))
    odd = (rp - rm) ** 2 / ((rp + rm) - (rp - rm) ** 2 + mN / (n * S2))
    out["c4_J"] = [str(v) for v in c4]
    out["c4_pred_even"], out["c4_pred_odd"] = str(even), str(odd)
    out["c4_matches"] = all(c4[L] == (even if L % 2 == 0 else odd) for L in range(1, 7))

    # Q3 self-looped, y = 1{x1 = 0 and |x| even}: rho_+ = rho_- = 1/3 -> odd J = 0
    V = list(itertools.product((0, 1), repeat=3))
    A = [[F(int(sum(a != b for a, b in zip(u, v)) == 1)) for v in V] for u in V]
    Ahq = self_looped(A, 4)
    yq = [F(int(u[0] == 0 and sum(u) % 2 == 0)) for u in V]
    q3 = [J_def(Ahq, yq, F(1), F(1), L) for L in range(0, 8)]
    rs, mN, n, S2 = F(2, 3), 4, 8, F(3, 16)
    out["q3_J"] = [str(v) for v in q3]
    out["q3_pred_even"] = str(rs ** 2 / (rs * (1 - rs) + mN / (n * S2)))
    out["q3_odd_all_zero"] = all(q3[L] == 0 for L in range(1, 8, 2))
    out["q3_even_all_2_13"] = all(q3[L] == F(2, 13) for L in range(2, 8, 2))
    return out


# ---------- float checks ----------
def setup(A):
    n = len(A)
    At = A + np.eye(n)
    d = At.sum(1)
    Ah = At / np.sqrt(np.outer(d, d))
    lam, U = np.linalg.eigh(Ah)
    return n, d, Ah, lam, U


def float_checks():
    rng = np.random.default_rng(FLOAT_SEED)
    w = {"thmA_rel": 0.0, "thmB_abs": 0.0, "rho1_minus_kappa_max": -1.0, "c1sq_vs_1_minus_kappa": 0.0,
         "Jinf_rel": 0.0, "min_eig": 1.0}
    for _ in range(N_RANDOM):
        n = int(rng.integers(5, 14))
        while True:
            A = np.triu((rng.random((n, n)) < rng.uniform(.25, .6)).astype(float), 1)
            A = A + A.T
            if (np.linalg.matrix_power(A + np.eye(n), n) > 0).all():
                break
        n, d, Ah, lam, U = setup(A)
        y = np.zeros(n)
        y[rng.choice(n, rng.integers(1, n), replace=False)] = 1
        P = np.eye(n) - 1 / n
        yc = P @ y
        pi = y.mean()
        mu = 1.0
        sig2 = rng.uniform(.2, 3)
        c = U.T @ np.ones(n) / np.sqrt(n)
        psi = U.T @ yc
        rho = psi ** 2 / (yc @ yc)
        S2 = pi * (1 - pi) * mu ** 2 / sig2
        kappa = 1 - np.mean(np.sqrt(d)) ** 2 / np.mean(d)
        for L in (0, 1, 3, 7):
            B = np.linalg.matrix_power(Ah, L)
            C = yc @ B @ (mu * yc) / n
            Vv = mu ** 2 * np.sum((P @ B @ yc) ** 2) / n + sig2 * np.trace(B @ P @ B) / n
            Jd = C * C / (pi * (1 - pi) * Vv - C * C)
            M = lambda k: (rho * lam ** k).sum()  # noqa: E731
            G = (lam ** L * c * psi).sum() / np.linalg.norm(yc)
            N = (lam ** (2 * L) * (1 - c ** 2)).sum() / n
            Jm = M(L) ** 2 / (M(2 * L) - M(L) ** 2 - G ** 2 + N / S2)
            w["thmA_rel"] = max(w["thmA_rel"], abs(Jd - Jm) / max(1, abs(Jd)))
            v_row = sig2 * np.sum((P @ B) ** 2, 1)
            v_sp = sig2 * ((lam ** (2 * L) * U ** 2).sum(1) - 2 / np.sqrt(n) * (lam ** (2 * L) * U * c).sum(1)
                           + (lam ** (2 * L) * c ** 2).sum() / n)
            w["thmB_abs"] = max(w["thmB_abs"], float(np.abs(v_row - v_sp).max()))
        i1 = int(np.argmax(lam))
        rho1 = rho[i1]
        w["rho1_minus_kappa_max"] = max(w["rho1_minus_kappa_max"], rho1 - kappa)
        w["c1sq_vs_1_minus_kappa"] = max(w["c1sq_vs_1_minus_kappa"], abs(c[i1] ** 2 - (1 - kappa)))
        B = np.linalg.matrix_power(Ah, 4000)
        C = yc @ B @ (mu * yc) / n
        Vv = mu ** 2 * np.sum((P @ B @ yc) ** 2) / n + sig2 * np.trace(B @ P @ B) / n
        Jd = C * C / (pi * (1 - pi) * Vv - C * C)
        if kappa > 1e-9:
            Jinf = rho1 ** 2 / (rho1 * (kappa - rho1) + kappa / (n * S2))
            w["Jinf_rel"] = max(w["Jinf_rel"], abs(Jd - Jinf) / max(1, Jinf))
        w["min_eig"] = min(w["min_eig"], float(lam.min()))
    return {k: float(v) for k, v in w.items()}


def star_check(m=4):
    n = m + 1
    A = np.zeros((n, n))
    A[0, 1:] = 1
    A[1:, 0] = 1
    n, d, Ah, lam, U = setup(A)
    y = np.zeros(n)
    y[0] = 1
    yc = y - y.mean()
    psi = U.T @ yc
    rho = psi ** 2 / (yc @ yc)
    c = U.T @ np.ones(n) / np.sqrt(n)
    disp = []
    for L in (1, 2, 5):
        G = (lam ** L * c * psi).sum() / np.linalg.norm(yc)
        disp.append(float((rho * lam ** (2 * L)).sum() - (rho * lam ** L).sum() ** 2 - G ** 2))
    support = {f"{l:.6f}": float(r) for l, r in zip(lam, rho) if r > 1e-12}
    return {"rho_support": support, "dispersion_L1_L2_L5": disp, "max_abs_dispersion": max(abs(x) for x in disp)}


def main():
    cfg = {"float_seed": FLOAT_SEED, "n_random_graphs": N_RANDOM, "float_depths": [0, 1, 3, 7], "Jinf_depth": 4000}
    with registry.run("EXP-006-theory-check-t1",
                      hypothesis="UD-H1/H2/H3 (mathematical-proofs/useful-depth/PROGRAM.md); reviewer t1 round-1 checks",
                      sources=["wu2023"], config=cfg, seeds=[FLOAT_SEED], packages=["numpy"],
                      title="Reviewer t1: exact and float checks of Theorems 1/3, Props 2/5 and counterexamples") as run:
        ex = exact_checks()
        fl = float_checks()
        st = star_check()
        for k in ("c6_formula_holds_all_L_ge_1", "c6_formula_fails_at_L0", "c6_J0_correct", "c4_matches",
                  "q3_odd_all_zero", "q3_even_all_2_13"):
            run.log_metric(k, float(ex[k]))
        run.log_metric("c6_block_J12", ex["c6_block_J12_float"])
        for k, v in fl.items():
            run.log_metric(k, v)
        run.log_metric("star_max_abs_dispersion", st["max_abs_dispersion"])
        run.add_limitation("Instance checks (n <= 13, finitely many depths), not proofs.")
        run.attach_result({"exact": ex, "float": fl, "star": st})
        print({"exact_flags": {k: v for k, v in ex.items() if isinstance(v, bool)},
               "c6_block_J12": ex["c6_block_J12_float"], "c6_block_limit": ex["c6_block_predicted_limit"],
               "c4": ex["c4_J"], "q3": ex["q3_J"], "float": fl, "star": st})
    print("record:", run.path, run.sha256)


if __name__ == "__main__":
    main()
