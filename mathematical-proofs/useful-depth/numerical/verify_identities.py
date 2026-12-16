"""Exact-arithmetic checks of the algebraic identities in THEORY.md (stdlib only).

These are NOT formal proofs. They check the identities on many random rational instances with
fractions.Fraction (no rounding), and check Proposition D's stationarity/convexity with 60-digit
decimal arithmetic. Run:  python verify_identities.py
"""
from __future__ import annotations

import random
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usefuldepth as ud  # noqa: E402


def random_symmetric(n, rng, den=7):
    B = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            v = Fraction(rng.randint(-den, den), den)
            B[i][j] = B[j][i] = v
    return B


def regular_cycle_with_loops(n):
    """Â = (A + I)/3 for the n-cycle: rational because the graph is 2-regular."""
    B = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        for j in (i - 1, i, i + 1):
            B[i][j % n] = Fraction(1, 3)
    return B


def check_lemma1(trials, rng):
    for _ in range(trials):
        n = rng.randint(4, 9)
        y = [1] * rng.randint(1, n - 1)
        y += [0] * (n - len(y)); rng.shuffle(y)
        z = [Fraction(rng.randint(-20, 20), rng.randint(1, 9)) for _ in range(n)]
        if len(set(z)) < 3:
            continue
        a, b = ud.binary_between_within(y, z)
        assert a == b, (a, b)
    return True


def check_theorem_A(trials, rng):
    """Definition-level ratio == master formula, exactly, for symmetric rational B."""
    count = 0
    for t in range(trials):
        n = rng.randint(4, 7)
        B = regular_cycle_with_loops(n) if t % 3 == 0 else random_symmetric(n, rng)
        y = [1] * rng.randint(1, n - 1); y += [0] * (n - len(y)); rng.shuffle(y)
        mu = Fraction(rng.randint(1, 9), rng.randint(1, 5))
        sigma2 = Fraction(rng.randint(1, 9), rng.randint(1, 5))
        pi = Fraction(sum(y), n)
        f = [mu * (Fraction(v) - pi) for v in y]          # f = mu * P y
        for L in range(0, 4):
            lhs = ud.fisher_from_definition(B, y, f, sigma2, L)
            rhs = ud.fisher_from_master_exact(B, y, mu, sigma2, L)
            assert lhs == rhs, (t, L, lhs, rhs)
            count += 1
    return count


def check_dispersion_nonneg(trials, rng):
    """Var_rho(lambda^L) - G_L^2 >= 0 (it is a within-class variance), exact."""
    for _ in range(trials):
        n = rng.randint(4, 7)
        B = random_symmetric(n, rng)
        y = [1] * rng.randint(1, n - 1); y += [0] * (n - len(y)); rng.shuffle(y)
        for L in range(0, 4):
            M, M2, Gsq, N, pi = ud.master_terms_exact(B, y, L)
            assert M2 - M * M - Gsq >= 0
            assert N >= 0
    return True


def check_L0(trials, rng):
    """J_0 = S^2 * n/(n-1): the raw-feature Fisher ratio."""
    for _ in range(trials):
        n = rng.randint(4, 8)
        B = random_symmetric(n, rng)
        y = [1] * rng.randint(1, n - 1); y += [0] * (n - len(y)); rng.shuffle(y)
        mu = Fraction(rng.randint(1, 9), 3); sigma2 = Fraction(rng.randint(1, 9), 2)
        pi = Fraction(sum(y), n)
        S2 = pi * (1 - pi) * mu * mu / sigma2
        assert ud.fisher_from_master_exact(B, y, mu, sigma2, 0) == S2 * n / (n - 1)
    return True


def check_prop_D(cases):
    """h'(L*) = 0 and h''(L*) > 0 at the closed form, 60-digit decimals."""
    getcontext().prec = 60
    worst = Decimal(0)
    for (n, kappa, lam_s, r, eps, S2) in cases:
        n, kappa, lam_s, r, eps, S2 = map(Decimal, (n, kappa, lam_s, r, eps, S2))
        alpha = 1 / S2 + eps
        beta = kappa / (n * S2)
        ln = lambda x: x.ln()  # noqa: E731
        Lstar = (ln(n / kappa) + ln(1 + eps * S2) + ln(ln(lam_s / r) / ln(1 / lam_s))) / (2 * ln(1 / r))
        # h(L) = alpha (r/lam)^{2L} + beta lam^{-2L}
        a = 2 * ln(r / lam_s); b = -2 * ln(lam_s)
        dh = alpha * a * (a * Lstar).exp() + beta * b * (b * Lstar).exp()
        d2h = alpha * a * a * (a * Lstar).exp() + beta * b * b * (b * Lstar).exp()
        scale = alpha * abs(a) * (a * Lstar).exp() + beta * b * (b * Lstar).exp()
        rel = abs(dh) / scale
        assert rel < Decimal("1e-50"), rel
        assert d2h > 0
        worst = max(worst, rel)
    return worst


def main():
    rng = random.Random(20261216)
    out = {}
    out["lemma1"] = check_lemma1(200, rng)
    out["theoremA_instances"] = check_theorem_A(60, rng)
    out["dispersion_nonneg"] = check_dispersion_nonneg(60, rng)
    out["J0"] = check_L0(60, rng)
    cases = [(2000, 0.0125, 0.7, 0.45, 0.1, 1.0), (500, 0.04, 0.6, 0.5, 0.3, 4.0),
             (19717, 0.2, 0.95, 0.9, 0.5, 0.25), (10 ** 6, 0.01, 0.8, 0.3, 0.05, 9.0)]
    out["propD_worst_rel_derivative"] = str(check_prop_D(cases))
    print(out)
    return out


if __name__ == "__main__":
    main()
