"""Useful-depth theory: exact Fisher-ratio curves for linear SGC-style propagation.

Two layers:
  * stdlib-only functions (no numpy): the scalar master formula, the closed-form
    useful depth, and exact-rational helpers used by verify_identities.py.
  * numpy/scipy functions (imported lazily): normalized adjacency, spectral
    profiles, exact J_L curves on a realized graph, CSBM sampling, mean-field
    predictor, and a small Newton logistic regression.

Notation follows mathematical-proofs/useful-depth/THEORY.md.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Sequence

# ---------------------------------------------------------------------------
# stdlib-only part
# ---------------------------------------------------------------------------


def master_J(M_L: float, M_2L: float, G_L: float, N_2L: float, S2: float) -> float:
    """Theorem A: J_L = M_L^2 / (M_2L - M_L^2 - G_L^2 + N_2L / S2).

    Returns +inf when the denominator is exactly zero (noise-free, no dispersion).
    """
    den = M_2L - M_L * M_L - G_L * G_L + (N_2L / S2 if S2 != float("inf") else 0.0)
    if den == 0:
        return float("inf")
    return (M_L * M_L) / den


def closed_form_Lstar(n: float, kappa: float, lam_s: float, r: float, eps: float, S2: float) -> float:
    """Proposition D: continuous maximiser of the two-scale reduced J_L.

    L* = [log(n/kappa) + log(1 + eps*S2) + log(log(lam_s/r)/log(1/lam_s))] / (2 log(1/r))

    Conventions (see THEORY.md, Prop. D):
      * returns 0.0 if lam_s <= r (no mode survives the bulk) or the formula is negative;
      * returns +inf if kappa == 0 (no degree floor) or lam_s >= 1 (non-decaying label mode).
    """
    if not (0 < r < 1):
        raise ValueError("need 0 < r < 1")
    if lam_s <= r:
        return 0.0
    if lam_s >= 1 or kappa <= 0:
        return float("inf")
    val = (math.log(n / kappa) + math.log(1 + eps * S2)
           + math.log(math.log(lam_s / r) / math.log(1 / lam_s))) / (2 * math.log(1 / r))
    return max(0.0, val)


def reduced_h(L: float, alpha: float, beta: float, lam_s: float, r: float) -> float:
    """h(L) = (alpha r^{2L} + beta) / lam_s^{2L}; J is a decreasing function of h (Prop. D)."""
    return (alpha * r ** (2 * L) + beta) / lam_s ** (2 * L)


# --- exact rational linear algebra (for identity checks without floating point) ---

def fmat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def fmat_vec(A, v):
    return [sum(A[i][k] * v[k] for k in range(len(v))) for i in range(len(A))]


def fdot(a, b):
    return sum(x * y for x, y in zip(a, b))


def fidentity(n):
    return [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]


def fmat_pow(A, L):
    out = fidentity(len(A))
    for _ in range(L):
        out = fmat_mul(out, A)
    return out


def fisher_from_definition(B, y: Sequence[int], f: Sequence[Fraction], sigma2: Fraction, L: int) -> Fraction:
    """J_L straight from the definition (ratio of noise-expectations), exact.

    E_g Cov_n(y, z) and E_g Var_n(z) for z = B^L (f + sigma g), g ~ N(0, I):
      C = (1/n) y^T P B^L f,
      V = (1/n) f^T B^L P B^L f + (sigma^2/n) tr(B^L P B^L)   (B symmetric).
    """
    n = len(y)
    one = Fraction(1)
    P = [[Fraction(int(i == j)) - one / n for j in range(n)] for i in range(n)]
    BL = fmat_pow(B, L)
    yv = [Fraction(v) for v in y]
    Py = fmat_vec(P, yv)
    BLf = fmat_vec(BL, list(f))
    C = fdot(Py, BLf) / n
    PBLf = fmat_vec(P, BLf)
    V_sig = fdot(BLf, PBLf) / n
    BPB = fmat_mul(fmat_mul(BL, P), BL)
    V_noise = sigma2 * sum(BPB[i][i] for i in range(n)) / n
    var_y = fdot(yv, Py) / n
    return C * C / (var_y * (V_sig + V_noise) - C * C)


def master_terms_exact(B, y: Sequence[int], L: int):
    """Exact (M_L, M_2L, G_L, N_2L, pi) for symmetric rational B (matrix form of Prop. 1)."""
    n = len(y)
    one = Fraction(1)
    P = [[Fraction(int(i == j)) - one / n for j in range(n)] for i in range(n)]
    yv = [Fraction(v) for v in y]
    yc = fmat_vec(P, yv)
    nyc2 = fdot(yc, yc)
    BL = fmat_pow(B, L)
    v = fmat_vec(BL, yc)
    M_L = fdot(yc, v) / nyc2
    M_2L = fdot(v, v) / nyc2
    G_sq = (sum(v) ** 2) / (n * nyc2)          # G_L^2 kept squared: stays rational
    BPB = fmat_mul(fmat_mul(BL, P), BL)
    N_2L = sum(BPB[i][i] for i in range(n)) / n
    pi = Fraction(sum(y), n)
    return M_L, M_2L, G_sq, N_2L, pi


def fisher_from_master_exact(B, y, mu: Fraction, sigma2: Fraction, L: int) -> Fraction:
    """Theorem A evaluated exactly, for f = mu * P y."""
    M_L, M_2L, G_sq, N_2L, pi = master_terms_exact(B, y, L)
    S2 = pi * (1 - pi) * mu * mu / sigma2
    return M_L * M_L / (M_2L - M_L * M_L - G_sq + N_2L / S2)


def binary_between_within(y: Sequence[int], z: Sequence[Fraction]):
    """Lemma 1 pieces for a binary label: (R^2/(1-R^2), pi(1-pi) Delta^2 / W)."""
    n = len(y)
    n1 = sum(y)
    n0 = n - n1
    pi = Fraction(n1, n)
    m1 = sum(zi for zi, yi in zip(z, y) if yi) / n1
    m0 = sum(zi for zi, yi in zip(z, y) if not yi) / n0
    mean = sum(z) / n
    var_z = sum((zi - mean) ** 2 for zi in z) / n
    cov = sum((Fraction(yi) - pi) * (zi - mean) for zi, yi in zip(z, y)) / n
    R2 = cov * cov / (pi * (1 - pi) * var_z)
    W = (sum((zi - m1) ** 2 for zi, yi in zip(z, y) if yi) + sum((zi - m0) ** 2 for zi, yi in zip(z, y) if not yi)) / n
    return R2 / (1 - R2), pi * (1 - pi) * (m1 - m0) ** 2 / W


# ---------------------------------------------------------------------------
# numpy / scipy part
# ---------------------------------------------------------------------------


def _np():
    import numpy as np  # noqa: WPS433
    return np


def normalized_adjacency(A, self_loops: bool = True):
    """Return Â = D̃^{-1/2}(A + I)D̃^{-1/2} (or without +I) as scipy CSR, float64."""
    np = _np()
    import scipy.sparse as sp
    A = sp.csr_matrix(A, dtype=np.float64)
    A = ((A + A.T) > 0).astype(np.float64)
    A.setdiag(0)
    A.eliminate_zeros()
    if self_loops:
        A = A + sp.identity(A.shape[0], format="csr")
    deg = np.asarray(A.sum(axis=1)).ravel()
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-300)), 0.0)
    D = sp.diags(dinv)
    return (D @ A @ D).tocsr()


def trace_powers(Ahat, Ls, mode: str = "auto", probes: int = 64, seed: int = 0):
    """tr(Â^{2L})/n and ||Â^L 1||^2/n^2 for L in Ls.

    mode 'eig' uses dense eigvalsh (exact up to float); 'hutch' uses Rademacher probes.
    Returns dict with arrays 'tr2L_over_n', 'one_term' (= ||Â^L 1||^2 / n^2), 'mode', 'probes'.
    """
    np = _np()
    n = Ahat.shape[0]
    Ls = list(Ls)
    if mode == "auto":
        mode = "eig" if n <= 5000 else "hutch"
    out_tr = np.zeros(len(Ls))
    if mode == "eig":
        lam = np.linalg.eigvalsh(Ahat.toarray())
        for i, L in enumerate(Ls):
            out_tr[i] = np.sum(lam ** (2 * L)) / n
    else:
        rng = np.random.default_rng(seed)
        W = rng.choice([-1.0, 1.0], size=(n, probes))
        Lmax = max(Ls)
        cur = W.copy()
        want = {L: i for i, L in enumerate(Ls)}
        for L in range(Lmax + 1):
            if L in want:
                out_tr[want[L]] = np.mean(np.sum(cur * cur, axis=0)) / n
            if L < Lmax:
                cur = Ahat @ cur
    one = np.ones(n)
    cur = one.copy()
    one_term = np.zeros(len(Ls))
    want = {L: i for i, L in enumerate(Ls)}
    for L in range(max(Ls) + 1):
        if L in want:
            one_term[want[L]] = float(cur @ cur) / n ** 2
        if L < max(Ls):
            cur = Ahat @ cur
    return {"tr2L_over_n": out_tr, "one_term": one_term, "mode": mode, "probes": probes if mode == "hutch" else 0}


def noise_moment_spectral(lam, U, Ls, floor=None):
    """N_2L = (1/n) sum_k lambda_k^{2L} (1 - c_k^2), evaluated without cancellation.

    Decaying modes (|lambda| < 1) are summed term by term (all terms >= 0). The lambda = 1 eigenspace
    contributes a constant that is computed ANALYTICALLY when `floor` is given (ud.degree_floor: exactly
    0 on regular graphs). Otherwise it is computed from the eigenvectors, which leaves a ~1e-16/n rounding
    floor. The old tr(Â^{2L})/n - ||Â^L 1||^2/n^2 cancels catastrophically when N_2L is far below 1/n.
    """
    np = _np()
    n = U.shape[0]
    c2 = (U.T @ np.ones(n)) ** 2 / n
    one = np.isclose(lam, 1.0, rtol=0.0, atol=1e-9)   # rtol=0: slowly mixing modes (1 - 1e-5) are NOT stationary
    w = np.clip(1.0 - c2, 0.0, None)
    const = float(floor) if floor is not None else float(np.sum(w[one])) / n
    dec = ~one
    return np.array([const + float(np.sum(np.abs(lam[dec]) ** (2 * L) * w[dec])) / n for L in Ls])


def label_moments(Ahat, y, Ls):
    """M_L, M_2L, G_L for a binary label y via matvecs (no eigendecomposition)."""
    np = _np()
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    yc = y - y.mean()
    nyc2 = float(yc @ yc)
    Ls = list(Ls)
    want = {L: i for i, L in enumerate(Ls)}
    M = np.zeros(len(Ls)); M2 = np.zeros(len(Ls)); G = np.zeros(len(Ls))
    v = yc.copy()
    for L in range(max(Ls) + 1):
        if L in want:
            i = want[L]
            M[i] = float(yc @ v) / nyc2
            M2[i] = float(v @ v) / nyc2
            G[i] = float(v.sum()) / math.sqrt(n * nyc2)
        if L < max(Ls):
            v = Ahat @ v
    return M, M2, G


def exact_J_curve(Ahat, y, S2, Ls, traces=None):
    """Theorem A on a realized graph for f = mu * P y, white noise. Returns dict of arrays."""
    np = _np()
    M, M2, G = label_moments(Ahat, y, Ls)
    if traces is None:
        traces = trace_powers(Ahat, Ls)
    N2L = traces["tr2L_over_n"] - traces["one_term"]
    J = np.array([master_J(M[i], M2[i], G[i], N2L[i], S2) for i in range(len(M))])
    return {"M": M, "M2": M2, "G": G, "N2L": N2L, "J": J}


def general_J_curve(Ahat, y, f, sigma2, Ls, traces=None, residual=None):
    """Matrix form of the exact ratio for an arbitrary signal vector f.

    If `residual` (a fixed vector e) is given, the white-noise term sigma2*N_2L is replaced by
    (1/n)||P Â^L e||^2 ("colored", deterministic residual, cross terms dropped).
    """
    np = _np()
    y = np.asarray(y, dtype=np.float64); f = np.asarray(f, dtype=np.float64)
    n = y.size
    yc = y - y.mean()
    var_y = float(yc @ yc) / n
    Ls = list(Ls)
    want = {L: i for i, L in enumerate(Ls)}
    C = np.zeros(len(Ls)); Vs = np.zeros(len(Ls)); Ve = np.zeros(len(Ls))
    v = f.copy()
    e = None if residual is None else np.asarray(residual, dtype=np.float64).copy()
    for L in range(max(Ls) + 1):
        if L in want:
            i = want[L]
            C[i] = float(yc @ v) / n
            vc = v - v.mean()
            Vs[i] = float(vc @ vc) / n
            if e is not None:
                ec = e - e.mean()
                Ve[i] = float(ec @ ec) / n
        if L < max(Ls):
            v = Ahat @ v
            if e is not None:
                e = Ahat @ e
    if e is None:
        if traces is None:
            traces = trace_powers(Ahat, Ls)
        Ve = sigma2 * (traces["tr2L_over_n"] - traces["one_term"])
    den = var_y * (Vs + Ve) - C * C
    with np.errstate(divide="ignore"):
        J = np.where(den > 0, C * C / np.where(den > 0, den, 1.0), np.inf)
    return {"C": C, "V_signal": Vs, "V_noise": Ve, "J": J, "var_y": var_y}


def degree_floor(A, self_loops: bool = True):
    """Non-decaying (|lambda|=1) part of N_2L and its number of degrees of freedom.

    With self-loops the lambda=1 eigenspace of Â is spanned by D̃^{1/2} 1_C (one vector per
    connected component C) and there is no lambda=-1 eigenvalue, so
        N_floor = (1/n) sum_C (1 - c_C^2),   c_C^2 = (sum_{i in C} sqrt(d̃_i))^2 / (n sum_{i in C} d̃_i).
    For a connected graph this is kappa/n with kappa = 1 - c^2 = 1 - (mean sqrt d̃)^2 / mean d̃.
    Returns (N_floor, number_of_components).
    """
    np = _np()
    import scipy.sparse.csgraph as csgraph
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel() + (1.0 if self_loops else 0.0)
    ncomp, lab = csgraph.connected_components(A, directed=False)
    sq = np.sqrt(deg)
    num = np.bincount(lab, weights=sq, minlength=ncomp)
    den = np.bincount(lab, weights=deg, minlength=ncomp)
    c2 = num ** 2 / (n * den)
    return float(np.sum(1 - c2) / n), int(ncomp)


def sample_csbm(n: int, dbar: float, gamma: float, rng, self_check: bool = True):
    """Two-block balanced SBM with expected degree dbar and gamma=(p-q)/(p+q). Returns (A csr, y)."""
    np = _np()
    import scipy.sparse as sp
    s = 2.0 * dbar / n           # p + q
    p = s * (1 + gamma) / 2.0
    q = s * (1 - gamma) / 2.0
    if not (0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("invalid p, q")
    y = np.zeros(n, dtype=np.int64); y[n // 2:] = 1
    same = (y[:, None] == y[None, :])
    prob = np.where(same, p, q)
    U = rng.random((n, n))
    upper = np.triu(U < prob, k=1)
    A = upper | upper.T
    return sp.csr_matrix(A.astype(np.float64)), y, p, q


def semicircle_moments(c0: float, R0: float, Ks: Sequence[int], grid: int = 4001):
    """E[(c0 + X)^k] for X ~ semicircle on [-R0, R0] (Gauss-Chebyshev-like quadrature)."""
    np = _np()
    t = np.linspace(-1, 1, grid)
    w = np.sqrt(np.maximum(0.0, 1 - t * t))
    w = w / w.sum()
    x = c0 + R0 * t
    return np.array([float(np.sum(w * x ** k)) for k in Ks])


def poisson_kappa(dbar: float, kmax: int = 400) -> float:
    """kappa = 1 - (E sqrt(D+1))^2 / E(D+1) for D ~ Poisson(dbar) (degree-heterogeneity index)."""
    np = _np()
    k = np.arange(kmax)
    logp = -dbar + k * math.log(dbar) - np.array([math.lgamma(int(i) + 1) for i in k])
    pk = np.exp(logp); pk /= pk.sum()
    return float(1 - (np.sum(pk * np.sqrt(k + 1))) ** 2 / np.sum(pk * (k + 1)))


def mean_field_J(n: int, dbar: float, gamma: float, S2: float, Ls):
    """Mean-field (no realized graph) J_L for the two-block CSBM, symmetric Â with self-loops.

    Heuristic ingredients (THEORY.md §5): bulk = semicircle centered at 1/(dbar+1) with radius
    2 sqrt(dbar)/(dbar+1); spike theta = dbar*gamma/(dbar+1); BBP outlier location
    lam_s = c0 + theta + sw^2/theta and eigenvector defect eps = sw^2/theta^2 (eps=1 below the
    Kesten-Stigum-type threshold dbar*gamma^2 <= 1); degree floor kappa/n with Poisson degrees.
    """
    np = _np()
    c0 = 1.0 / (dbar + 1); sw = math.sqrt(dbar) / (dbar + 1); R0 = 2 * sw
    theta = dbar * abs(gamma) / (dbar + 1)
    if theta > sw:
        eps = (sw / theta) ** 2
        lam_s = c0 + math.copysign(theta + sw * sw / theta, gamma)
    else:
        eps = 1.0
        lam_s = c0
    kappa = poisson_kappa(dbar)
    Ls = list(Ls)
    B1 = semicircle_moments(c0, R0, Ls)
    B2 = semicircle_moments(c0, R0, [2 * L for L in Ls])
    lam = np.array([lam_s ** L for L in Ls]); lam2 = lam * lam
    M = (1 - eps) * lam + eps * B1
    M2 = (1 - eps) * lam2 + eps * B2
    N2L = B2 + kappa / n + lam2 / n
    J = np.array([master_J(M[i], M2[i], 0.0, N2L[i], S2) for i in range(len(Ls))])
    return {"J": J, "lam_s": lam_s, "eps": eps, "kappa": kappa, "R_edge": c0 + R0, "c0": c0}


def _node_moments(lam, U, U2, c, Utf, sigma2, L):
    np = _np()
    n = U.shape[0]
    lL = lam ** L
    m = U @ (lL * Utf); m = m - m.mean()
    # ||row_i(Â^L) - (1/n) 1^T Â^L||^2
    v = U2 @ (lL * lL) - 2.0 * (U @ (lL * lL * c)) / n + float(np.sum((lL * c) ** 2)) / n ** 2
    return m, sigma2 * np.maximum(v, 1e-300)


def node_moments(lam, U, f, sigma2, L):
    """Exact per-node mean and variance of P Â^L (f + sigma g) (Theorem B ingredients)."""
    np = _np()
    n = U.shape[0]
    return _node_moments(lam, U, U * U, U.T @ np.ones(n), U.T @ np.asarray(f, dtype=np.float64), sigma2, L)


def best_fixed_readout(m, sd, y, n_grid: int = 401, n_refine: int = 3):
    """max over fixed 1-D readouts of E[accuracy] = mean_i Phi(sgn_i * s * (m_i - t) / sd_i).

    Candidates:
      * constant classifiers (t -> +/- infinity), accuracy max(pi, 1 - pi);
      * a threshold grid over the variance-aware range [min(m - 8 sd), max(m + 8 sd)], outside which
        every Phi term is within 1e-15 of its limit, so the constants cover it;
      * bounded scalar refinement (Brent) around the best grid points of both orientations.
    A(t) is smooth, so the grid plus local refinement finds the global maximum up to grid resolution
    for multimodal A(t); returns (accuracy, threshold or None for a constant, orientation).
    """
    np = _np()
    from scipy.optimize import minimize_scalar
    from scipy.stats import norm
    y = np.asarray(y)
    sgn = np.where(y == 1, 1.0, -1.0)
    pi = float(np.mean(y == 1))
    best = (max(pi, 1.0 - pi), None, 0)
    lo = float(np.min(m - 8.0 * sd)); hi = float(np.max(m + 8.0 * sd))
    if not hi > lo:
        return best
    ts = np.linspace(lo, hi, n_grid)
    acc_pos = norm.cdf(sgn[:, None] * (m[:, None] - ts[None, :]) / sd[:, None]).mean(axis=0)

    def A(t):
        return float(norm.cdf(sgn * (m - t) / sd).mean())
    step = ts[1] - ts[0]
    for orient, vals in ((1, acc_pos), (-1, 1.0 - acc_pos)):
        for j in np.argsort(vals)[::-1][:n_refine]:
            cand = (float(vals[j]), float(ts[j]), orient)
            if cand[0] > best[0]:
                best = cand
            a_, b_ = ts[j] - step, ts[j] + step
            r = minimize_scalar(lambda t: -(A(t) if orient == 1 else 1.0 - A(t)), bounds=(a_, b_), method="bounded",
                                options={"xatol": 1e-10 * max(1.0, abs(hi - lo))})
            val = -float(r.fun)
            if val > best[0]:
                best = (val, float(r.x), orient)
    return best


def node_exact_accuracy(lam, U, f, y, sigma2, Ls, n_grid: int = 401, n_refine: int = 3):
    """Theorem B: exact noise-expected accuracy of the best fixed affine 1-D readout on P Â^L x.

    For x = f + sigma g, every coordinate of w_L := P Â^L x is Gaussian with mean m_i = (P Â^L f)_i and
    variance v_i = sigma^2 ||(P Â^L)_i||^2 (exact, no Gaussian-mixture approximation). For a fixed
    threshold t and orientation s in {+1,-1}, E[acc] = mean_i Phi(s * sgn_i * (m_i - t) / sqrt(v_i)) with
    sgn_i = +1 for y_i=1 and -1 otherwise. Returns, for each L, the max over (t, s) including constant
    classifiers (oracle readout; see best_fixed_readout).
    """
    np = _np()
    n = len(y)
    U2 = U * U
    c = U.T @ np.ones(n)                       # U^T 1
    Utf = U.T @ np.asarray(f, dtype=np.float64)
    out = []
    for L in Ls:
        m, v = _node_moments(lam, U, U2, c, Utf, sigma2, L)
        out.append(best_fixed_readout(m, np.sqrt(v), y, n_grid=n_grid, n_refine=n_refine)[0])
    return np.array(out)


def logistic_newton(Xtr, ytr, l2: float = 1e-3, iters: int = 30):
    """Binary logistic regression with intercept by Newton's method (small p). Returns weights."""
    np = _np()
    m, p = Xtr.shape
    Xb = np.hstack([Xtr, np.ones((m, 1))])
    w = np.zeros(p + 1)
    reg = l2 * m * np.eye(p + 1); reg[-1, -1] = 0.0
    for _ in range(iters):
        z = np.clip(Xb @ w, -35, 35)
        pr = 1 / (1 + np.exp(-z))
        g = Xb.T @ (pr - ytr) + reg @ w
        H = (Xb * (pr * (1 - pr))[:, None]).T @ Xb + reg + 1e-10 * np.eye(p + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return w


def logistic_accuracy(Xtr, ytr, Xte, yte, l2: float = 1e-3) -> float:
    np = _np()
    mu = Xtr.mean(axis=0); sd = Xtr.std(axis=0); sd = np.where(sd > 1e-300, sd, 1.0)
    w = logistic_newton((Xtr - mu) / sd, ytr, l2=l2)
    Xb = np.hstack([(Xte - mu) / sd, np.ones((Xte.shape[0], 1))])
    return float(np.mean(((Xb @ w) > 0).astype(int) == yte))
