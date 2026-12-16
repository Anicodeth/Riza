"""Q-005 (issue #6): how does the spectral gap predict feature-variance loss under propagation?

Pre-registered protocol (fixed before running; recorded in the registry config):
  * Graph families, n ~ 400, self-loops, symmetric normalized adjacency Â (the GCN/SGC operator):
      cycle C_400; 20x20 torus grid; 20x20 open grid; random 3-regular and 10-regular graphs (expanders);
      Erdős–Rényi with mean degree 6 (irregular); Barabási–Albert with m = 3 (heavy-tailed degrees).
      Random families use seeds 0, 1, 2. Only the largest connected component is kept.
  * Quantity: relative feature-variance loss V_L = E Var_n(Â^L g) / E Var_n(g) for white noise g ~ N(0, I),
    L in {1, 2, 4, 8, 16, 32, 64}. Var_n is the across-node variance, i.e. centered, as an affine readout sees it.
  * Relations tested:
      R1 (lab, THEORY Prop. C): V_L = N_2L * n/(n-1), with N_2L = (1/n) sum_k lambda_k^{2L} (1 - c_k^2).
          Falsified if a 2000-draw Monte Carlo estimate differs by more than 4 MC standard errors in any family.
      R2 (folklore, Oono & Suzuki-style rate): V_L ~ lambda_*^{2L}, lambda_* = max nontrivial |lambda|.
          Evaluated by the absolute log10 error |log10 lambda_*^{2L} - log10 V_L|. Rejected for a family if
          the error exceeds 0.5 (a factor of about 3) at any L >= 8.
      R3 (lab, degree floor): as L grows, V_L -> kappa/(n-1) * n on irregular graphs (nonzero), and -> 0 on
          regular ones. Checked at L = 64 against the floor (1/n) sum_C (1 - c_C^2) * n/(n-1).
Run inside lab.registry as EXP-006.q005 (recorded even if it fails).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

import usefuldepth as ud  # noqa: E402

LS = [1, 2, 4, 8, 16, 32, 64]
DRAWS = 2000


def families():
    import networkx as nx
    out = [("cycle_400", 0, nx.cycle_graph(400)),
           ("torus_20x20", 0, nx.grid_2d_graph(20, 20, periodic=True)),
           ("grid_20x20", 0, nx.grid_2d_graph(20, 20, periodic=False))]
    for s in (0, 1, 2):
        out += [("random_3_regular", s, nx.random_regular_graph(3, 400, seed=s)),
                ("random_10_regular", s, nx.random_regular_graph(10, 400, seed=s)),
                ("erdos_renyi_d6", s, nx.gnp_random_graph(400, 6 / 399, seed=s)),
                ("barabasi_albert_m3", s, nx.barabasi_albert_graph(400, 3, seed=s))]
    return out


def lcc_adjacency(G):
    import networkx as nx
    H = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return sp.csr_matrix(nx.to_scipy_sparse_array(H, format="csr", dtype=float))


def analyse(name, seed, G, rng):
    A = lcc_adjacency(G)
    n = A.shape[0]
    Ah = ud.normalized_adjacency(A)
    lam, U = np.linalg.eigh(Ah.toarray())
    nontriv = np.sort(np.abs(lam))[::-1][1:]          # connected (LCC): exactly one lambda = 1
    lam_star = float(nontriv[0])
    floor, ncomp = ud.degree_floor(A)
    deg0 = np.asarray(A.sum(axis=1)).ravel()
    if np.ptp(deg0) == 0:                              # regular graph: the floor is exactly 0
        floor = 0.0
    N2L = ud.noise_moment_spectral(lam, U, LS, floor=floor)   # stable; lambda=1 part analytic
    V_exact = N2L * n / (n - 1)
    deg = np.asarray(A.sum(axis=1)).ravel() + 1
    kappa = 1 - np.mean(np.sqrt(deg)) ** 2 / np.mean(deg)
    # Monte Carlo
    G0 = rng.standard_normal((n, DRAWS))
    base = np.var(G0, axis=0)                          # Var_n (ddof 0) per draw
    Z = G0.copy(); mc, mc_se = [], []
    want = set(LS)
    for L in range(1, max(LS) + 1):
        Z = Ah @ Z
        if L in want:
            v = np.var(Z, axis=0)
            ratio_mean = v.mean() / base.mean()
            # delta-method SE of a ratio of means
            cov = np.cov(v, base)
            se = math.sqrt(max(0.0, (cov[0, 0] - 2 * ratio_mean * cov[0, 1] + ratio_mean ** 2 * cov[1, 1]) / DRAWS)) / base.mean()
            mc.append(float(ratio_mean)); mc_se.append(float(se))
    mc = np.array(mc); mc_se = np.array(mc_se)
    gap = np.array([lam_star ** (2 * L) for L in LS])
    log_err_gap = np.abs(np.log10(np.maximum(gap, 1e-300)) - np.log10(np.maximum(V_exact, 1e-300)))
    z = np.abs(mc - V_exact) / np.maximum(mc_se, 1e-300)
    return {
        "family": name, "seed": seed, "n_lcc": int(n), "edges": int(A.nnz // 2), "regular": bool(np.ptp(deg) == 0),
        "lambda_star": lam_star, "spectral_gap_1_minus_lambda2": float(1 - np.sort(lam)[::-1][1]),
        "kappa": float(kappa), "floor_Vinf": float(floor * n / (n - 1)),
        "L": LS, "V_exact_R1": V_exact.tolist(), "V_mc": mc.tolist(), "V_mc_se": mc_se.tolist(),
        "R1_max_abs_z": float(z.max()), "R1_falsified": bool(z.max() > 4),
        "V_gap_only_R2": gap.tolist(), "R2_abs_log10_error": log_err_gap.tolist(),
        "R2_rejected": bool(np.any(log_err_gap[[i for i, L in enumerate(LS) if L >= 8]] > 0.5)),
        "R3_V64_over_floor": float(V_exact[-1] / floor / (n / (n - 1))) if floor > 0 else None,
    }


def main():
    from lab.registry import Registry
    seed = 20261216
    cfg = {"protocol": "see module docstring (pre-registered)", "L": LS, "draws": DRAWS, "n_nominal": 400,
           "families": ["cycle_400", "torus_20x20", "grid_20x20", "random_3_regular", "random_10_regular",
                        "erdos_renyi_d6", "barabasi_albert_m3"], "random_family_seeds": [0, 1, 2],
           "code_sha256_lf": __import__("hashlib").sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    with Registry(ROOT).run("EXP-006.q005", hypothesis="Q-005 (issue #6): spectral gap vs feature-variance loss",
                            open_problems=["Q-005"], sources=["oono2020", "wu2019"], config=cfg, seeds=[seed],
                            packages=["numpy", "scipy", "networkx"],
                            title="Q-005: spectral gap vs exact spectral formula for feature-variance loss across graph families") as run:
        rng = np.random.default_rng(seed)
        rows = []
        for name, s, G in families():
            r = analyse(name, s, G, rng)
            rows.append(r)
            print(f"{name:20s} s={s} n={r['n_lcc']} lam*={r['lambda_star']:.4f} kappa={r['kappa']:.4f} "
                  f"R1 z={r['R1_max_abs_z']:.2f} R2 err@8/64={r['R2_abs_log10_error'][3]:.2f}/{r['R2_abs_log10_error'][-1]:.2f} "
                  f"rejected={r['R2_rejected']} V64/floor={r['R3_V64_over_floor']}", flush=True)
            run.log_metric("R1_max_abs_z", r["R1_max_abs_z"], family=name, seed_=s)
            run.log_metric("R2_max_log10_err_L_ge_8", max(r["R2_abs_log10_error"][3:]), family=name, seed_=s)
        if any(r["R1_falsified"] for r in rows):
            run.note_failure("R1 (exact spectral formula) disagreed with Monte Carlo beyond 4 SE in some family")
        run.set_uncertainty("V_mc", method="delta-method SE of a ratio of means over 2000 white-noise draws")
        run.add_limitation("Linear propagation of white noise only; n ~ 400; one operator (symmetric, self-loops).")
        summary = {}
        for r in rows:
            f = summary.setdefault(r["family"], {"R1_falsified": 0, "R2_rejected": 0, "graphs": 0, "regular": r["regular"]})
            f["graphs"] += 1; f["R1_falsified"] += int(r["R1_falsified"]); f["R2_rejected"] += int(r["R2_rejected"])
        run.attach_result({"per_graph": rows, "per_family": summary})
    print("wrote", run.path, run.record["status"])


if __name__ == "__main__":
    main()
