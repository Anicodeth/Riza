"""EXP-006: useful depth of linear SGC-style propagation (CSBM Monte Carlo + Planetoid).

Usage (from the worktree root):
    "E:/Work Projects/riza-venv/Scripts/python" mathematical-proofs/useful-depth/numerical/exp006.py         --planetoid data-cache/planetoid
    add --quick --registry-root <staging dir> for a smoke run (not an evidence artifact).

The whole experiment runs inside lab.registry (AGENTS.md "Recording experiments"): the record
experiments/runs/<day>/EXP-006-<sha256[:16]>.json and its line in experiments/registry.jsonl are
written even if the run fails. Linear/analytic regime only; nonlinear GCN/GAT depth sweeps belong
to EXP-005.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.csgraph as csgraph  # noqa: E402
from scipy.sparse.linalg import eigsh  # noqa: E402
from scipy.stats import chi2, norm  # noqa: E402

import usefuldepth as ud  # noqa: E402

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def floor_terms(Ahat_unused, A, self_loops=True):
    """Non-decaying part of N_2L and its degrees of freedom (see ud.degree_floor)."""
    return ud.degree_floor(A, self_loops=self_loops)


def refined_accuracy(M, D_struct, N_bulk, N_floor, K, S2, nq=101):
    """Balanced-class accuracy E[Phi(sqrt(J))] with the floor noise ~ N_floor * chi2_K / K.

    Gaussian-equivalent ingredients; the floor term carries only K degrees of freedom so its
    across-node variance is itself random (THEORY.md Remark 4.3).
    """
    qs = (np.arange(nq) + 0.5) / nq
    w = chi2.ppf(qs, K) / K
    out = np.zeros(len(M))
    for i in range(len(M)):
        den = D_struct[i] + (N_bulk[i] + N_floor * w) / S2
        J = np.where(den > 0, M[i] ** 2 / np.maximum(den, 1e-300), np.inf)
        out[i] = float(np.mean(norm.cdf(np.sqrt(J))))
    return out


def one_se_set(mean, se):
    i = int(np.argmax(mean))
    return [int(k) for k in np.where(mean >= mean[i] - se[i])[0]], i


def graph_bootstrap_mae(obs_by_graph, pred_by_graph, rng, B=2000):
    """95% CI for MAE = mean_L |mean_g obs - mean_g pred|, resampling graphs (clusters).

    Same estimand as the reported point estimate: each replicate recomputes both mean curves
    over the resampled graphs and then the mean absolute difference.
    """
    G = obs_by_graph.shape[0]
    idx = rng.integers(0, G, size=(B, G))
    reps = np.array([np.mean(np.abs(obs_by_graph[r].mean(axis=0) - pred_by_graph[r].mean(axis=0))) for r in idx])
    return [float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))]


# ---------------------------------------------------------------------------
# Part (a): CSBM Monte Carlo
# ---------------------------------------------------------------------------


def csbm_cell(n, dbar, gamma, s, G, R, Ls, rng, self_loops=True, centered=True, label=""):
    S2 = 0.25 * s * s            # balanced classes: pi(1-pi) mu^2/sigma^2 with mu=s, sigma=1
    Lmax = max(Ls)
    J_thm, acc_obs, Jratio_means_parts, Jmean_ratios, acc_gauss, acc_ref, J_gap = [], [], [], [], [], [], []
    acc_node = []
    lam2s, conn = [], []
    for g in range(G):
        A, y, p, q = ud.sample_csbm(n, dbar, gamma, rng)
        Ah = ud.normalized_adjacency(A, self_loops=self_loops)
        lam_all, U_all = np.linalg.eigh(Ah.toarray())
        tr = {"tr2L_over_n": np.array([np.sum(lam_all ** (2 * L)) / n for L in Ls]),
              "one_term": ud.trace_powers(Ah, Ls, mode="eig")["one_term"]}
        f = s * (y - 0.5) if centered else s * y.astype(float)
        if centered:
            cur = ud.exact_J_curve(Ah, y, S2, Ls, traces=tr)
            Jc = cur["J"]
            D_struct = cur["M2"] - cur["M"] ** 2 - cur["G"] ** 2
            M = cur["M"]; N2L = cur["N2L"]
        else:
            cur = ud.general_J_curve(Ah, y, f, 1.0, Ls, traces=tr)
            Jc = cur["J"]
            # express in master-formula units for the refined predictor
            var_y = cur["var_y"]
            M = cur["C"] / (var_y * s)
            D_struct = cur["V_signal"] / (var_y * s * s) - M ** 2
            N2L = tr["tr2L_over_n"] - tr["one_term"]
        if self_loops:
            Nf, K = floor_terms(Ah, A)
        else:
            Nf, K = 0.0, 1
        N_bulk = np.maximum(N2L - Nf, 0.0)
        J_thm.append(Jc)
        acc_gauss.append(norm.cdf(np.sqrt(np.clip(Jc, 0, None))))
        acc_ref.append(refined_accuracy(M, D_struct, N_bulk, Nf, K, S2))
        acc_node.append(ud.node_exact_accuracy(lam_all, U_all, f, y, 1.0, Ls))
        # gap-only predictor: label assumed to be the 2nd eigenvector (rho = delta_{lambda_2})
        lam_sorted = np.sort(lam_all)[::-1]
        lam2 = float(lam_sorted[1]); lam2s.append(lam2)
        J_gap.append(np.array([S2 * lam2 ** (2 * L) / N2L[i] for i, L in enumerate(Ls)]))
        conn.append(K)
        # Monte Carlo over features
        X = f[:, None] + rng.standard_normal((n, R))
        Z = X.copy()
        cov_sum = np.zeros(len(Ls)); var_sum = np.zeros(len(Ls))
        accs = np.zeros((len(Ls), R)); jr = np.zeros((len(Ls), R))
        want = {L: i for i, L in enumerate(Ls)}
        yc = y - y.mean(); var_y = float(yc @ yc) / n
        for L in range(Lmax + 1):
            if L in want:
                i = want[L]
                Zc = Z - Z.mean(axis=0)
                cov = (yc @ Zc) / n
                var = np.sum(Zc * Zc, axis=0) / n
                cov_sum[i] = cov.mean(); var_sum[i] = var.mean()
                jr[i] = cov ** 2 / (var_y * var - cov ** 2)
                for r in range(R):
                    perm = rng.permutation(n); trn, te = perm[: n // 2], perm[n // 2:]
                    z = Z[:, r]
                    accs[i, r] = ud.logistic_accuracy(z[trn, None], y[trn], z[te, None], y[te])
            if L < Lmax:
                Z = Ah @ Z
        Jratio_means_parts.append(cov_sum ** 2 / (var_y * var_sum - cov_sum ** 2))
        Jmean_ratios.append(jr.mean(axis=1))
        acc_obs.append(accs)
    J_thm = np.array(J_thm); acc_gauss = np.array(acc_gauss); acc_ref = np.array(acc_ref)
    acc_node = np.array(acc_node)
    Jrm = np.array(Jratio_means_parts); Jmr = np.array(Jmean_ratios)
    acc_all = np.concatenate([a.T for a in acc_obs], axis=0)     # (G*R, |Ls|)
    # Feature draws on the same graph are not independent: cluster by graph. The SE is computed
    # from the G graph-level mean curves (each the average of its R feature draws).
    graph_means = np.array([a.mean(axis=1) for a in acc_obs])     # (G, |Ls|)
    mean_acc = graph_means.mean(axis=0)
    se_acc = (graph_means.std(axis=0, ddof=1) / math.sqrt(G)) if G > 1 else np.zeros(len(Ls))
    se_naive = acc_all.std(axis=0, ddof=1) / math.sqrt(acc_all.shape[0]) if acc_all.shape[0] > 1 else np.zeros(len(Ls))
    one_se, i_emp = one_se_set(mean_acc, se_acc)
    mf = ud.mean_field_J(n, dbar, gamma, S2, Ls) if self_loops else None
    pred = {
        "exact_J": int(Ls[int(np.argmax(J_thm.mean(axis=0)))]),
        "refined_accuracy": int(Ls[int(np.argmax(acc_ref.mean(axis=0)))]),
        "node_exact_accuracy": int(Ls[int(np.argmax(acc_node.mean(axis=0)))]),
        "gap_only": int(Ls[int(np.argmax(np.mean(J_gap, axis=0)))]),
    }
    if mf is not None:
        pred["mean_field"] = int(Ls[int(np.argmax(mf["J"]))])
        r_edge = mf["R_edge"]
        cf = ud.closed_form_Lstar(n, mf["kappa"], abs(mf["lam_s"]), min(r_edge, 0.999), mf["eps"], S2) \
            if mf["eps"] < 1 else 0.0
        pred["closed_form"] = cf if math.isinf(cf) else int(round(cf))
    hits = {k: (v in [Ls[j] for j in one_se]) for k, v in pred.items() if not (isinstance(v, float) and math.isinf(v))}
    exact_hits = {k: (v == Ls[i_emp]) for k, v in pred.items() if not (isinstance(v, float) and math.isinf(v))}
    # agreement statistics
    rel_rm = np.abs(Jrm.mean(axis=0) - J_thm.mean(axis=0)) / np.maximum(J_thm.mean(axis=0), 1e-12)
    rel_mr = np.abs(Jmr.mean(axis=0) - J_thm.mean(axis=0)) / np.maximum(J_thm.mean(axis=0), 1e-12)
    mae_gauss = float(np.mean(np.abs(acc_gauss.mean(axis=0) - mean_acc)))
    mae_ref = float(np.mean(np.abs(acc_ref.mean(axis=0) - mean_acc)))
    mae_node = float(np.mean(np.abs(acc_node.mean(axis=0) - mean_acc)))
    small = [i for i, L in enumerate(Ls) if L <= 8]
    # Keep the main RNG stream identical to the superseded EXP-006 run (cd8f0766...), which drew two
    # 1000 x (G*R) bootstrap index arrays here, so the re-run sees the same graphs and features and
    # differs only in the SE / CI method. Bootstraps now use the separate `brng` below.
    for _ in range(2):
        rng.integers(0, acc_all.shape[0], size=(1000, acc_all.shape[0]))
    R2t = J_thm.mean(axis=0) / (1 + J_thm.mean(axis=0)); R2m = Jrm.mean(axis=0) / (1 + Jrm.mean(axis=0))
    brng = np.random.default_rng([n, dbar, int(1000 * gamma) % 100000, int(100 * s), G, R, 7])
    return {
        "label": label, "n": n, "dbar": dbar, "gamma": gamma, "feature_snr_s": s, "S2": S2,
        "self_loops": self_loops, "centered_features": centered, "graphs": G, "feature_draws": R,
        "components_per_graph": conn, "lambda2_per_graph": lam2s,
        "L_grid": list(Ls),
        "J_theorem_mean": J_thm.mean(axis=0).tolist(),
        "J_mc_ratio_of_means": Jrm.mean(axis=0).tolist(),
        "J_mc_mean_of_ratios": Jmr.mean(axis=0).tolist(),
        "acc_observed_mean": mean_acc.tolist(), "acc_observed_se": se_acc.tolist(),
        "acc_observed_se_method": "cluster-by-graph: sd of G graph-level mean curves / sqrt(G)",
        "acc_observed_se_naive_iid": se_naive.tolist(),
        "acc_observed_by_graph": graph_means.tolist(),
        "acc_pred_gaussian": acc_gauss.mean(axis=0).tolist(),
        "acc_pred_refined": acc_ref.mean(axis=0).tolist(),
        "acc_pred_node_exact": acc_node.mean(axis=0).tolist(),
        "J_mean_field": None if mf is None else mf["J"].tolist(),
        "mean_field_inputs": None if mf is None else {k: mf[k] for k in ("lam_s", "eps", "kappa", "R_edge")},
        "Lstar_empirical": int(Ls[i_emp]), "Lstar_empirical_one_se_set": [int(Ls[j]) for j in one_se],
        "Lstar_predicted": pred, "Lstar_hit_within_one_se": hits, "Lstar_exact_match": exact_hits,
        "agreement": {
            "max_rel_err_theorem_vs_mc_ratio_of_means_all_L": float(rel_rm.max()),
            "max_rel_err_theorem_vs_mc_ratio_of_means_L_le_8": float(rel_rm[small].max()),
            "max_rel_err_theorem_vs_mc_mean_of_ratios_L_le_8": float(rel_mr[small].max()),
            "max_rel_err_theorem_vs_mc_mean_of_ratios_all_L": float(rel_mr.max()),
            "max_abs_R2_diff_theorem_vs_mc_ratio_of_means_L_le_8": float(np.max(np.abs(R2t - R2m)[small])),
            "max_abs_R2_diff_theorem_vs_mc_ratio_of_means_all_L": float(np.max(np.abs(R2t - R2m))),
            "mae_acc_gaussian_equiv": mae_gauss,
            "mae_acc_gaussian_equiv_ci95_graph_bootstrap": graph_bootstrap_mae(graph_means, acc_gauss, brng),
            "mae_acc_refined": mae_ref,
            "mae_acc_refined_ci95_graph_bootstrap": graph_bootstrap_mae(graph_means, acc_ref, brng),
            "mae_acc_node_exact": mae_node,
            "mae_acc_node_exact_ci95_graph_bootstrap": graph_bootstrap_mae(graph_means, acc_node, brng),
            "mae_estimand": "mean over L of |mean-over-graphs observed accuracy - mean-over-graphs prediction|",
        },
    }


def run_csbm(rng, quick=False):
    Ls = list(range(0, 33)) if not quick else [0, 1, 2, 3, 4, 6, 8]
    G, R = (6, 6) if not quick else (1, 2)
    ns = [500, 2000] if not quick else [300]
    dbars = [6, 20] if not quick else [8]
    gammas = [0.3, 0.6] if not quick else [0.6]
    snrs = [0.5, 1.0, 2.0] if not quick else [1.0]
    cells = []
    for n in ns:
        for dbar in dbars:
            for gamma in gammas:
                for s in snrs:
                    t = time.time()
                    cells.append(csbm_cell(n, dbar, gamma, s, G, R, Ls, rng, label="grid"))
                    cells[-1]["seconds"] = round(time.time() - t, 2)
                    print(f"[csbm] n={n} d={dbar} g={gamma} s={s} L*emp={cells[-1]['Lstar_empirical']} "
                          f"pred={cells[-1]['Lstar_predicted']} {cells[-1]['seconds']}s", flush=True)
    counter = []
    if not quick:
        specs = [
            dict(label="heterophily_gamma_-0.6", n=2000, dbar=20, gamma=-0.6, s=1.0),
            dict(label="disconnected_q0", n=2000, dbar=10, gamma=1.0, s=1.0),
            dict(label="bipartite_no_selfloops", n=2000, dbar=10, gamma=-1.0, s=1.0, self_loops=False),
            dict(label="uncentered_features", n=2000, dbar=6, gamma=0.6, s=1.0, centered=False),
        ]
        for sp_ in specs:
            t = time.time()
            c = csbm_cell(sp_["n"], sp_["dbar"], sp_["gamma"], sp_["s"], G, R, Ls, rng,
                          self_loops=sp_.get("self_loops", True), centered=sp_.get("centered", True),
                          label=sp_["label"])
            c["seconds"] = round(time.time() - t, 2)
            counter.append(c)
            print(f"[counter] {sp_['label']} L*emp={c['Lstar_empirical']} pred={c['Lstar_predicted']}", flush=True)
    return {"L_grid": Ls, "graphs_per_cell": G, "feature_draws_per_graph": R, "cells": cells,
            "counterexample_cells": counter}


# ---------------------------------------------------------------------------
# Part (b): Planetoid, linear SGC
# ---------------------------------------------------------------------------


def row_normalize(X):
    rs = np.asarray(X.sum(axis=1)).ravel()
    rs[rs == 0] = 1.0
    return sp.diags(1.0 / rs) @ X


def fit_multinomial(Xtr, ytr, Xev_list, C, wd, torch):
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    W = torch.zeros((Xtr.shape[1], C), dtype=torch.float32, requires_grad=True)
    b = torch.zeros(C, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=150, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ W + b, yt) + wd * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return [(torch.tensor(Xe, dtype=torch.float32) @ W + b).argmax(1).numpy() for Xe in Xev_list]


def planetoid_predictors(Ah, A, X, y, Ls, rng):
    """Per-class one-vs-rest theory curves; aggregated as prior-weighted mean of R^2 = J/(1+J)."""
    n = Ah.shape[0]
    lab = y >= 0
    classes = sorted(set(y[lab].tolist()))
    tr = ud.trace_powers(Ah, Ls, mode="auto", probes=64, seed=1)
    N2L = tr["tr2L_over_n"] - tr["one_term"]
    # gap: lambda_2 of the largest connected component
    ncomp, comp = csgraph.connected_components(A, directed=False)
    big = np.argmax(np.bincount(comp))
    idx = np.where(comp == big)[0]
    Asub = A[idx][:, idx]
    Ahs = ud.normalized_adjacency(Asub)
    vals = eigsh(Ahs, k=2, which="LA", return_eigenvectors=False, tol=1e-10)
    lam2 = float(np.sort(vals)[0])
    Xd = X.toarray() if sp.issparse(X) else X
    curves = {k: [] for k in ("white", "colored", "realized", "gap")}
    weights, per_class = [], []
    for c in classes:
        yc = ((y == c) & lab).astype(np.float64)
        pi = yc[lab].mean()
        w = Xd[(y == c)].mean(axis=0) - Xd[lab & (y != c)].mean(axis=0)
        x = Xd @ w
        m1 = x[y == c].mean(); m0 = x[lab & (y != c)].mean()
        fvec = np.where(y == c, m1, np.where(lab, m0, x[lab].mean()))
        e = x - fvec
        e[~lab] = 0.0
        sigma2 = float(np.mean(e[lab] ** 2))
        S2 = pi * (1 - pi) * (m1 - m0) ** 2 / sigma2
        white = ud.exact_J_curve(Ah, yc, S2, Ls, traces=tr)["J"]
        fcen = (m1 - m0) * (yc - yc.mean())
        colored = ud.general_J_curve(Ah, yc, fcen, None, Ls, residual=e)["J"]
        realized = ud.general_J_curve(Ah, yc, x, None, Ls, residual=np.zeros(n))["J"]
        gap = np.array([S2 * lam2 ** (2 * L) / N2L[i] for i, L in enumerate(Ls)])
        for k, v in (("white", white), ("colored", colored), ("realized", realized), ("gap", gap)):
            curves[k].append(v / (1 + v))
        weights.append(pi)
        M, M2, Gv = ud.label_moments(Ah, yc, Ls)
        per_class.append({"class": int(c), "pi": float(pi), "S2": float(S2),
                          "label_moment_M_L": M.tolist(), "structural_dispersion": (M2 - M ** 2 - Gv ** 2).tolist()})
    wts = np.array(weights) / np.sum(weights)
    agg = {k: (wts[:, None] * np.array(v)).sum(axis=0) for k, v in curves.items()}
    Nf, K = floor_terms(Ah, A)
    return agg, {"lambda2_lcc": lam2, "components": int(ncomp), "lcc_size": int(len(idx)),
                 "trace_mode": tr["mode"], "hutchinson_probes": tr["probes"], "N2L": N2L.tolist(),
                 "N_floor": Nf, "per_class": per_class}


def run_planetoid(root, rng, quick=False):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(0)
    import planetoid_loader as pl
    Ls = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64] if not quick else [0, 1, 2, 4]
    names = ["cora", "citeseer", "pubmed"] if not quick else ["cora"]
    seeds = [0, 1, 2, 3, 4] if not quick else [0]
    wds = [1e-5, 1e-4, 1e-3, 1e-2]
    out = {}
    for name in names:
        t0 = time.time()
        d = pl.load_planetoid(root, name)
        A, X, y = d["A"], row_normalize(d["X"]).tocsr(), d["y"]
        Ah = ud.normalized_adjacency(A)
        agg, info = planetoid_predictors(Ah, A, X, y, Ls, rng)
        C = int(y.max() + 1)
        lab = np.where(y >= 0)[0]
        splits = []
        for sd in seeds:
            r = np.random.default_rng(1000 + sd)
            tr_, va_, te_ = [], [], []
            for c in range(C):
                ids = r.permutation(lab[y[lab] == c])
                a, b = int(0.6 * len(ids)), int(0.8 * len(ids))
                tr_ += ids[:a].tolist(); va_ += ids[a:b].tolist(); te_ += ids[b:].tolist()
            splits.append(("random60_seed%d" % sd, np.array(tr_), np.array(va_), np.array(te_)))
        splits.append(("public", d["idx_train"], d["idx_val"], d["idx_test"][y[d["idx_test"]] >= 0]))
        acc = {s[0]: [] for s in splits}
        H = X.toarray()
        want = set(Ls)
        for L in range(max(Ls) + 1):
            if L in want:
                for (sname, tr_, va_, te_) in splits:
                    mu = H[tr_].mean(axis=0)
                    scale = math.sqrt(float(np.mean(np.sum((H[tr_] - mu) ** 2, axis=1)))) or 1.0
                    Hs = (H - mu) / scale
                    best = (-1.0, None)
                    for wd in wds:
                        pv, pt = fit_multinomial(Hs[tr_], y[tr_], [Hs[va_], Hs[te_]], C, wd, torch)
                        va_acc = float(np.mean(pv == y[va_]))
                        if va_acc > best[0]:
                            best = (va_acc, float(np.mean(pt == y[te_])), wd)
                    acc[sname].append({"L": L, "val": best[0], "test": best[1], "wd": best[2]})
                print(f"[planetoid] {name} L={L} rand-test={np.mean([acc[s][-1]['test'] for s in acc if s != 'public']):.4f} "
                      f"public={acc['public'][-1]['test']:.4f} t={time.time()-t0:.0f}s", flush=True)
            if L < max(Ls):
                H = Ah @ H
        rand = np.array([[a["test"] for a in acc[s]] for s in acc if s != "public"])
        mean_r = rand.mean(axis=0); se_r = rand.std(axis=0, ddof=1) / math.sqrt(rand.shape[0]) if rand.shape[0] > 1 else np.zeros(len(Ls))
        one_se, i_emp = one_se_set(mean_r, se_r)
        pub = np.array([a["test"] for a in acc["public"]])
        preds = {k: int(Ls[int(np.argmax(v))]) for k, v in agg.items()}
        from scipy.stats import spearmanr
        rho = {k: float(spearmanr(v, mean_r).correlation) for k, v in agg.items()}
        out[name] = {
            "n": int(A.shape[0]), "edges": int(A.nnz // 2), "features": int(X.shape[1]), "classes": C,
            "file_sha256": d["sha256"], "graph_info": info, "L_grid": Ls,
            "theory_curves_weighted_R2": {k: v.tolist() for k, v in agg.items()},
            "observed": acc, "observed_random60_mean": mean_r.tolist(), "observed_random60_se": se_r.tolist(),
            "Lstar_observed_random60": int(Ls[i_emp]), "Lstar_observed_one_se_set": [int(Ls[j]) for j in one_se],
            "Lstar_observed_public": int(Ls[int(np.argmax(pub))]),
            "Lstar_predicted": preds,
            "Lstar_hit_within_one_se": {k: v in [Ls[j] for j in one_se] for k, v in preds.items()},
            "spearman_curve_vs_observed_random60": rho,
            "seconds": round(time.time() - t0, 1),
        }
        print(f"[planetoid] {name} L*obs={out[name]['Lstar_observed_random60']} set={out[name]['Lstar_observed_one_se_set']} "
              f"public={out[name]['Lstar_observed_public']} pred={preds}", flush=True)
    return {"weight_decay_grid": wds, "split_seeds": seeds, "datasets": out}


# ---------------------------------------------------------------------------


def _lf_sha256(path: Path) -> str:
    """sha256 of the file with CRLF normalized to LF, so hashes match git blobs on every OS."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sanitize(obj):
    """Make the payload strict-JSON: non-finite floats become strings ('inf', '-inf', 'nan')."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else ("nan" if v != v else ("inf" if v > 0 else "-inf"))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def summarize_hits(csbm):
    cells = csbm["cells"]
    keys = sorted({k for c in cells for k in c["Lstar_hit_within_one_se"]})
    out = {}
    for k in keys:
        hs = [c["Lstar_hit_within_one_se"][k] for c in cells if k in c["Lstar_hit_within_one_se"]]
        ex = [c["Lstar_exact_match"][k] for c in cells if k in c["Lstar_exact_match"]]
        out[k] = {"hit_within_one_se": int(sum(hs)), "exact_match": int(sum(ex)), "cells": len(hs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry-root", default=str(HERE.parents[2]),
                    help="registry root (repository root by default; use a staging dir for --quick)")
    ap.add_argument("--planetoid", default="data-cache/planetoid")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-planetoid", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(HERE.parents[2]))
    from lab.registry import Dataset, Registry
    import torch
    seed = 20261216
    datasets = []
    pl_root = Path(args.planetoid)
    use_planetoid = not args.skip_planetoid and pl_root.exists()
    if use_planetoid:
        names = ["cora"] if args.quick else ["cora", "citeseer", "pubmed"]
        for nm in names:
            for suf in ("x", "y", "tx", "ty", "allx", "ally", "graph", "test.index"):
                f = pl_root / f"ind.{nm}.{suf}"
                datasets.append(Dataset.from_file(f, f"planetoid/{f.name}", "kimiyoung/planetoid@master"))
    config = {"master_seed": seed, "quick": bool(args.quick), "train_fraction_csbm": 0.5,
              "propagation": "symmetric normalized adjacency with self-loops (unless stated)",
              "planetoid_features": "row-normalized; per depth: centered on train mean and divided by train RMS row norm",
              "csbm_se": "cluster-by-graph (graph-level mean curves)",
              "mae_ci": "graph-level bootstrap of the reported mean-curve MAE",
              "experiment_code_sha256_lf": _lf_sha256(Path(__file__)),
              "core_code_sha256_lf": _lf_sha256(HERE / "usefuldepth.py")}
    reg = Registry(Path(args.registry_root))
    with reg.run("EXP-006", hypothesis="UD-H1/H2/H3 (mathematical-proofs/useful-depth/PROGRAM.md)",
                 sources=["oono2020", "kipf2017", "wu2019", "rusch2023"], config=config, seeds=[seed],
                 datasets=datasets, packages=["numpy", "scipy", "torch"],
                 title="Useful depth of linear SGC propagation: exact Fisher-ratio theory vs CSBM Monte Carlo and Planetoid") as run:
        torch.set_num_threads(2)
        rng = np.random.default_rng(seed)
        t0 = time.time()
        csbm = run_csbm(rng, quick=args.quick)
        plan = run_planetoid(args.planetoid, rng, quick=args.quick) if use_planetoid else None
        if not use_planetoid:
            run.note_failure("Planetoid part skipped (flag or missing data-cache)", kind="skipped")
        hits = summarize_hits(csbm)
        for k, v in hits.items():
            run.log_metric("csbm_Lstar_hit_within_one_se", v["hit_within_one_se"], predictor=k, cells=v["cells"])
            run.log_metric("csbm_Lstar_exact_match", v["exact_match"], predictor=k, cells=v["cells"])
        for c in csbm["cells"]:
            run.log_metric("csbm_mae_acc_node_exact", c["agreement"]["mae_acc_node_exact"],
                           cell=f"n{c['n']}_d{c['dbar']}_g{c['gamma']}_s{c['feature_snr_s']}")
        if plan:
            for nm, r in plan["datasets"].items():
                run.log_metric("planetoid_Lstar_observed", r["Lstar_observed_random60"], dataset=nm)
                for k, v in r["Lstar_predicted"].items():
                    run.log_metric("planetoid_Lstar_predicted", v, dataset=nm, predictor=k)
        run.set_uncertainty("csbm_accuracy", method="cluster-by-graph SE over graph-level mean curves; "
                            "one-SE sets use it", graphs_per_cell=csbm["graphs_per_cell"],
                            feature_draws_per_graph=csbm["feature_draws_per_graph"])
        run.set_uncertainty("csbm_mae", method="95% graph-level bootstrap (2000 reps) of mean-curve MAE")
        for lim in ("Linear propagation only; scalar oracle projection for the theory.",
                    "Planetoid predictors use all labels (oracle diagnostic, not a deployable predictor); 3 datasets.",
                    "Mean-field inputs rely on heuristic random-matrix approximations; CSBM grid is small (6 graphs/cell).",
                    "Planetoid one-SE sets use 5 random splits of one graph (splits share the graph)."):
            run.add_limitation(lim)
        result = {
            "falsification": ("Theorem A disagrees with the Monte Carlo ratio of means beyond MC error, or the "
                              "label-profile predictor misses the observed best SGC depth (outside the one-SE set) on "
                              "the majority of Planetoid datasets while the gap-only predictor does not."),
            "non_catalog_references": ["arXiv:2212.10701 (Wu, Chen, Wang, Jadbabaie, ICLR 2023)",
                                       "arXiv:2205.12156 (Keriven 2022)", "PMLR 269 (Dalle & Thiran 2024)",
                                       "arXiv:2405.13987 (Wang, Baranwal, Fountoulakis 2024)"],
            "csbm_hit_summary": hits, "csbm": csbm, "planetoid": plan,
            "wall_seconds": round(time.time() - t0, 1),
        }
        run.attach_result(sanitize(result))
    print("wrote", run.path, "status", run.record["status"])


if __name__ == "__main__":
    main()
