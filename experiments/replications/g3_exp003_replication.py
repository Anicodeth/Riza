"""Reviewer g3 (round 1): independent re-execution of the EXP-003 GCN Cora result on fresh seeds.

Run from the repository root:

    python -m experiments.replications.g3_exp003_replication

This is a re-execution of the authors' code (experiments/gnn) by a reviewer who did not write it,
on seeds the authors never used (1000-1019 for GCN, 1000-1004 for the GAT slice). It is not an
independent re-implementation, so it can detect seed luck, cherry-picking and record tampering, but
not a shared implementation bug.

Pre-declared criteria (fixed before the first run, in this file's committed version):
  C1 (GCN Cora, 20 fresh seeds): the 95% percentile bootstrap CI of
     mean(fresh) - mean(reported 100 seeds in EXP-003-34e478592cff9c4c) contains 0.
  C2 (GCN Cora): |mean(fresh) - 81.5 (Kipf & Welling Table 2)| <= 0.5 percentage points.
  C3 (exact re-execution): seeds 0, 1, 2 of GCN Cora reproduce the recorded per-seed test
     accuracies of the reported artifact to within 1e-6 (same code, same seeds).
  D1 (GAT Cora, 5 fresh seeds, descriptive only, underpowered): mean within 2 published sd of
     83.0 (i.e. in [81.6, 84.4]).

Revision 2 (PR #48 thread PRRT_kwDOWVg31s7FHO-Q): per skills/statistical-analysis step 3, every
summary now also carries a two-sided 95% Student t-interval of the mean (t_{n-1}, sd/sqrt(n)) next
to the percentile bootstrap. With n = 5 GAT seeds the bootstrap has at most 126 distinct means and
is too narrow, so the t-interval is the one to quote for GAT. Criteria C1-C3 and D1 are unchanged
and are evaluated exactly as before. This revision's record supersedes
EXP-003-replication-g3-cb163891e2832212.json (same code path and seeds, no t-intervals); that record
is kept unchanged, as the registry is append-only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.gnn import train as T
from experiments.gnn.data import load
from experiments.gnn.metrics import bootstrap_diff_ci, summarize
from lab.io import ROOT
from lab.registry import Dataset, Registry

REPORTED = Path("experiments/runs/2026-12-16/EXP-003-34e478592cff9c4c.json")
REPORTED_SHA = "34e478592cff9c4c12bd3eb6f0a3e3c67d45088ae3b38a52bab2799aa6a94d52"
GCN_SEEDS = list(range(1000, 1020))
GAT_SEEDS = list(range(1000, 1005))
RERUN_SEEDS = [0, 1, 2]
SUPERSEDES = {"path": "experiments/runs/2026-12-16/EXP-003-replication-g3-cb163891e2832212.json",
              "sha256": "cb163891e2832212787c296218ce60f3bc771f63d4a9049b97a00259c5ae9342",
              "reason": "adds Student t-intervals (skills/statistical-analysis step 3); PR #48"}


def with_t(values: list[float]) -> dict:
    """summarize() plus a two-sided 95% Student t-interval of the mean."""
    from scipy import stats
    s = summarize(values)
    half = float(stats.t.ppf(0.975, s["n"] - 1) * s["sd"] / np.sqrt(s["n"]))
    return {**s, "t_ci95_low": s["mean"] - half, "t_ci95_high": s["mean"] + half}


def main() -> Path:
    torch.set_num_threads(2)
    import hashlib
    raw = (ROOT / REPORTED).read_bytes()
    if hashlib.sha256(raw).hexdigest() != REPORTED_SHA:
        raise SystemExit("reported artifact does not match its sha256")
    reported = json.loads(raw)
    rep_gcn = {r["seed"]: r for r in reported["result"]["runs"]
               if r["model"] == "gcn" and r["dataset"] == "cora"}
    g = load("cora")
    refs = [Dataset(f"cora/{f}", "planetoid@kimiyoung-master", h) for f, h in sorted(g.sha256.items())]
    registry = Registry(ROOT)
    with registry.run("EXP-003-replication-g3", hypothesis="R-002", title=
                      "Reviewer g3: fresh-seed re-execution of EXP-003 GCN Cora (+ GAT Cora slice)",
                      sources=["kipf2017", "velickovic2018"],
                      config={"gcn": T.config_dict(T.GCNConfig()), "gat": T.config_dict(T.GATConfig()),
                              "gcn_seeds": GCN_SEEDS, "gat_seeds": GAT_SEEDS, "rerun_seeds": RERUN_SEEDS,
                              "torch_threads": 2, "reported_artifact": {"path": REPORTED.as_posix(),
                                                                         "sha256": REPORTED_SHA},
                              "criteria": __doc__, "supersedes": SUPERSEDES},
                      seeds=GCN_SEEDS, datasets=refs, packages=["torch", "numpy", "scipy"]) as run:
        t0 = time.perf_counter()
        rerun = [T.train_kipf_gcn(g, s) for s in RERUN_SEEDS]
        exact = [{"seed": r["seed"], "ours": r["test_acc"], "recorded": rep_gcn[r["seed"]]["test_acc"],
                  "epochs_ours": r["epochs"], "epochs_recorded": rep_gcn[r["seed"]]["epochs"],
                  "match": abs(r["test_acc"] - rep_gcn[r["seed"]]["test_acc"]) <= 1e-6}
                 for r in rerun]
        gcn = [T.train_kipf_gcn(g, s) for s in GCN_SEEDS]
        for r in gcn:
            run.log_metric("test_acc", r["test_acc"], seed=r["seed"], split="test", model="gcn", dataset="cora")
        fresh = [100 * r["test_acc"] for r in gcn]
        rep = [100 * rep_gcn[s]["test_acc"] for s in sorted(rep_gcn)]
        s_fresh, s_rep = with_t(fresh), with_t(rep)
        d_lo, d_hi = bootstrap_diff_ci(fresh, rep)
        run.set_uncertainty("gcn/cora/test_acc_pct", **{k: s_fresh[k] for k in ("n", "mean", "sd", "ci95_low", "ci95_high",
                                                                     "t_ci95_low", "t_ci95_high")},
                            method="percentile bootstrap of the mean over seeds, 10000 resamples; Student t")
        gcn_seconds = time.perf_counter() - t0
        gat = []
        for s in GAT_SEEDS:
            r = T.train_paper_gat(g, s)
            gat.append(r)
            run.log_metric("test_acc", r["test_acc"], seed=s, split="test", model="gat", dataset="cora")
        gat_acc = [100 * r["test_acc"] for r in gat]
        s_gat = with_t(gat_acc)
        run.set_uncertainty("gat/cora/test_acc_pct", **{k: s_gat[k] for k in ("n", "mean", "sd", "ci95_low", "ci95_high",
                                                                              "t_ci95_low", "t_ci95_high")},
                            method="percentile bootstrap (10000 resamples; n=5, too narrow) and Student t (quote this)")
        verdicts = {
            "C1_diff_ci_contains_0": bool(d_lo <= 0 <= d_hi),
            "C2_within_0.5pp_of_81.5": bool(abs(s_fresh["mean"] - 81.5) <= 0.5),
            "C3_exact_rerun": bool(all(e["match"] for e in exact)),
            "D1_gat_within_2sd_of_83.0": bool(81.6 <= s_gat["mean"] <= 84.4),
        }
        run.attach_result({"gcn_cora_fresh": s_fresh, "gcn_cora_reported_recomputed": s_rep,
                           "diff_fresh_minus_reported": {"mean": s_fresh["mean"] - s_rep["mean"],
                                                         "ci95": [d_lo, d_hi]},
                           "exact_rerun": exact, "gat_cora_fresh": s_gat, "verdicts": verdicts, "supersedes": SUPERSEDES,
                           "gcn_runs": gcn, "gat_runs": gat, "rerun_runs": rerun,
                           "gcn_seconds": gcn_seconds, "total_seconds": time.perf_counter() - t0})
        run.add_limitation("Re-execution of the authors' code on fresh seeds, not an independent "
                           "re-implementation; GAT slice is 5 seeds and only descriptive.")
    print(json.dumps({"path": str(run.path), "sha256": run.sha256, "gcn": s_fresh, "reported": s_rep,
                      "diff_ci": [d_lo, d_hi], "gat": s_gat, "exact": exact, "verdicts": verdicts}, indent=1))
    return run.path


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
