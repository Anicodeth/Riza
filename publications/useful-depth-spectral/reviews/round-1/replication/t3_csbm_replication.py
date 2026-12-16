"""Reviewer t3 (round 1): independent replication slice of EXP-006 (CSBM part), run inside lab.registry.

1. Exact replay: the first 4 grid cells (n=500, dbar=6) from master seed 20261216, compared with the
   registered record experiments/runs/2026-12-16/EXP-006-98fa1d125915d00a.json.
2. Fresh seeds: master seeds 1, 2, 3 on cells (500,6,0.6,1), (500,20,0.6,1), (500,20,0.3,1),
   6 graphs x 6 feature draws, depths 0..32 (same protocol as EXP-006).

Usage (repository root):
    "E:/Work Projects/riza-venv/Scripts/python" publications/useful-depth-spectral/reviews/round-1/replication/t3_csbm_replication.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")

ROOT = Path(__file__).resolve().parents[5]
NUM = ROOT / "mathematical-proofs" / "useful-depth" / "numerical"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(NUM))

import numpy as np  # noqa: E402
import exp006 as E  # noqa: E402
from lab import registry  # noqa: E402

RECORD = "experiments/runs/2026-12-16/EXP-006-98fa1d125915d00a.json"
RECORD_SHA = "98fa1d125915d00ac1f16081cc4a46893a1a5dcce81c076d3adb1e0268a06daa"
LS = list(range(33))
G = R = 6
REPLAY = [(500, 6, 0.3, 0.5), (500, 6, 0.3, 1.0), (500, 6, 0.3, 2.0), (500, 6, 0.6, 0.5)]
FRESH_SEEDS = [1, 2, 3]
FRESH_CELLS = [(500, 6, 0.6, 1.0), (500, 20, 0.6, 1.0), (500, 20, 0.3, 1.0)]


def lf_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def summary(c):
    return {"n": c["n"], "dbar": c["dbar"], "gamma": c["gamma"], "s": c["feature_snr_s"],
            "Lstar_empirical": c["Lstar_empirical"], "one_se_set": c["Lstar_empirical_one_se_set"],
            "Lstar_predicted": c["Lstar_predicted"], "hit_within_one_se": c["Lstar_hit_within_one_se"],
            "node_exact_hit": bool(c["Lstar_hit_within_one_se"]["node_exact_accuracy"]),
            "mae_acc_node_exact": c["agreement"]["mae_acc_node_exact"],
            "components_per_graph": c["components_per_graph"]}


def main():
    raw = (ROOT / RECORD).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == RECORD_SHA, "reference record hash mismatch"
    ref = json.loads(raw)["result"]["csbm"]["cells"]
    config = {"protocol": "EXP-006 csbm_cell, G=6 graphs x R=6 feature draws, L=0..32, train fraction 0.5",
              "replay_master_seed": 20261216, "replay_cells": REPLAY, "fresh_master_seeds": FRESH_SEEDS,
              "fresh_cells": FRESH_CELLS, "reference_record": RECORD, "reference_record_sha256": RECORD_SHA,
              "blas_threads": 2,
              "code_sha256_lf": {"exp006.py": lf_sha(NUM / "exp006.py"), "usefuldepth.py": lf_sha(NUM / "usefuldepth.py"),
                                 "t3_csbm_replication.py": lf_sha(Path(__file__))}}
    with registry.run("EXP-006-replication-t3", hypothesis="EXP-006 independent replication (review round 1, t3)",
                      sources=[], config=config, seeds=[20261216] + FRESH_SEEDS, packages=["numpy", "scipy"],
                      title="Reviewer t3: exact replay and fresh-seed replication of EXP-006 CSBM cells") as run:
        replay = []
        rng = np.random.default_rng(20261216)
        for k, (n, d, g, s) in enumerate(REPLAY):
            c = E.csbm_cell(n, d, g, s, G, R, LS, rng, label="grid")
            r = ref[k]
            row = summary(c)
            row.update({
                "reference_Lstar_empirical": r["Lstar_empirical"],
                "one_se_set_identical": c["Lstar_empirical_one_se_set"] == r["Lstar_empirical_one_se_set"],
                "predictions_identical": c["Lstar_predicted"] == r["Lstar_predicted"],
                "max_abs_diff_acc_observed_mean": float(np.max(np.abs(np.array(c["acc_observed_mean"]) - np.array(r["acc_observed_mean"])))),
                "max_abs_diff_acc_pred_node_exact": float(np.max(np.abs(np.array(c["acc_pred_node_exact"]) - np.array(r["acc_pred_node_exact"])))),
                "max_abs_diff_J_theorem_mean": float(np.max(np.abs(np.array(c["J_theorem_mean"]) - np.array(r["J_theorem_mean"])))),
            })
            replay.append(row)
            cell = f"n{n}_d{d}_g{g}_s{s}"
            run.log_metric("replay_max_abs_diff_acc_observed", row["max_abs_diff_acc_observed_mean"], seed=20261216, cell=cell)
            run.log_metric("replay_Lstar_empirical", row["Lstar_empirical"], seed=20261216, cell=cell)
            print("REPLAY", cell, row["Lstar_empirical"], row["one_se_set_identical"], row["predictions_identical"],
                  row["max_abs_diff_acc_observed_mean"], flush=True)
        fresh = []
        for seed in FRESH_SEEDS:
            rng2 = np.random.default_rng(seed)
            for (n, d, g, s) in FRESH_CELLS:
                c = E.csbm_cell(n, d, g, s, G, R, LS, rng2, label="fresh")
                row = summary(c); row["master_seed"] = seed
                fresh.append(row)
                cell = f"n{n}_d{d}_g{g}_s{s}"
                run.log_metric("fresh_Lstar_empirical", row["Lstar_empirical"], seed=seed, cell=cell)
                run.log_metric("fresh_node_exact_hit", int(row["node_exact_hit"]), seed=seed, cell=cell)
                print("FRESH", seed, cell, row["Lstar_empirical"], row["one_se_set"], row["Lstar_predicted"], row["node_exact_hit"], flush=True)
        hits = sum(r["node_exact_hit"] for r in fresh)
        run.set_uncertainty("fresh_node_exact_hit", hits=hits, runs=len(fresh),
                            method="count of fresh-seed runs whose node-exact best depth lies in the cluster-by-graph one-SE set")
        run.add_limitation("Small slice: 4 replayed cells and 3 cells x 3 fresh master seeds; n=500 only.")
        run.add_limitation("Uses the repository's exp006.csbm_cell, so it replicates the computation, not an independent re-implementation of the protocol.")
        run.attach_result({"replay": replay, "fresh": fresh,
                           "replay_all_identical": all(r["one_se_set_identical"] and r["predictions_identical"] and r["max_abs_diff_acc_observed_mean"] == 0.0 for r in replay),
                           "fresh_node_exact_hits": hits, "fresh_runs": len(fresh)})
    print("wrote", run.path, run.sha256, run.record["status"])


if __name__ == "__main__":
    main()
