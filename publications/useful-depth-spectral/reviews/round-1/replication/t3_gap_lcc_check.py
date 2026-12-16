"""Reviewer t3 (round 1): does an LCC-based spectral-gap rule behave differently from EXP-006's whole-graph
gap rule on the mean-degree-6 CSBM cells? Exact replay (master seed 20261216) of the 6 grid cells with n=500,
dbar=6, capturing each sampled graph, inside lab.registry.

For each cell it reports the recorded gap-only depth, and two variants on the same graphs:
  * gap_lcc: lambda_2 of the largest connected component (as EXP-006 does on Planetoid), J = S2 lam2^{2L} / N_2L;
  * gap_connected_only: EXP-006's whole-graph rule averaged over the connected graphs only.
N_2L is computed exactly as in exp006.csbm_cell (tr(A^2L)/n - ||A^L 1||^2/n^2 from eigh).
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
import scipy.sparse.csgraph as csgraph  # noqa: E402
import exp006 as E  # noqa: E402
import usefuldepth as ud  # noqa: E402
from lab import registry  # noqa: E402

RECORD = "experiments/runs/2026-12-16/EXP-006-98fa1d125915d00a.json"
RECORD_SHA = "98fa1d125915d00ac1f16081cc4a46893a1a5dcce81c076d3adb1e0268a06daa"
LS = list(range(33))
CELLS = [(500, 6, 0.3, 0.5), (500, 6, 0.3, 1.0), (500, 6, 0.3, 2.0), (500, 6, 0.6, 0.5), (500, 6, 0.6, 1.0), (500, 6, 0.6, 2.0)]


def lf_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


captured = []
_orig = ud.sample_csbm


def _capture(*a, **k):
    out = _orig(*a, **k)
    captured.append(out[0])
    return out


def gap_variants(As, S2):
    lcc_curves, whole_curves, conn = [], [], []
    for A in As:
        n = A.shape[0]
        Ah = ud.normalized_adjacency(A)
        lam = np.linalg.eigvalsh(Ah.toarray())
        N2L = np.array([np.sum(lam ** (2 * L)) / n for L in LS]) - ud.trace_powers(Ah, LS, mode="eig")["one_term"]
        ncomp, lab = csgraph.connected_components(A, directed=False)
        idx = np.where(lab == np.argmax(np.bincount(lab)))[0]
        lam_lcc = np.sort(np.linalg.eigvalsh(ud.normalized_adjacency(A[idx][:, idx]).toarray()))[::-1]
        lam2_lcc = float(lam_lcc[1]); lam2_whole = float(np.sort(lam)[::-1][1])
        lcc_curves.append(S2 * lam2_lcc ** (2 * np.array(LS)) / N2L)
        whole_curves.append(S2 * lam2_whole ** (2 * np.array(LS)) / N2L)
        conn.append({"components": int(ncomp), "lcc_size": int(len(idx)), "lambda2_whole": lam2_whole, "lambda2_lcc": lam2_lcc})
    lcc = int(LS[int(np.argmax(np.mean(lcc_curves, axis=0)))])
    whole = int(LS[int(np.argmax(np.mean(whole_curves, axis=0)))])
    cw = [w for w, c in zip(whole_curves, conn) if c["components"] == 1]
    conn_only = int(LS[int(np.argmax(np.mean(cw, axis=0)))]) if cw else None
    return lcc, whole, conn_only, conn


def main():
    raw = (ROOT / RECORD).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == RECORD_SHA
    ref = json.loads(raw)["result"]["csbm"]["cells"]
    config = {"replay_master_seed": 20261216, "cells": CELLS, "graphs_per_cell": 6, "feature_draws": 6,
              "reference_record": RECORD, "reference_record_sha256": RECORD_SHA, "blas_threads": 2,
              "code_sha256_lf": {"exp006.py": lf_sha(NUM / "exp006.py"), "usefuldepth.py": lf_sha(NUM / "usefuldepth.py"),
                                 "t3_gap_lcc_check.py": lf_sha(Path(__file__))}}
    with registry.run("EXP-006-replication-t3-gaplcc", hypothesis="EXP-006 gap-only baseline: whole-graph vs LCC lambda_2 (review round 1, t3)",
                      sources=[], config=config, seeds=[20261216], packages=["numpy", "scipy"],
                      title="Reviewer t3: LCC-based gap-only rule on the n=500, dbar=6 EXP-006 cells") as run:
        E.ud.sample_csbm = _capture
        rng = np.random.default_rng(20261216)
        rows = []
        for k, (n, d, g, s) in enumerate(CELLS):
            captured.clear()
            c = E.csbm_cell(n, d, g, s, 6, 6, LS, rng, label="grid")
            r = ref[k]
            assert c["Lstar_predicted"] == r["Lstar_predicted"] and c["Lstar_empirical_one_se_set"] == r["Lstar_empirical_one_se_set"]
            lcc, whole, conn_only, info = gap_variants(list(captured), 0.25 * s * s)
            S = c["Lstar_empirical_one_se_set"]
            row = {"cell": [n, d, g, s], "one_se_set": S, "Lstar_empirical": c["Lstar_empirical"],
                   "gap_whole_recorded": c["Lstar_predicted"]["gap_only"], "gap_whole_recomputed": whole,
                   "gap_lcc": lcc, "gap_lcc_hit": lcc in S, "gap_connected_only": conn_only,
                   "gap_connected_only_hit": (conn_only in S) if conn_only is not None else None, "graphs": info}
            rows.append(row)
            cell = f"n{n}_d{d}_g{g}_s{s}"
            run.log_metric("gap_lcc_Lstar", lcc, cell=cell)
            run.log_metric("gap_lcc_hit", int(row["gap_lcc_hit"]), cell=cell)
            print(cell, "set", S, "whole", whole, row["gap_whole_recorded"], "lcc", lcc, row["gap_lcc_hit"], "conn_only", conn_only,
                  "lam2_lcc", [round(x["lambda2_lcc"], 3) for x in info], flush=True)
        run.add_limitation("Only the 6 n=500, dbar=6 cells; the n=2000 dbar=6 cells were not replayed.")
        run.attach_result({"cells": rows, "gap_lcc_hits": sum(r["gap_lcc_hit"] for r in rows), "cells_n": len(rows)})
    print("wrote", run.path, run.sha256, run.record["status"])


if __name__ == "__main__":
    main()
