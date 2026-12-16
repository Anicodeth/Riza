"""CLI: ``python -m experiments.gnn.run --exp EXP-003|EXP-005 --out <root>``.

Runs a budgeted, priority-ordered job queue on a small process pool and records one immutable
artifact through ``lab.registry`` (``<root>/experiments/runs/<day>/<EXP>-<sha16>.json`` plus a
line in ``<root>/experiments/registry.jsonl``); the experiment payload is under ``result``. Jobs that the wall-clock budget
did not reach are listed under ``not_run``; jobs that raised are listed under ``failed_runs``.
``--figures <dir>`` additionally renders PNG + CSV summaries from the artifact.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .data import ROOT, edge_homophily, load
from .metrics import bootstrap_diff_ci, summarize

PUBLISHED = {  # Kipf & Welling 2017 Table 2; Velickovic et al. 2018 Table 2 (test accuracy, %)
    ("gcn", "cora"): (81.5, None), ("gcn", "citeseer"): (70.3, None), ("gcn", "pubmed"): (79.0, None),
    ("gat", "cora"): (83.0, 0.7), ("gat", "citeseer"): (72.5, 0.7), ("gat", "pubmed"): (79.0, 0.3),
}
DEPTHS = (2, 4, 8, 16, 32, 64)
KINDS = ("mlp", "gcn", "gat", "gcn_res", "gcnii", "gcn_pairnorm", "transformer")


# --------------------------------------------------------------------------- job plans
def plan_exp003(gcn_seeds: int, gat_seeds: int) -> list[dict]:
    jobs = []
    order = [("gcn", "cora"), ("gcn", "citeseer"), ("gat", "cora"), ("gcn", "pubmed"),
             ("gat", "citeseer"), ("gat", "pubmed")]
    for model, ds in order:
        n = gcn_seeds if model == "gcn" else gat_seeds
        jobs += [{"exp": "EXP-003", "model": model, "dataset": ds, "seed": s} for s in range(n)]
    return jobs


def plan_exp005(seeds: int, depths=DEPTHS, quick: bool = False) -> list[dict]:
    """Pre-registered priority order (see research/active/gnn-depth/PREREGISTRATION.md)."""
    planetoid, texas = ("cora", "citeseer"), ("texas",)
    tiers: list[list[tuple[str, str, int]]] = [
        # P1: everything H1-H4 need
        [(d, k, L) for d in planetoid for k in ("gcn", "gcnii", "gat", "mlp") for L in (2, 32)]
        + [(d, k, L) for d in texas for k in KINDS for L in depths],
        # P2: the remaining depths <= 32 for the message-passing models on Cora/Citeseer
        [(d, k, L) for d in planetoid for k in ("gcn", "gcnii", "gat", "mlp", "gcn_res", "gcn_pairnorm")
         for L in depths if L <= 32 and not (k in ("gcn", "gcnii", "gat", "mlp") and L in (2, 32))],
        # P3: depth 64 (GAT excluded: ~6 s/epoch on this shared CPU)
        [(d, k, 64) for d in planetoid for k in ("gcn", "gcnii", "mlp", "gcn_res", "gcn_pairnorm")],
        # P4: full-attention transformer on Planetoid (O(n^2) per layer)
        [(d, "transformer", L) for d in planetoid for L in (2, 4, 8)],
    ]
    jobs = []
    for tier, cfgs in enumerate(tiers, start=1):
        for d, k, L in cfgs:
            if L not in depths:
                continue
            for s in range(seeds):
                jobs.append({"exp": "EXP-005", "dataset": d, "model": k, "depth": L, "seed": s,
                             "split": s if d == "texas" else None, "tier": tier})
    if quick:
        jobs = [j for j in jobs if j["depth"] <= 4]
    return jobs


# --------------------------------------------------------------------------- worker side
_GRAPHS: dict = {}
_INPUTS: dict = {}


def _init_worker() -> None:
    import torch
    torch.set_num_threads(1)


def _graph(name: str, split):
    key = (name, split)
    if key not in _GRAPHS:
        _GRAPHS[key] = load(name, split or 0)
    return _GRAPHS[key]


def run_job(job: dict, overrides: dict) -> dict:
    from . import train as T
    g = _graph(job["dataset"], job.get("split"))
    if job["exp"] == "EXP-003":
        if job["model"] == "gcn":
            return T.train_kipf_gcn(g, job["seed"], T.GCNConfig(**overrides.get("gcn", {})))
        base = T.GAT_PUBMED if job["dataset"] == "pubmed" else T.GATConfig()
        cfg = T.GATConfig(**{**T.config_dict(base), **overrides.get("gat", {})})
        return T.train_paper_gat(g, job["seed"], cfg)
    cfg = T.DepthConfig(**overrides.get("depth", {}))
    key = (job["dataset"], job.get("split"), job["model"])
    if key not in _INPUTS:
        _INPUTS[key] = T.graph_inputs(g, job["model"], cfg.pe_dim)
    return T.train_depth(g, job["model"], job["depth"], job["seed"], cfg, _INPUTS[key])


def _safe_job(job: dict, overrides: dict) -> dict:
    t0 = time.perf_counter()
    try:
        return {"job": job, "ok": True, "result": run_job(job, overrides)}
    except Exception as e:  # recorded, never hidden
        return {"job": job, "ok": False, "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc(limit=5), "seconds": time.perf_counter() - t0}


def training_failures(done: list[dict]) -> list[tuple[str, int]]:
    """Jobs that returned but did not train cleanly (e.g. non-finite loss), reused ones included.
    They keep their metrics in ``runs`` but must also make the registry record partial."""
    out = []
    for r in done:
        status = r["result"].get("status", "ok")
        if status != "ok":
            prefix = "reused run " if r["job"].get("reused") else ""
            out.append((f"{prefix}{r['job']}: {status}", r["job"]["seed"]))
    return out


def execute(jobs: list[dict], overrides: dict, workers: int, budget_s: float, log=print):
    done, failed, not_run = [], [], []
    t0 = time.perf_counter()
    pending = list(jobs)
    with cf.ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        inflight = set()
        while pending or inflight:
            while pending and len(inflight) < workers and time.perf_counter() - t0 < budget_s:
                inflight.add(pool.submit(_safe_job, pending.pop(0), overrides))
            if not inflight:
                break
            finished, inflight = cf.wait(inflight, return_when=cf.FIRST_COMPLETED)
            for f in finished:
                r = f.result()
                (done if r["ok"] else failed).append(r)
                if len(done) % 25 == 0 or not r["ok"]:
                    log(f"[{time.perf_counter() - t0:7.0f}s] done={len(done)} failed={len(failed)} "
                        f"left={len(pending)} last={r['job']}")
        not_run = pending
    return done, failed, not_run, time.perf_counter() - t0


# --------------------------------------------------------------------------- provenance
def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unavailable"


def provenance(argv: list[str]) -> dict:
    import scipy
    import torch
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "experiments" / "gnn").glob("*.py"))}
    return {"git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": _git("status", "--porcelain", "--", "experiments/gnn") != "",
            "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "command": "python -m experiments.gnn.run " + " ".join(argv), "code_sha256": code,
            "run_day": dt.date.today().isoformat()}


def dataset_records(names_splits) -> dict:
    out = {}
    for name, split in names_splits:
        g = load(name, split or 0)
        out[name] = {"nodes": g.num_nodes, "undirected_edges": int(g.edges.shape[1] // 2),
                     "features": int(g.features.shape[1]), "classes": g.num_classes,
                     "edge_homophily": edge_homophily(g), "train": len(g.train), "val": len(g.val),
                     "test": len(g.test), "notes": g.notes, "sha256": g.sha256}
    return out


# --------------------------------------------------------------------------- aggregation
def aggregate_exp003(done: list[dict]) -> list[dict]:
    rows = []
    for (model, ds), (pub, pub_sd) in PUBLISHED.items():
        accs = [100 * r["result"]["test_acc"] for r in done
                if r["job"]["model"] == model and r["job"]["dataset"] == ds]
        if not accs:
            rows.append({"model": model, "dataset": ds, "published": pub, "published_sd": pub_sd,
                         "n": 0, "verdict": "not run"})
            continue
        s = summarize(accs)
        inside = s["ci95_low"] <= pub <= s["ci95_high"]
        rows.append({"model": model, "dataset": ds, "published": pub, "published_sd": pub_sd, **s,
                     "diff_vs_published": s["mean"] - pub, "published_inside_ci95": inside,
                     "mean_epochs": float(np.mean([r["result"]["epochs"] for r in done
                                                   if r["job"]["model"] == model and r["job"]["dataset"] == ds]))})
    return rows


def aggregate_exp005(done: list[dict]) -> list[dict]:
    groups: dict = {}
    for r in done:
        j = r["job"]
        groups.setdefault((j["dataset"], j["model"], j["depth"]), []).append(r["result"])
    rows = []
    for (ds, model, depth), rs in sorted(groups.items()):
        row = {"dataset": ds, "model": model, "depth": depth, "n": len(rs)}
        for key in ("test_acc", "train_acc", "dirichlet", "eff_rank", "num_rank", "init_dirichlet",
                    "init_eff_rank", "epochs"):
            vals = [100 * x[key] if key.endswith("_acc") else x[key] for x in rs]
            s = summarize(vals)
            row.update({f"{key}_{k}": v for k, v in s.items() if k != "n"})
        rows.append(row)
    return rows


def _vals(done, ds, model, depth, key):
    return [r["result"][key] * (100 if key.endswith("_acc") else 1) for r in done
            if r["job"]["dataset"] == ds and r["job"]["model"] == model and r["job"]["depth"] == depth]


def planned_cells(jobs: list[dict]) -> dict:
    """(dataset, model, depth) -> number of planned runs."""
    counts: dict = {}
    for j in jobs:
        key = (j["dataset"], j["model"], j["depth"])
        counts[key] = counts.get(key, 0) + 1
    return counts


def evaluate_hypotheses(done: list[dict], planned: dict | None = None) -> dict:
    """Mechanical evaluation of the pre-registered criteria (PREREGISTRATION.md).

    A verdict other than "incomplete" requires every cell the criterion quantifies over to have
    all of its planned runs (``planned``: see ``planned_cells``; default: the full 5-seed plan).
    The one exception is H4, which an observed counterexample can refute on partial data.
    """
    planned = planned if planned is not None else planned_cells(plan_exp005(5))
    out = {}

    def mean(v):
        return float(np.mean(v)) if v else float("nan")

    def covered(cells) -> bool:
        return all(planned.get(c, 0) > 0 and len(_vals(done, *c, "test_acc")) >= planned[c]
                   for c in cells)

    # H1
    a2, a32 = _vals(done, "cora", "gcn", 2, "test_acc"), _vals(done, "cora", "gcn", 32, "test_acc")
    h1_cells = [("cora", "gcn", 2), ("cora", "gcn", 32)]
    if a2 and a32:
        drop = mean(a2) - mean(a32)
        out["H1"] = {"depth2_acc": mean(a2), "depth32_acc": mean(a32), "drop_points": drop,
                     "drop_ci95": bootstrap_diff_ci(a2, a32), "coverage_complete": covered(h1_cells),
                     "verdict": ("incomplete" if not covered(h1_cells)
                                 else "supported" if drop > 20 else "refuted")}
    # H2
    h2: dict = {}
    ok = True
    h2_cells = [(ds, m, L) for ds in ("cora", "citeseer")
                for m, L in (("gcnii", 2), ("gcnii", 32), ("gcn", 32))]
    for ds in ("cora", "citeseer"):
        e2, e32 = _vals(done, ds, "gcnii", 2, "eff_rank"), _vals(done, ds, "gcnii", 32, "eff_rank")
        g32 = _vals(done, ds, "gcn", 32, "eff_rank")
        if not (e2 and e32 and g32):
            continue
        r1, r2 = mean(e32) / mean(e2), mean(e32) / mean(g32)
        h2[ds] = {"gcnii_eff_rank_d2": mean(e2), "gcnii_eff_rank_d32": mean(e32),
                  "gcn_eff_rank_d32": mean(g32), "ratio_d32_over_d2": r1, "ratio_over_gcn_d32": r2}
        ok = ok and r1 >= 0.5 and r2 >= 2.0
    if h2:
        h2["coverage_complete"] = covered(h2_cells)
        h2["verdict"] = "incomplete" if not covered(h2_cells) else ("supported" if ok else "refuted")
        out["H2"] = h2
    # H3
    h3: dict = {}
    sup, ref = True, False
    h3_cells = [(ds, "gat", L) for ds in ("cora", "citeseer") for L in (2, 32)]
    for ds in ("cora", "citeseer"):
        d2, d32 = _vals(done, ds, "gat", 2, "dirichlet"), _vals(done, ds, "gat", 32, "dirichlet")
        a2, a32 = _vals(done, ds, "gat", 2, "test_acc"), _vals(done, ds, "gat", 32, "test_acc")
        if not (d2 and d32 and a2 and a32):
            continue
        er, drop = mean(d32) / mean(d2), mean(a2) - mean(a32)
        h3[ds] = {"dirichlet_d2": mean(d2), "dirichlet_d32": mean(d32), "energy_ratio": er,
                  "acc_d2": mean(a2), "acc_d32": mean(a32), "acc_drop_points": drop}
        sup = sup and er <= 0.1 and drop >= 20
        ref = ref or (er >= 0.5 and drop <= 5)
    if h3:
        h3["coverage_complete"] = covered(h3_cells)
        h3["verdict"] = ("incomplete" if not covered(h3_cells) else "supported" if sup
                         else "refuted" if ref else "inconclusive")
        out["H3"] = h3
    # H4: the MLP must beat every message-passing family at every planned depth >= 8
    mlp = _vals(done, "texas", "mlp", 2, "test_acc")
    if mlp:
        required = [("texas", k, L) for k in ("gcn", "gat", "gcn_res", "gcnii", "gcn_pairnorm")
                    for L in DEPTHS if L >= 8]
        best, missing = [], []
        for c in required:
            v = _vals(done, *c, "test_acc")
            if v:
                best.append({"model": c[1], "depth": c[2], "acc": mean(v), "n": len(v),
                             "planned": planned.get(c, 0)})
            if not covered([c]):
                missing.append({"model": c[1], "depth": c[2], "n": len(v), "planned": planned.get(c, 0)})
        mlp_complete = covered([("texas", "mlp", 2)])
        beaten = [x for x in best if x["acc"] >= mean(mlp)]
        tr = [{"depth": L, "acc": mean(_vals(done, "texas", "transformer", L, "test_acc"))}
              for L in DEPTHS if _vals(done, "texas", "transformer", L, "test_acc") and L >= 8]
        verdict = ("refuted" if beaten else
                   "supported" if (not missing and mlp_complete) else "incomplete")
        out["H4"] = {"mlp_depth2_acc": mean(mlp), "mlp_depth2_n": len(mlp), "deep_gnn_means": best,
                     "not_beaten_by_mlp": beaten, "missing_or_incomplete_cells": missing,
                     "coverage_complete": not missing and mlp_complete,
                     "transformer_secondary": tr, "verdict": verdict}
    return out


# --------------------------------------------------------------------------- main
EXP003_TEXT = {
    "title": "Reproduction of GCN (Kipf & Welling 2017) and GAT (Velickovic et al. 2018) on Planetoid",
    "domain": "Graph learning", "source_ids": ["kipf2017", "velickovic2018", "yang2016"],
    "status": "Preliminary", "evidence_label": "Preliminary replication by the lab",
    "hypothesis": "A from-scratch pure-torch implementation with the papers' hyperparameters, on the "
                  "public Planetoid split, reproduces the published mean test accuracies.",
    "falsification": "Per dataset/model: the published mean lies outside our 95% bootstrap CI of the "
                     "mean over seeds (reported as a discrepancy, not hidden).",
    "method": "See papers/reproductions/gcn-gat-planetoid/README.md (setup and deviations table).",
    "limitations": "CPU float32, scipy-backed sparse products, numpy dropout RNG; not the original "
                   "TensorFlow code; seeds fewer than the papers' 100 runs where noted.",
}
EXP005_TEXT = {
    "title": "Depth and representation collapse on real graphs",
    "domain": "Graph learning", "source_ids": ["oono2020", "kipf2017", "velickovic2018", "chen2020gcnii",
                                               "zhao2020pairnorm", "pei2020geomgcn", "dwivedi2021"],
    "status": "Preliminary",
    "hypothesis": "See PREREGISTRATION.md: H1-H4 (pre-registered before any EXP-005 run).",
    "falsification": "Mechanical criteria in PREREGISTRATION.md, evaluated in `hypotheses`.",
    "method": "Common training protocol across 7 model families and depths 2-64; collapse metrics on "
              "the representation fed to the classifier. See research/active/gnn-depth/REPORT.md.",
    "limitations": "5 seeds; no per-model tuning; single public split for Cora/Citeseer; CPU budget "
                   "truncated the grid (see not_run).",
}


def main(argv: list[str] | None = None) -> Path:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", required=True, choices=["EXP-003", "EXP-005"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument("--gcn-seeds", type=int, default=100)
    ap.add_argument("--gat-seeds", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="tiny smoke run (tests only)")
    ap.add_argument("--figures", type=Path, default=None)
    ap.add_argument("--models", default=None,
                    help="comma list: run only these model families (others may come from --reuse)")
    ap.add_argument("--reuse", type=Path, default=None,
                    help="earlier artifact whose runs of the models NOT in --models are copied in")
    args = ap.parse_args(argv)
    overrides: dict = {}
    if args.exp == "EXP-003":
        jobs = plan_exp003(args.gcn_seeds, args.gat_seeds)
        if args.quick:
            overrides = {"gcn": {"epochs": 5}, "gat": {"max_epochs": 3}}
        text, ds = EXP003_TEXT, [("cora", None), ("citeseer", None), ("pubmed", None)]
    else:
        jobs = plan_exp005(args.seeds, quick=args.quick)
        if args.quick:
            overrides = {"depth": {"max_epochs": 3, "patience": 2}}
        text, ds = EXP005_TEXT, [("cora", None), ("citeseer", None), ("texas", 0)]
    full_plan = jobs
    rerun = set(args.models.split(",")) if args.models else None
    if rerun:
        jobs = [j for j in jobs if j["model"] in rerun]
    reused, reused_from, inherited_not_run = [], None, []
    if args.reuse:
        if not rerun:
            ap.error("--reuse needs --models")
        old_bytes = args.reuse.read_bytes()
        old = json.loads(old_bytes)
        if old["experiment_id"] != args.exp:
            ap.error("--reuse artifact is for a different experiment")
        src = args.reuse.resolve()
        reused_from = {"path": src.relative_to(ROOT).as_posix() if src.is_relative_to(ROOT) else str(src),
                       "sha256": hashlib.sha256(old_bytes).hexdigest(),
                       "models_copied": sorted({r["model"] for r in old["result"]["runs"]} - rerun)}
        reused = [{"job": {**r, "reused": True}, "result": r, "ok": True}
                  for r in old["result"]["runs"] if r["model"] not in rerun]
        # cells the earlier run never reached stay missing in the combined record
        inherited_not_run = [{**j, "inherited_from_reuse": True}
                             for j in old["result"].get("not_run", []) if j["model"] not in rerun]
    prov = provenance(argv)
    datasets = dataset_records(ds)
    from lab.registry import Dataset, Registry

    from . import train as T
    configs = {"EXP-003": {"gcn": T.config_dict(T.GCNConfig()), "gat": T.config_dict(T.GATConfig()),
                           "gat_pubmed": T.config_dict(T.GAT_PUBMED)},
               "EXP-005": {"depth": T.config_dict(T.DepthConfig()), "depths": list(DEPTHS),
                           "models": list(KINDS)}}[args.exp]
    refs = [Dataset(f"{name}/{fname}", "planetoid@kimiyoung-master" if name != "texas"
                    else "geom-gcn@graphdml-uiuc-jlu-master", digest)
            for name, rec in datasets.items() for fname, digest in sorted(rec["sha256"].items())]
    registry = Registry(args.out)
    with registry.run(args.exp, hypothesis="R-002", title=text["title"], sources=text["source_ids"],
                      open_problems=["Q-005", "Q-006", "Q-007", "Q-008"] if args.exp == "EXP-005" else [],
                      config={**configs, "overrides": overrides, "workers": args.workers,
                              "budget_minutes": args.budget_min},
                      datasets=refs, packages=["torch", "numpy", "scipy"]) as run:
        fresh, failed, not_run, wall = execute(jobs, overrides, args.workers, args.budget_min * 60)
        not_run = not_run + inherited_not_run
        done = reused + fresh
        record = {"id": args.exp, **text, "provenance": prov, "datasets": datasets, "config": configs,
                  "overrides": overrides, "workers": args.workers, "budget_minutes": args.budget_min,
                  "seeds": sorted({r["job"]["seed"] for r in done}), "wall_seconds": wall,
                  "cpu_seconds_in_jobs": float(sum(r["result"]["seconds"] for r in fresh)),
                  "reused_from": reused_from, "rerun_models": sorted(rerun) if rerun else None,
                  "runs": [{**r["result"], **r["job"]} for r in done],
                  "failed_runs": [{**r["job"], "error": r["error"], "trace": r["trace"]} for r in failed],
                  "not_run": not_run}
        if args.exp == "EXP-003":
            record["aggregates"] = aggregate_exp003(done)
            for row in record["aggregates"]:
                if row.get("n", 0) > 1:
                    run.set_uncertainty(f"{row['model']}/{row['dataset']}/test_acc_pct", **_finite_only(
                        {k: row[k] for k in ("n", "mean", "sd", "ci95_low", "ci95_high", "published")},
                    ), method="percentile bootstrap of the mean over seeds, 10000 resamples")
        else:
            record["aggregates"] = aggregate_exp005(done)
            record["hypotheses"] = evaluate_hypotheses(done, planned_cells(full_plan))
        run.seeds = record["seeds"]
        for r in failed:
            run.note_failure(f"{r['job']}: {r['error']}", seed=r["job"]["seed"], kind="job")
        for message, seed in training_failures(done):
            run.note_failure(message, seed=seed, kind="training")
        if not_run:
            run.mark_partial(f"{len(not_run)} planned jobs not started (this run's budget, or inherited "
                             f"from --reuse; listed in result.not_run)")
        run.add_limitation(text["limitations"])
        run.attach_result(_finite_only(record))
    print(f"artifact: {run.path}")
    if args.figures:
        from .figures import render
        render(run.path, args.figures)
    return run.path


def _finite_only(value):
    """NaN/inf -> None so the registry's strict JSON accepts the record."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite_only(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_only(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return _finite_only(value.item())
    if isinstance(value, np.bool_):
        return bool(value)
    return value


if __name__ == "__main__":
    main()
