"""EXP-009 CLI: selective prediction after post-hoc calibration (Design B: Planetoid GCNs under graph corruption).

    python -m experiments.selective.run --stage dataset --dataset cora     # one registry run per dataset
    python -m experiments.selective.run --stage dataset --dataset citeseer
    python -m experiments.selective.run --stage dataset --dataset pubmed
    python -m experiments.selective.run --stage hypotheses                  # reads the three records, evaluates H1-H5

Options: --cache (Planetoid files; default E:/Work Projects/riza-data/graph-cache), --out (logits;
default E:/Work Projects/riza-data/exp009), --registry-root (default: this repository),
--report-dir (CSV + figures; default research/active/selective-shift/results).

Pre-registration: research/active/selective-shift/PREREGISTRATION.md. Logits stay out of Git;
their sha256s are stored in the registry record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import metrics as M
from .shifts import CORRUPTIONS, SEVERITY_PARAMS, corrupt

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = Path("E:/Work Projects/riza-data/graph-cache")
DEFAULT_OUT = Path("E:/Work Projects/riza-data/exp009")
REPORT_DIR = ROOT / "research" / "active" / "selective-shift" / "results"
DATASETS = ("cora", "citeseer", "pubmed")
SEEDS = (11, 23, 37, 53, 71, 89, 97, 101, 113, 127)
SPLIT_SEED = 2026
CORRUPTION_SEED = 1903
N_CAL = 1000
COVERAGE_TARGET = 0.8
RISK_FACTOR = 0.5
METHODS = ("uncal", "ts", "vs", "hist", "iso", "atc_ts", "oracle_ts")
SCORES = ("msp", "negent")
GRID = tuple(round(0.05 * i, 2) for i in range(1, 21))
SOURCES = ["geifman2017", "geifman2019", "jaeger2023", "galil2023", "zhu2022", "guo2017", "garg2022", "kipf2017"]
HYPOTHESIS = "q003-selective-calibration (research/active/selective-shift/PREREGISTRATION.md, H1-H5)"


def sanitize(obj):
    """Replace non-finite floats (e.g. an infinite 'accept nothing' threshold) by strings so records stay valid JSON."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else str(float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def set_names() -> list[str]:
    return ["clean"] + [f"{c}_{s}" for c in CORRUPTIONS for s in range(1, 6)]


# --------------------------------------------------------------------------- data and model


def make_split(g) -> dict[str, np.ndarray]:
    """Calibration = N_CAL random labelled nodes outside train/val; test = the remaining labelled nodes."""
    n = g.num_nodes
    unlabelled = np.zeros(n, dtype=bool)
    if g.name == "citeseer":  # Kipf & Welling's zero filler rows for isolated test-range nodes
        rng_all = np.arange(g.test.min(), g.test.max() + 1)
        unlabelled[np.setdiff1d(rng_all, g.test)] = True
    used = np.zeros(n, dtype=bool)
    used[g.train] = used[g.val] = True
    pool = np.flatnonzero(~used & ~unlabelled)
    perm = np.random.default_rng(SPLIT_SEED).permutation(pool)
    return {"train": g.train, "val": g.val, "cal": np.sort(perm[:N_CAL]), "test": np.sort(perm[N_CAL:]),
            "unlabelled": np.flatnonzero(unlabelled)}


def train_gcn(g, seed: int):
    """Kipf & Welling's training loop (as experiments.gnn.train.train_kipf_gcn), returning the model."""
    import torch
    import torch.nn.functional as F

    from experiments.gnn.models import KipfGCN, gcn_adjacency
    from experiments.gnn.train import GCNConfig, _tensors, set_seed

    cfg = GCNConfig()
    set_seed(seed)
    x, y, idx = _tensors(g)
    adj = gcn_adjacency(g, keep_raw_self_loops=True)
    model = KipfGCN(x.shape[1], cfg.hidden, g.num_classes, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    def loss_fn(logits, which):
        return F.cross_entropy(logits[which], y[which]) + cfg.weight_decay * model.layer1.weight.pow(2).sum() / 2

    cost_val: list[float] = []
    epoch = 0
    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        loss_fn(model(x, adj)[0], idx["train"]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            cost_val.append(float(loss_fn(model(x, adj)[0], idx["val"])))
        if epoch > cfg.early_stopping and cost_val[-1] > np.mean(cost_val[-(cfg.early_stopping + 1):-1]):
            break
    model.eval()
    return model, {"epochs": epoch + 1, "train_seconds": time.perf_counter() - t0, "config": asdict(cfg)}


def graph_logits(model, g, features: np.ndarray, edges: np.ndarray) -> np.ndarray:
    import torch

    from experiments.gnn.data import Graph
    from experiments.gnn.models import features_op, gcn_adjacency, row_normalize

    h = Graph(g.name, features, g.labels, edges, g.train, g.val, g.test, dict(g.sha256), list(g.notes), g.self_loop_nodes)
    with torch.no_grad():
        return model(features_op(row_normalize(features)), gcn_adjacency(h, keep_raw_self_loops=True))[0].double().numpy()


# --------------------------------------------------------------------------- per-set evaluation


def scores_of(probs: np.ndarray) -> dict[str, np.ndarray]:
    return {"msp": M.msp(probs), "negent": M.neg_entropy(probs)}


def evaluate_set(probs: np.ndarray, y: np.ndarray, thresholds: dict[str, dict[str, float]]) -> dict[str, dict]:
    err = (probs.argmax(1) != y).astype(float)
    out = {}
    for sname, s in scores_of(probs).items():
        r = {"accuracy": float(1 - err.mean()), "aurc": M.aurc(s, err), "e_aurc": M.e_aurc(s, err),
             "auroc": M.auroc(s, err), "risk_at_cov80": M.risk_at_coverage(s, err, COVERAGE_TARGET)}
        for kind in ("cov", "risk"):
            sel = M.selective_at(s, err, thresholds[sname][kind])
            r[f"thr_{kind}_coverage"], r[f"thr_{kind}_risk"] = sel["coverage"], sel["risk"]
        out[sname] = r
    return out


def curve_on_grid(s: np.ndarray, err: np.ndarray) -> list[float]:
    return [M.risk_at_coverage(s, err, c) for c in GRID]


def run_dataset(name: str, cache: Path, out: Path, seeds: tuple[int, ...], log=print, run=None) -> dict:
    import torch

    from experiments.calibration.calibrators import ATCTemperature, HistogramBinning, Isotonic, TemperatureScaling, VectorScaling
    from experiments.calibration.metrics import softmax
    from experiments.gnn.data import load_planetoid

    torch.set_num_threads(4)
    g = load_planetoid(name, cache)
    split = make_split(g)
    g = g.with_split(g.train, g.val, split["test"])
    cal, test = split["cal"], split["test"]
    y_cal, y_test = g.labels[cal], g.labels[test]
    if run is not None:
        from lab.registry import Dataset

        for fname, digest in sorted(g.sha256.items()):
            run.datasets.append(Dataset(fname, "kimiyoung/planetoid", digest))
    shifted = {}
    for sname in set_names()[1:]:
        c, sev = sname.rsplit("_", 1)
        shifted[sname] = corrupt(g.features, g.edges, c, int(sev), CORRUPTION_SEED)
    shift_meta = {k: {"features_sha256": sha256_bytes(np.ascontiguousarray(f).tobytes()),
                      "edges_sha256": sha256_bytes(np.ascontiguousarray(e).tobytes()), "num_edges": int(e.shape[1])}
                  for k, (f, e) in shifted.items()}
    rows, curves, fitted, training, logits_sha = [], {}, {}, {}, {}
    for seed in seeds:
        model, info = train_gcn(g, seed)
        sd = out / name / f"seed{seed}"
        sd.mkdir(parents=True, exist_ok=True)
        logits = {"clean": graph_logits(model, g, g.features, g.edges)}
        for k, (f, e) in shifted.items():
            logits[k] = graph_logits(model, g, f, e)
        for k, z in logits.items():
            np.save(sd / f"{k}.npy", z)
            logits_sha[f"{name}/seed{seed}/{k}.npy"] = sha256_bytes((sd / f"{k}.npy").read_bytes())
        z_cal = logits["clean"][cal]
        ts = TemperatureScaling().fit(z_cal, y_cal)
        vs = VectorScaling().fit(z_cal, y_cal)
        hb = HistogramBinning(15).fit(z_cal, y_cal)
        iso = Isotonic().fit(z_cal, y_cal)
        atc = ATCTemperature().fit(z_cal, y_cal, ts.temperature)
        cal_err_uncal = float((z_cal.argmax(1) != y_cal).mean())
        r_star = RISK_FACTOR * cal_err_uncal
        cal_probs = {"uncal": softmax(z_cal), "ts": ts.predict_proba(z_cal), "vs": vs.predict_proba(z_cal),
                     "hist": hb.predict_proba(z_cal), "iso": iso.predict_proba(z_cal)}
        cal_probs["atc_ts"] = cal_probs["oracle_ts"] = cal_probs["ts"]  # absolute-probability thresholds from TS
        thresholds = {}
        for m, p in cal_probs.items():
            err_c = (p.argmax(1) != y_cal).astype(float)
            thresholds[m] = {sn: {"cov": M.threshold_for_coverage(s, COVERAGE_TARGET), "risk": M.threshold_for_risk(s, err_c, r_star)}
                             for sn, s in scores_of(p).items()}
        training[str(seed)] = {**info, "val_acc": float((logits["clean"][g.val].argmax(1) == g.labels[g.val]).mean()),
                               "cal_acc": 1 - cal_err_uncal, "test_acc": float((logits["clean"][test].argmax(1) == y_test).mean())}
        fitted[str(seed)] = {"temperature": ts.temperature, "vs_w": vs.w.tolist(), "vs_b": vs.b.tolist(), "atc_threshold": atc.threshold,
                             "r_star": r_star, "cal_error_uncal": cal_err_uncal, "atc": {}, "oracle_t": {},
                             "thresholds": thresholds}
        for k, zall in logits.items():
            z = zall[test]
            acc_hat, t_atc = atc.adapt(z)
            t_or = TemperatureScaling().fit(z, y_test).temperature
            fitted[str(seed)]["atc"][k] = {"estimated_accuracy": acc_hat, "temperature": t_atc}
            fitted[str(seed)]["oracle_t"][k] = t_or
            probs = {"uncal": softmax(z), "ts": ts.predict_proba(z), "vs": vs.predict_proba(z), "hist": hb.predict_proba(z),
                     "iso": iso.predict_proba(z), "atc_ts": softmax(z / t_atc), "oracle_ts": softmax(z / t_or)}
            corr, sev = ("clean", 0) if k == "clean" else (k.rsplit("_", 1)[0], int(k.rsplit("_", 1)[1]))
            err_u = (z.argmax(1) != y_test).astype(float)
            ml = {"aurc_max_logit": M.aurc(M.max_logit(z), err_u), "aurc_margin": M.aurc(M.logit_margin(z), err_u)}
            for m, p in probs.items():
                for sn, r in evaluate_set(p, y_test, thresholds[m]).items():
                    rows.append({"dataset": name, "seed": seed, "set": k, "corruption": corr, "severity": sev, "method": m,
                                 "score": sn, **r, **(ml if m == "uncal" and sn == "msp" else {})})
            if k == "clean" or sev == 5:
                for m in ("uncal", "ts", "oracle_ts"):
                    for sn in (("msp", "negent") if m == "uncal" else ("msp",)):
                        err = (probs[m].argmax(1) != y_test).astype(float)
                        curves.setdefault(f"{k}|{m}|{sn}", []).append(curve_on_grid(scores_of(probs[m])[sn], err))
        log(f"{name} seed {seed}: epochs {info['epochs']} test acc {training[str(seed)]['test_acc']:.4f} T {ts.temperature:.3f}")
    mean_curves = {k: np.mean(np.array([[np.nan if v is None else v for v in c] for c in cs]), axis=0).tolist() for k, cs in curves.items()}
    return sanitize({"dataset": name, "split": {k: {"n": int(len(v)), "sha256": sha256_bytes(np.asarray(v, dtype=np.int64).tobytes())} for k, v in split.items()},
            "graph": {"nodes": g.num_nodes, "classes": g.num_classes, "undirected_edges": int(g.edges.shape[1] // 2), "notes": g.notes},
            "shift_sets": shift_meta, "training": training, "fitted": fitted, "rows": rows, "rc_grid": list(GRID),
            "rc_mean_curves": mean_curves, "logits_sha256": logits_sha})


# --------------------------------------------------------------------------- hypotheses


def t_stats(d: np.ndarray) -> dict:
    from scipy import stats

    d = np.asarray(d, dtype=float)
    n = len(d)
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    tc = float(stats.t.ppf(0.975, n - 1))
    p = float(2 * stats.t.sf(abs(m) / se, n - 1)) if se > 0 else (0.0 if m != 0 else 1.0)
    return {"mean": m, "sd": sd, "n": n, "ci95": [m - tc * se, m + tc * se], "p": p,
            "n_negative": int((d < 0).sum()), "n_positive": int((d > 0).sum())}


def _get(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def _by_seed(rows, metric, **kw) -> np.ndarray:
    sel = sorted(_get(rows, **kw), key=lambda r: r["seed"])
    return np.array([np.nan if r[metric] is None else r[metric] for r in sel], dtype=float)


def evaluate_hypotheses(results: dict[str, dict]) -> dict:
    out: dict = {"per_dataset": {}}
    h1_ok, h2_pass, h3_msp_lower, h3_entropy_sig, h4a, h4b = [], [], [], [], [], []
    h5a_cells, h5b_cells = [], []
    for name, res in results.items():
        rows = res["rows"]
        rstar = np.array([res["fitted"][str(s)]["r_star"] for s in sorted(int(k) for k in res["fitted"])])
        d: dict = {"r_star_mean": float(rstar.mean())}
        u = _by_seed(rows, "aurc", set="clean", method="uncal", score="msp")
        t = _by_seed(rows, "aurc", set="clean", method="ts", score="msp")
        d["H1"] = {"aurc_uncal_msp": float(u.mean()), "aurc_ts_msp": float(t.mean()),
                   "relative_change": float((t.mean() - u.mean()) / u.mean()), "diff": t_stats(t - u)}
        h1_ok.append(abs(d["H1"]["relative_change"]) < 0.02)
        h2 = {}
        for sn in SCORES:
            du = _by_seed(rows, "aurc", set="clean", method="ts", score=sn) - _by_seed(rows, "aurc", set="clean", method="uncal", score=sn)
            st = t_stats(du)
            st["pass"] = bool(st["mean"] < 0 and st["p"] < 0.05 / 6 and st["n_negative"] >= 9)
            h2[sn] = st
        h2["dataset_pass"] = bool(h2["msp"]["pass"] and h2["negent"]["pass"])
        h2_pass.append(h2["dataset_pass"])
        d["H2"] = h2
        dm = _by_seed(rows, "aurc", set="clean", method="uncal", score="msp") - _by_seed(rows, "aurc", set="clean", method="uncal", score="negent")
        st = t_stats(dm)
        d["H3"] = {"msp_minus_entropy": st, "msp_lower": st["mean"] < 0,
                   "entropy_significantly_lower": bool(st["mean"] > 0 and st["p"] < 0.05 / 3 and st["n_positive"] >= 9)}
        h3_msp_lower.append(d["H3"]["msp_lower"])
        h3_entropy_sig.append(d["H3"]["entropy_significantly_lower"])
        h4 = {}
        clean_cov_risk = _by_seed(rows, "thr_cov_risk", set="clean", method="ts", score="msp")
        for c in CORRUPTIONS:
            k = f"{c}_5"
            cr = _by_seed(rows, "thr_cov_risk", set=k, method="ts", score="msp")
            rr_raw = _by_seed(rows, "thr_risk_risk", set=k, method="ts", score="msp")
            rr = np.nan_to_num(rr_raw, nan=0.0)  # nothing accepted -> no realised risk (counts against H4b)
            h4[c] = {"cov_thr_risk_clean": float(np.nanmean(clean_cov_risk)), "cov_thr_risk_sev5": float(np.nanmean(cr)),
                     "cov_thr_coverage_sev5": float(_by_seed(rows, "thr_cov_coverage", set=k, method="ts", score="msp").mean()),
                     "risk_thr_risk_sev5": float(rr.mean()), "risk_thr_none_accepted": int(np.isnan(rr_raw).sum()),
                     "risk_thr_coverage_sev5": float(_by_seed(rows, "thr_risk_coverage", set=k, method="ts", score="msp").mean())}
            h4[c]["a"] = h4[c]["cov_thr_risk_sev5"] - h4[c]["cov_thr_risk_clean"] >= 0.05
            h4[c]["b"] = h4[c]["risk_thr_risk_sev5"] > 1.5 * float(rstar.mean())
            ua = _by_seed(rows, "aurc", set=k, method="uncal", score="msp")
            ta = _by_seed(rows, "aurc", set=k, method="ts", score="msp")
            rel = float((ta.mean() - ua.mean()) / ua.mean())
            h5a_cells.append({"dataset": name, "corruption": c, "relative_change": rel, "diff": t_stats(ta - ua)})
            ex = {}
            for m in ("ts", "atc_ts", "oracle_ts", "uncal"):
                rr_m = np.nan_to_num(_by_seed(rows, "thr_risk_risk", set=k, method=m, score="msp"), nan=0.0)
                ex[m] = {"excess_risk": float(np.maximum(0.0, rr_m - rstar).mean()),
                         "coverage": float(_by_seed(rows, "thr_risk_coverage", set=k, method=m, score="msp").mean()),
                         "risk": float(rr_m.mean())}
            red = (1 - ex["atc_ts"]["excess_risk"] / ex["ts"]["excess_risk"]) if ex["ts"]["excess_risk"] > 0 else None
            h5b_cells.append({"dataset": name, "corruption": c, "reduction": red, **{f"{m}": v for m, v in ex.items()}})
        n_a = sum(h4[c]["a"] for c in CORRUPTIONS)
        n_b = sum(h4[c]["b"] for c in CORRUPTIONS)
        d["H4"] = {"cells": h4, "n_a": n_a, "n_b": n_b, "a": n_a >= 3, "b": n_b >= 3}
        h4a.append(n_a >= 3)
        h4b.append(n_b >= 3)
        out["per_dataset"][name] = d
    reds = [c["reduction"] for c in h5b_cells if c["reduction"] is not None]
    ratio = 1 - sum(c["atc_ts"]["excess_risk"] for c in h5b_cells) / max(sum(c["ts"]["excess_risk"] for c in h5b_cells), 1e-12)
    a_ok, b_ok = sum(h4a) >= 2, sum(h4b) >= 2
    out["verdicts"] = {
        "H1": "supported" if all(h1_ok) else "falsified",
        "H2": "supported" if sum(h2_pass) >= 2 else "falsified",
        "H3": "falsified" if any(h3_entropy_sig) or sum(h3_msp_lower) < 2 else "supported",
        "H4": "supported" if (a_ok and b_ok) else ("falsified" if not a_ok and not b_ok else "mixed"),
        "H5a": "supported" if all(abs(c["relative_change"]) < 0.02 for c in h5a_cells) else "falsified",
        "H5b": "supported" if reds and float(np.mean(reds)) >= 0.5 else "falsified",
    }
    out["H5"] = {"a_cells": h5a_cells, "b_cells": h5b_cells, "b_mean_cell_reduction": float(np.mean(reds)) if reds else None,
                 "b_cells_with_ts_excess": len(reds), "b_ratio_of_sums_reduction": float(ratio)}
    return out


# --------------------------------------------------------------------------- outputs


def write_report(results: dict[str, dict], hyp: dict, report_dir: Path) -> list[Path]:
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report_dir.mkdir(parents=True, exist_ok=True)
    written = []
    # seed-mean table of every metric
    path = report_dir / "seed_means.csv"
    keys = ("accuracy", "aurc", "e_aurc", "auroc", "risk_at_cov80", "thr_cov_coverage", "thr_cov_risk", "thr_risk_coverage", "thr_risk_risk")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "set", "method", "score", *keys, *(f"{k}_sd" for k in keys)])
        for name, res in results.items():
            for sname in set_names():
                for m in METHODS:
                    for sn in SCORES:
                        rs = _get(res["rows"], set=sname, method=m, score=sn)
                        vals = {k: np.array([np.nan if r[k] is None else r[k] for r in rs], dtype=float) for k in keys}
                        w.writerow([name, sname, m, sn, *(f"{np.nanmean(vals[k]):.6f}" for k in keys),
                                    *(f"{np.nanstd(vals[k], ddof=1):.6f}" for k in keys)])
    written.append(path)
    colors = {"clean|uncal|msp": "#000000", "clean|uncal|negent": "#E69F00", "clean|ts|msp": "#0072B2", "clean|oracle_ts|msp": "#D55E00"}
    labels = {"uncal|msp": "uncalibrated MSP", "uncal|negent": "uncalibrated entropy", "ts|msp": "TS MSP", "oracle_ts|msp": "oracle-TS MSP"}
    for name, res in results.items():
        fig, axes = plt.subplots(1, 1 + len(CORRUPTIONS), figsize=(3.0 * (1 + len(CORRUPTIONS)), 3.0), sharey=False)
        grid = res["rc_grid"]
        for ax, sname in zip(axes, ["clean"] + [f"{c}_5" for c in CORRUPTIONS]):
            for key, lab in labels.items():
                curve = res["rc_mean_curves"].get(f"{sname}|{key}")
                if curve is None:
                    continue
                ax.plot(grid, curve, label=lab, color=colors[f"clean|{key}"], lw=1.4,
                        ls="--" if key.startswith("ts") else "-")
            ax.set_title(sname.replace("_5", " (sev 5)"), fontsize=9)
            ax.set_xlabel("coverage", fontsize=8)
            ax.tick_params(labelsize=7)
        axes[0].set_ylabel("selective risk (seed mean)", fontsize=8)
        axes[0].legend(fontsize=6, frameon=False)
        fig.suptitle(f"{name}: risk-coverage, mean of {len(res['training'])} GCNs", fontsize=10)
        fig.tight_layout()
        p = report_dir / f"rc_{name}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        written.append(p)
    path = report_dir / "hypotheses.json"
    path.write_text(json.dumps(hyp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    from lab.registry import Registry

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["dataset", "hypotheses"])
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--records", nargs="*", default=[], help="registry record paths of the three dataset runs (hypotheses stage)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--registry-root", type=Path, default=ROOT)
    ap.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = ap.parse_args(argv)
    reg = Registry(args.registry_root)
    if args.stage == "dataset":
        if not args.dataset:
            ap.error("--dataset is required for --stage dataset")
        cfg = {"stage": "dataset", "dataset": args.dataset, "design": "B (Planetoid GCN, graph corruption)", "split_seed": SPLIT_SEED,
               "n_cal": N_CAL, "corruption_seed": CORRUPTION_SEED, "severity_params": SEVERITY_PARAMS, "coverage_target": COVERAGE_TARGET,
               "risk_target": f"{RISK_FACTOR} x uncalibrated calibration-set error", "methods": list(METHODS), "scores": list(SCORES),
               "model": "Kipf & Welling 2-layer GCN, experiments.gnn GCNConfig defaults", "torch_threads": 4}
        with reg.run("EXP-009", title=f"Selective prediction after post-hoc calibration: {args.dataset}", hypothesis=HYPOTHESIS,
                     open_problems=["Q-003"], sources=SOURCES, config=cfg, seeds=args.seeds,
                     packages=["torch", "numpy", "scipy", "matplotlib"]) as run:
            res = run_dataset(args.dataset, args.cache, args.out, tuple(args.seeds), run=run)
            for r in res["rows"]:
                if r["set"] == "clean" and r["method"] in ("uncal", "ts"):
                    run.log_metric(f"aurc_{r['score']}", r["aurc"], seed=r["seed"], split="test-clean", method=r["method"])
            run.add_limitation("Design B proxy: 2-layer GCNs on Planetoid citation graphs with synthetic graph corruptions; not the CIFAR-10 design (blocked by dataset download).")
            run.add_limitation("One calibration/test split per dataset; seeds vary only model initialisation and dropout.")
            run.attach_result(res)
        print(f"registry record {run.path} sha256 {run.sha256}")
        return 0
    results = {}
    inputs = []
    for rel in args.records:
        data = (args.registry_root / rel).read_bytes()
        rec = json.loads(data)
        results[rec["result"]["dataset"]] = rec["result"]
        inputs.append({"path": rel, "sha256": sha256_bytes(data)})
    with reg.run("EXP-009", title="Selective prediction after post-hoc calibration: H1-H5 evaluation", hypothesis=HYPOTHESIS,
                 open_problems=["Q-003"], sources=SOURCES, config={"stage": "hypotheses", "inputs": inputs},
                 seeds=list(args.seeds), packages=["numpy", "scipy", "matplotlib"]) as run:
        hyp = evaluate_hypotheses(results)
        files = write_report(results, hyp, args.report_dir)
        for name, d in hyp["per_dataset"].items():
            run.log_metric("h1_relative_change_msp_aurc", d["H1"]["relative_change"], split="test-clean", dataset=name)
            for sn in SCORES:
                run.log_metric(f"h2_ts_minus_uncal_aurc_{sn}", d["H2"][sn]["mean"], split="test-clean", dataset=name,
                               ci95=d["H2"][sn]["ci95"], p=d["H2"][sn]["p"])
        run.set_uncertainty("seed_level", method="paired t interval over 10 trained GCNs per dataset (df = 9)", n=len(args.seeds))
        run.attach_result({"inputs": inputs, "hypotheses": hyp,
                           "report_files": {str(p.relative_to(ROOT)).replace("\\", "/") if p.is_relative_to(ROOT) else str(p):
                                            sha256_bytes(p.read_bytes()) for p in files}})
    print(json.dumps(hyp["verdicts"], indent=1))
    print(f"registry record {run.path} sha256 {run.sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
