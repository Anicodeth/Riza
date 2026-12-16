"""EXP-004 analysis: fit calibrators per seed, bootstrap metrics, evaluate H1-H5, write outputs."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from .calibrators import ATCTemperature, HistogramBinning, Isotonic, TemperatureScaling, VectorScaling
from .corruptions import CORRUPTIONS, SEVERITY_PARAMS, SOURCE_COMMIT, SOURCE_SHA256, SOURCE_URL
from .data import CIFAR10_MD5, CIFAR10_URL
from .metrics import METRICS, bootstrap_metrics, bootstrap_weights, per_example, percentile_ci, reliability_curve, softmax

METHODS = ("uncal", "ts", "vs", "hist", "iso", "atc_ts", "oracle_ts")
METHOD_GROUP = {"uncal": "none", "ts": "id-fitted", "vs": "id-fitted", "hist": "id-fitted", "iso": "id-fitted",
                "atc_ts": "label-free target adaptation", "oracle_ts": "oracle (target labels)"}
LABELS = {"uncal": "Uncalibrated", "ts": "Temp. scaling", "vs": "Vector scaling", "hist": "Hist. binning",
          "iso": "Isotonic", "atc_ts": "ATC-TS (label-free)", "oracle_ts": "Oracle TS (target labels)"}
NON_ORACLE = ("uncal", "ts", "vs", "hist", "iso", "atc_ts")
# Okabe-Ito (colour-blind safe), fixed order per method.
COLORS = {"uncal": "#000000", "ts": "#0072B2", "vs": "#56B4E9", "hist": "#E69F00", "iso": "#CC79A7",
          "atc_ts": "#009E73", "oracle_ts": "#D55E00"}
BOOT_SEED = 0
N_BINS = 15

SOURCES = [
    {"id": "guo2017", "citation": "Guo, Pleiss, Sun, Weinberger. On Calibration of Modern Neural Networks. ICML 2017, PMLR 70:1321-1330.",
     "url": "https://proceedings.mlr.press/v70/guo17a.html", "status": "Peer-reviewed", "verified_on": "2026-12-16"},
    {"id": "ovadia2019", "citation": "Ovadia et al. Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. NeurIPS 2019.",
     "url": "https://arxiv.org/abs/1906.02530", "status": "Peer-reviewed", "verified_on": "2026-12-16"},
    {"id": "hendrycks2019", "citation": "Hendrycks, Dietterich. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR 2019.",
     "url": "https://arxiv.org/abs/1903.12261", "status": "Peer-reviewed", "verified_on": "2026-12-16"},
    {"id": "garg2022", "citation": "Garg, Balakrishnan, Lipton, Neyshabur, Sedghi. Leveraging Unlabeled Data to Predict Out-of-Distribution Performance. ICLR 2022.",
     "url": "https://arxiv.org/abs/2201.04234", "status": "Peer-reviewed", "verified_on": "2026-12-16"},
]

DEVIATIONS = [
    "Corruptions re-implemented without PIL/scikit-image/Wand: gaussian_blur via scipy.ndimage.gaussian_filter (mode='nearest', truncate=4.0, the skimage defaults); brightness via the closed form of the rgb2hsv/hsv2rgb round trip (unit test: within 1 uint8 level of colorsys); pixelate via a re-implementation of Pillow's BOX coefficient rule (unit test: bit-identical to Pillow on random images).",
    "Noise realisations come from a seeded numpy Generator, so corrupted images are not byte-identical to the released CIFAR-10-C .npy files; only 6 of the 19 CIFAR-10-C corruptions are used (gaussian_blur is one of CIFAR-10-C's 4 extra corruptions).",
    "Model is ResNet-20 depth with half width (8/16/32 channels, 1x1 projection shortcuts) trained 10 epochs on CPU, not the 200-epoch ResNet-20 of Ovadia et al.; accuracy is therefore lower than published ResNet-20 numbers.",
    "Random-crop padding is zero in normalised space (i.e. mean colour), not black.",
    "Equal-mass (adaptive) ECE bin edges are fixed from the full sample inside the bootstrap.",
    "Oracle TS is fitted in-sample on the full labeled target set (an optimistic upper reference).",
    "ATC-TS and Oracle-TS are transductive: they see the (unlabeled / labeled) evaluation inputs.",
]



def kendall_w(ranks: np.ndarray) -> float:
    """Kendall's coefficient of concordance for ranks of shape (m raters, n items), no tie correction."""
    m, n = ranks.shape
    r = ranks.sum(axis=0)
    s = ((r - r.mean()) ** 2).sum()
    return float(12 * s / (m**2 * (n**3 - n)))


def _versions() -> dict:
    import matplotlib
    import scipy
    import torch

    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()}


def analyze(out: Path, cfg, n_boot: int, registry_root: Path, report_dir: Path, commit: str, dirty: bool, log) -> Path:
    t0 = time.time()
    meta = json.loads((out / "train_meta.json").read_text())
    seeds = sorted(int(s) for s in meta["seeds"])
    failures: list[str] = [f"seed {d['seed']} not trained: {d['reason']}" for d in meta.get("skipped_seeds", [])]
    good = []
    for s in seeds:
        if meta["seeds"][str(s)]["test_acc"] < 0.5:
            failures.append(f"seed {s} excluded: test accuracy {meta['seeds'][str(s)]['test_acc']:.3f} < 0.5")
        else:
            good.append(s)
    seeds = good
    y_val = np.load(out / "logits" / "y_val.npy")
    y_test = np.load(out / "logits" / "y_test.npy")
    sets = ["clean"] + [f"{c}_{v}" for c in CORRUPTIONS for v in range(1, 6)]
    n = len(y_test)
    weights = bootstrap_weights(n, n_boot, BOOT_SEED)
    log(f"analysis: seeds {seeds}, {len(sets)} sets, B={n_boot}")

    point = {}  # (seed, method, set) -> metrics
    draws: dict[tuple[str, str], list[dict[str, np.ndarray]]] = {}
    params: dict[str, dict] = {}
    adapt: dict[str, dict] = {}
    rel_sets = ["clean"] + [f"{c}_5" for c in CORRUPTIONS]
    rel_pool: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    logits_sha: dict[str, str] = {}
    for s in seeds:
        d = out / "logits" / f"seed{s}"
        for f in sorted(d.glob("*.npy")):
            logits_sha[f"seed{s}/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
        zv = np.load(d / "val.npy")
        ts = TemperatureScaling().fit(zv, y_val)
        vs = VectorScaling().fit(zv, y_val)
        hb = HistogramBinning(N_BINS).fit(zv, y_val)
        iso = Isotonic().fit(zv, y_val)
        atc = ATCTemperature().fit(zv, y_val, ts.temperature)
        params[str(s)] = {"temperature": ts.temperature, "vector_scaling_w": vs.w.tolist(), "vector_scaling_b": vs.b.tolist(),
                          "atc_threshold": atc.threshold, "val_accuracy": atc.val_accuracy}
        adapt[str(s)] = {}
        for name in sets:
            z = np.load(d / f"{name}.npy")
            acc_hat, t_atc = atc.adapt(z)
            t_or = TemperatureScaling().fit(z, y_test).temperature
            probs = {"uncal": softmax(z), "ts": ts.predict_proba(z), "vs": vs.predict_proba(z), "hist": hb.predict_proba(z),
                     "iso": iso.predict_proba(z), "atc_ts": softmax(z / t_atc), "oracle_ts": softmax(z / t_or)}
            adapt[str(s)][name] = {"atc_estimated_accuracy": acc_hat, "true_accuracy": float((z.argmax(1) == y_test).mean()),
                                   "atc_temperature": t_atc, "oracle_temperature": t_or}
            for m, p in probs.items():
                br = bootstrap_metrics(p, y_test, weights, N_BINS)
                point[(s, m, name)] = br.point
                draws.setdefault((m, name), []).append(br.draws)
                if name in rel_sets:
                    e = per_example(p, y_test)
                    acc = rel_pool.setdefault((m, name), {"conf": [], "correct": []})
                    acc["conf"].append(e["conf"])
                    acc["correct"].append(e["correct"])
        log(f"analysis: seed {s} done (T={ts.temperature:.3f}) t={time.time() - t0:.0f}s")

    # Seed-mean bootstrap draws and summaries.
    mean_draws = {(m, name, k): np.mean([d[k] for d in draws[(m, name)]], axis=0) for (m, name) in draws for k in METRICS}
    summary = []
    for name in sets:
        corr, sev = ("clean", 0) if name == "clean" else (name.rsplit("_", 1)[0], int(name.rsplit("_", 1)[1]))
        for m in METHODS:
            for k in METRICS:
                vals = [point[(s, m, name)][k] for s in seeds]
                lo, hi = percentile_ci(mean_draws[(m, name, k)])
                per_seed_ci = [percentile_ci(d[k]) for d in draws[(m, name)]]
                summary.append({"set": name, "corruption": corr, "severity": sev, "method": m, "group": METHOD_GROUP[m], "metric": k,
                                "seed_mean": float(np.mean(vals)), "seed_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                "ci95_lo": lo, "ci95_hi": hi, "per_seed": vals, "per_seed_ci95": per_seed_ci})
    get = {(r["method"], r["set"], r["metric"]): r for r in summary}

    def diff(a: tuple, b: tuple, level: float = 0.95) -> dict:
        dd = mean_draws[a] - mean_draws[b]
        lo, hi = percentile_ci(dd, level)
        return {"estimate": get[a]["seed_mean"] - get[b]["seed_mean"], "ci_lo": lo, "ci_hi": hi, "level": level}

    hyp = {}
    # H1
    u, t = get[("uncal", "clean", "ece")], get[("ts", "clean", "ece")]
    rel = (u["seed_mean"] - t["seed_mean"]) / u["seed_mean"]
    rel_seeds = [(a - b) / a for a, b in zip(u["per_seed"], t["per_seed"])]
    d1 = diff(("uncal", "clean", "ece"), ("ts", "clean", "ece"))
    if rel <= 0.5:
        v1 = "falsified"
    elif d1["ci_lo"] > 0 and all(r > 0.5 for r in rel_seeds):
        v1 = "supported"
    else:
        v1 = "mixed"
    hyp["H1"] = {"verdict": v1, "relative_reduction_seed_mean": rel, "relative_reduction_per_seed": rel_seeds, "diff_uncal_minus_ts": d1,
                 "uncal_ece": u["seed_mean"], "ts_ece": t["seed_mean"]}
    # H2
    per = {}
    for c in CORRUPTIONS:
        dc = diff(("uncal", f"{c}_5", "ece"), ("ts", f"{c}_5", "ece"))
        dc["ts_significantly_better"] = dc["ci_lo"] > 0
        dc["ts_significantly_worse"] = dc["ci_hi"] < 0
        per[c] = dc
    n_better = sum(v["ts_significantly_better"] for v in per.values())
    hyp["H2"] = {"verdict": "falsified" if n_better >= 4 else "supported", "n_corruptions_ts_significantly_better": n_better, "per_corruption": per}
    # H3
    ranks, winners = [], {}
    for c in CORRUPTIONS:
        vals = np.array([get[(m, f"{c}_5", "ece")]["seed_mean"] for m in NON_ORACLE])
        ranks.append(vals.argsort().argsort() + 1)
        winners[c] = NON_ORACLE[int(vals.argmin())]
    w = kendall_w(np.array(ranks))
    hyp["H3"] = {"verdict": "falsified" if len(set(winners.values())) == 1 else "supported", "winners": winners,
                 "kendall_w": w, "ranks": {c: dict(zip(NON_ORACLE, map(int, r))) for c, r in zip(CORRUPTIONS, ranks)}}
    # H4
    per4 = {}
    for c in CORRUPTIONS:
        dc = diff(("ts", f"{c}_5", "ece"), ("ts", "clean", "ece"))
        dc["significant_increase"] = dc["ci_lo"] > 0
        per4[c] = dc
    k4 = sum(v["significant_increase"] for v in per4.values())
    hyp["H4"] = {"verdict": "supported" if k4 >= 5 else ("falsified" if k4 <= 3 else "mixed"), "n_significant": k4, "per_corruption": per4}
    # H5
    lvl = 1 - 0.05 / 6
    per5 = {}
    for c in CORRUPTIONS:
        dc = diff(("ts", f"{c}_5", "ece"), ("atc_ts", f"{c}_5", "ece"), lvl)
        dc["atc_significantly_better"] = dc["ci_lo"] > 0
        dc["gap_closed"] = ((get[("ts", f"{c}_5", "ece")]["seed_mean"] - get[("atc_ts", f"{c}_5", "ece")]["seed_mean"])
                            / max(1e-12, get[("ts", f"{c}_5", "ece")]["seed_mean"] - get[("oracle_ts", f"{c}_5", "ece")]["seed_mean"]))
        per5[c] = dc
    k5 = sum(v["atc_significantly_better"] for v in per5.values())
    ts_avg = np.mean([get[("ts", f"{c}_5", "ece")]["seed_mean"] for c in CORRUPTIONS])
    atc_avg = np.mean([get[("atc_ts", f"{c}_5", "ece")]["seed_mean"] for c in CORRUPTIONS])
    or_avg = np.mean([get[("oracle_ts", f"{c}_5", "ece")]["seed_mean"] for c in CORRUPTIONS])
    closure = float((ts_avg - atc_avg) / (ts_avg - or_avg)) if ts_avg != or_avg else float("nan")
    hyp["H5"] = {"verdict": "supported" if (k5 >= 4 and closure >= 0.5) else "falsified", "n_significant_bonferroni": k5,
                 "gap_closure_of_averages": closure, "per_corruption": per5,
                 "clean_cost_atc_minus_ts": diff(("atc_ts", "clean", "ece"), ("ts", "clean", "ece"))}
    log("verdicts: " + ", ".join(f"{h}={v['verdict']}" for h, v in hyp.items()))

    # Outputs: CSVs + figures in the report directory.
    res = report_dir / "results"
    res.mkdir(parents=True, exist_ok=True)
    with open(res / "summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["set", "corruption", "severity", "method", "group", "metric", "seed_mean", "seed_sd", "ci95_lo", "ci95_hi", "n_seeds"])
        for r in summary:
            wr.writerow([r["set"], r["corruption"], r["severity"], r["method"], r["group"], r["metric"],
                         f"{r['seed_mean']:.6f}", f"{r['seed_sd']:.6f}", f"{r['ci95_lo']:.6f}", f"{r['ci95_hi']:.6f}", len(seeds)])
    with open(res / "per_seed.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["seed", "set", "method", *METRICS])
        for (s, m, name), v in sorted(point.items()):
            wr.writerow([s, name, m, *[f"{v[k]:.6f}" for k in METRICS]])
    with open(res / "atc_estimates.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["seed", "set", "true_accuracy", "atc_estimated_accuracy", "atc_temperature", "oracle_temperature", "id_temperature"])
        for s in adapt:
            for name, a in adapt[s].items():
                wr.writerow([s, name, f"{a['true_accuracy']:.4f}", f"{a['atc_estimated_accuracy']:.4f}", f"{a['atc_temperature']:.4f}",
                             f"{a['oracle_temperature']:.4f}", f"{params[s]['temperature']:.4f}"])
    rel_curves = {}
    for (m, name), acc in rel_pool.items():
        rel_curves[f"{m}|{name}"] = reliability_curve(np.concatenate(acc["conf"]), np.concatenate(acc["correct"]), N_BINS)
    figures = _figures(get, rel_curves, adapt, res)

    versions = _versions()
    artifact = {
        "id": "EXP-004",
        "title": "Post-hoc calibration of trained CIFAR-10 ResNets under corruption shift",
        "domain": "AI reliability",
        "open_problems": ["Q-001", "Q-002"],
        "status": "Preliminary",
        "preregistration": "research/active/calibration-shift/PREREGISTRATION.md",
        "hypothesis": {
            "H1": "TS reduces clean ECE by > 50% vs uncalibrated.",
            "H2": "At severity 5, TS's ECE benefit over uncalibrated is not significant for >= 3 of 6 corruptions.",
            "H3": "The top-ranked non-oracle method by severity-5 ECE differs across corruption types.",
            "H4": "ID-fitted TS ECE at severity 5 exceeds clean TS ECE (significantly) for >= 5 of 6 corruptions.",
            "H5": "Label-free ATC-TS beats TS at severity 5 for >= 4 of 6 corruptions (Bonferroni) and closes >= 50% of the TS-to-oracle gap.",
        },
        "sources": SOURCES,
        "command": "python -m experiments.calibration.run --out <dir>",
        "git_commit": commit,
        "git_dirty_experiment_code": dirty,
        "versions": versions,
        "dataset": {"name": "CIFAR-10 (python version)", "url": CIFAR10_URL, "md5_published": CIFAR10_MD5, "md5_verified": meta["dataset_md5"],
                    "sha256": meta["dataset_sha256"], "split_seed": meta["split_seed"], "n_train": meta["n_train"], "n_val": meta["n_val"],
                    "n_test": int(n), "val_idx_sha256": meta["val_idx_sha256"]},
        "corruptions": {"source_url": SOURCE_URL, "source_commit": SOURCE_COMMIT, "source_file_sha256": SOURCE_SHA256,
                        "severity_params": {k: list(v) for k, v in SEVERITY_PARAMS.items()}, "seed": 1903,
                        "set_sha256_uint8": {k: v["sha256_uint8"] for k, v in meta.get("shift_sets", {}).items()}},
        "config": {"train": meta["config"], "methods": {m: METHOD_GROUP[m] for m in METHODS}, "ece_bins": N_BINS, "ace_bins": N_BINS,
                   "bootstrap": {"B": n_boot, "seed": BOOT_SEED, "type": "percentile, paired over test examples, same indices for all seeds/methods/sets"},
                   "nll_prob_clip": 1e-12},
        "seeds": seeds,
        "training": {s: {k: v for k, v in info.items()} for s, info in meta["seeds"].items()},
        "checkpoint_sha256": {s: info["checkpoint_sha256"] for s, info in meta["seeds"].items()},
        "logits_sha256": logits_sha,
        "fitted_parameters": params,
        "target_adaptation": adapt,
        "metrics_raw_per_seed": [{"seed": s, "method": m, "set": name, **v} for (s, m, name), v in sorted(point.items())],
        "summary": summary,
        "hypotheses": hyp,
        "reliability_pooled_over_seeds": rel_curves,
        "figures": figures,
        "deviations": DEVIATIONS,
        "failures": failures,
        "wall_time_seconds": {"training": float(sum(i["train_seconds"] for i in meta["seeds"].values())),
                              "corrupt_and_score": float(sum(v.get("score_seconds", v["corrupt_seconds"]) for v in meta.get("shift_sets", {}).values())),
                              "analysis": time.time() - t0},
        "limitations": "Half-width ResNet-20, 10 CPU epochs, 6 re-implemented corruptions, one dataset; bootstrap CIs cover test-sample noise only, seed spread is reported separately with few seeds.",
    }
    artifact = _finite_json(artifact)
    (res / "hypotheses.json").write_text(json.dumps(_finite_json(hyp), indent=2), encoding="utf-8")
    return _write_registry_record(artifact, registry_root, log)


def _finite_json(x):
    """Recursively convert numpy scalars to Python and non-finite floats to None (strict JSON)."""
    if isinstance(x, dict):
        return {str(k): _finite_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite_json(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _write_registry_record(artifact: dict, registry_root: Path, log) -> Path:
    """Write the write-once, content-addressed record via the lab registry (lab/registry.py)."""
    from lab.registry import Dataset, Registry

    reg = Registry(registry_root)
    ds = artifact["dataset"]
    with reg.run("EXP-004", title=artifact["title"], hypothesis="; ".join(f"{k}: {v}" for k, v in artifact["hypothesis"].items()),
                 open_problems=artifact["open_problems"], sources=[s["id"] for s in artifact["sources"]],
                 config=artifact["config"], seeds=artifact["seeds"],
                 datasets=[Dataset("cifar-10-python.tar.gz", "md5:" + ds["md5_verified"], ds["sha256"])],
                 packages=["torch", "numpy", "scipy", "matplotlib"]) as run:
        for r in artifact["summary"]:
            if r["metric"] in ("ece", "nll", "accuracy") and (r["set"] == "clean" or r["severity"] == 5):
                run.log_metric(f"{r['metric']}_seed_mean", r["seed_mean"], split=r["set"], method=r["method"],
                               ci95=[r["ci95_lo"], r["ci95_hi"]], seed_sd=r["seed_sd"])
        run.set_uncertainty("all_metrics", method="95% percentile bootstrap over test examples (paired, B in config) of the seed mean; plus sd across trained seeds",
                            n_seeds=len(artifact["seeds"]))
        for f in artifact["failures"]:
            run.note_failure(f)
        run.add_limitation(artifact["limitations"])
        for d in artifact["deviations"]:
            run.add_limitation("deviation: " + d)
        run.attach_result(artifact)
    log(f"registry record {run.path} sha256 {run.sha256}")
    assert run.path is not None
    return run.path


def _figures(get, rel_curves, adapt, res: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e5e5e5", "grid.linewidth": 0.6})
    names = []
    for metric, label in (("ece", "ECE (15 equal-width bins)"), ("ace", "Adaptive ECE (15 equal-mass bins)"), ("nll", "NLL"), ("brier", "Brier")):
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey=True)
        for ax, c in zip(axes.flat, CORRUPTIONS):
            for m in METHODS:
                rows = [get[(m, "clean" if v == 0 else f"{c}_{v}", metric)] for v in range(6)]
                y = [r["seed_mean"] for r in rows]
                err = np.maximum(0, np.array([[r["seed_mean"] - r["ci95_lo"] for r in rows], [r["ci95_hi"] - r["seed_mean"] for r in rows]]))  # point can sit outside a percentile CI (ECE bias)
                ls = "--" if m == "oracle_ts" else "-"
                ax.errorbar(range(6), y, yerr=err, color=COLORS[m], lw=2, ls=ls, marker="o", ms=4, capsize=2, label=LABELS[m])
            ax.set_title(c.replace("_", " "))
            ax.set_xticks(range(6), ["clean", "1", "2", "3", "4", "5"])
        for ax in axes[1]:
            ax.set_xlabel("corruption severity")
        for ax in axes[:, 0]:
            ax.set_ylabel(label)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
        fig.suptitle(f"{label} vs severity (seed mean, 95% bootstrap CI over test examples)")
        fig.tight_layout(rect=(0, 0.08, 1, 0.96))
        fn = f"{metric}_vs_severity.png"
        fig.savefig(res / fn, dpi=130)
        plt.close(fig)
        names.append(fn)
    # Reliability diagrams: clean vs severity 5.
    rel_methods = ("uncal", "ts", "atc_ts", "oracle_ts")
    cols = ["clean"] + [f"{c}_5" for c in CORRUPTIONS]
    fig, axes = plt.subplots(len(rel_methods), len(cols), figsize=(15, 8.6), sharex=True, sharey=True)
    centers = (np.arange(N_BINS) + 0.5) / N_BINS
    for i, m in enumerate(rel_methods):
        for j, name in enumerate(cols):
            ax = axes[i, j]
            rc = rel_curves[f"{m}|{name}"]
            acc = np.array(rc["accuracy"], dtype=float)
            cnt = np.array(rc["count"])
            ax.bar(centers, np.nan_to_num(acc), width=1 / N_BINS - 0.01, color=COLORS[m], alpha=0.85)
            ax.plot([0, 1], [0, 1], color="#888888", lw=1, ls=":")
            frac = cnt / cnt.sum()
            ax.plot(centers, frac, color="#444444", lw=1)
            if i == 0:
                ax.set_title(name.replace("_", " ").replace(" 5", " (sev 5)"), fontsize=8)
            if j == 0:
                ax.set_ylabel(LABELS[m], fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
    fig.suptitle("Reliability diagrams pooled over seeds: bars = accuracy per confidence bin; dotted = perfect calibration; line = share of examples per bin")
    fig.supxlabel("top-label confidence")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(res / "reliability_clean_vs_sev5.png", dpi=120)
    plt.close(fig)
    names.append("reliability_clean_vs_sev5.png")
    # ATC accuracy estimates.
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for s, d in adapt.items():
        xs = [v["true_accuracy"] for v in d.values()]
        ys = [v["atc_estimated_accuracy"] for v in d.values()]
        ax.scatter(xs, ys, s=12, alpha=0.7, label=f"seed {s}")
    ax.plot([0, 1], [0, 1], color="#888888", ls=":")
    ax.set_xlabel("true accuracy on set")
    ax.set_ylabel("ATC estimated accuracy (label-free)")
    ax.set_title("ATC accuracy estimates, all 31 sets")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(res / "atc_accuracy_estimates.png", dpi=130)
    plt.close(fig)
    names.append("atc_accuracy_estimates.png")
    return names
