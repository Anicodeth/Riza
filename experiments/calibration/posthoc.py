"""EXP-004 POST HOC seed-level re-analysis (round-1 review of publications/calibration-under-shift).

Everything here is post hoc: it was requested by reviewers after the results were known and is
not part of the pre-registered analysis. Part A works only from the registered EXP-004 run record
(raw per-seed metrics, pooled reliability curves, ATC estimates). Part B (optional) uses
per-example logits re-created by re-running the pipeline; it is only used when every logit file's
sha256 equals the one in the registered record, i.e. when the re-run reproduced the original
networks bit for bit.

    python -m experiments.calibration.posthoc --out <dir> [--logits <exp004 out dir>]
    (WARNING: without --registry-root, the run record is appended to THIS repository's lab registry)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from .analysis import CORRUPTIONS, METHODS, NON_ORACLE, kendall_w

ROOT = Path(__file__).resolve().parents[2]
RECORD = "experiments/runs/2026-12-16/EXP-004-98ac2c40e2756f1e.json"
N_BINS = 15
SEV5 = [f"{c}_5" for c in CORRUPTIONS]


def load_record(root: Path, rel: str = RECORD) -> tuple[dict, str]:
    """Load the registered run record after checking its bytes against the registry index."""
    index = [json.loads(l) for l in (root / "experiments/registry.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    entry = next(e for e in index if e["path"] == rel)
    data = (root / rel).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"{rel}: sha256 {digest} does not match registry {entry['sha256']}")
    return json.loads(data), digest


def t_interval(x: np.ndarray, level: float = 0.95) -> dict:
    """Mean, one-sample t interval (df = n-1) and two-sided p-value against 0."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.5 + level / 2, n - 1))
    p = float(2 * stats.t.sf(abs(m) / se, n - 1)) if se > 0 else 0.0
    return {"mean": m, "sd": sd, "n": n, "df": n - 1, "level": level, "t_crit": tcrit,
            "lo": m - tcrit * se, "hi": m + tcrit * se, "p_two_sided": p, "values": x.tolist(),
            "all_same_sign": bool(np.all(x > 0) or np.all(x < 0))}


def per_seed_table(record: dict) -> dict:
    out: dict = {}
    for r in record["result"]["metrics_raw_per_seed"]:
        out[(int(r["seed"]), r["method"], r["set"])] = r
    return out


def seed_level(record: dict) -> dict:
    """Seed-level paired analyses of H1, H2, H4, H5 and per-seed H3 winners (POST HOC)."""
    ps = per_seed_table(record)
    seeds = sorted({k[0] for k in ps})
    e = lambda m, s, seed: ps[(seed, m, s)]["ece"]  # noqa: E731
    res: dict = {"seeds": seeds, "unit": "trained network (n = 3, df = 2, t_crit(95%) = 4.30)"}
    # H1
    red = np.array([1 - e("ts", "clean", s) / e("uncal", "clean", s) for s in seeds])
    diff = np.array([e("uncal", "clean", s) - e("ts", "clean", s) for s in seeds])
    u = np.mean([e("uncal", "clean", s) for s in seeds])
    t = np.mean([e("ts", "clean", s) for s in seeds])
    res["H1"] = {"relative_reduction_ratio_of_means": float(1 - t / u), "relative_reduction_mean_of_seeds": float(red.mean()),
                 "relative_reduction_t95": t_interval(red), "diff_uncal_minus_ts_t95": t_interval(diff)}
    # H2, H4
    res["H2"] = {c: t_interval(np.array([e("uncal", f"{c}_5", s) - e("ts", f"{c}_5", s) for s in seeds])) for c in CORRUPTIONS}
    res["H4"] = {c: t_interval(np.array([e("ts", f"{c}_5", s) - e("ts", "clean", s) for s in seeds])) for c in CORRUPTIONS}
    # H5 part 1 with Bonferroni level, part 2 per seed, clean cost
    lvl = 1 - 0.05 / 6
    res["H5_part1"] = {c: t_interval(np.array([e("ts", f"{c}_5", s) - e("atc_ts", f"{c}_5", s) for s in seeds]), lvl) for c in CORRUPTIONS}
    closure = {}
    for s in seeds:
        ts_ = np.array([e("ts", f"{c}_5", s) for c in CORRUPTIONS])
        at_ = np.array([e("atc_ts", f"{c}_5", s) for c in CORRUPTIONS])
        or_ = np.array([e("oracle_ts", f"{c}_5", s) for c in CORRUPTIONS])
        closure[str(s)] = {"ratio_of_averages": float((ts_.mean() - at_.mean()) / (ts_.mean() - or_.mean())),
                           "mean_of_ratios": float(np.mean((ts_ - at_) / (ts_ - or_)))}
    ts_m = np.array([np.mean([e("ts", f"{c}_5", s) for s in seeds]) for c in CORRUPTIONS])
    at_m = np.array([np.mean([e("atc_ts", f"{c}_5", s) for s in seeds]) for c in CORRUPTIONS])
    or_m = np.array([np.mean([e("oracle_ts", f"{c}_5", s) for s in seeds]) for c in CORRUPTIONS])
    ratios = (ts_m - at_m) / (ts_m - or_m)
    res["H5_part2"] = {"ratio_of_averages_seed_mean": float((ts_m.mean() - at_m.mean()) / (ts_m.mean() - or_m.mean())),
                       "mean_of_per_corruption_ratios": float(ratios.mean()), "median_of_per_corruption_ratios": float(np.median(ratios)),
                       "per_corruption": dict(zip(CORRUPTIONS, ratios.tolist())), "per_seed": closure}
    res["H5_clean_cost_atc_minus_ts"] = t_interval(np.array([e("atc_ts", "clean", s) - e("ts", "clean", s) for s in seeds]))
    # H3 per seed
    winners, ranks_all, ranks_no_atc = {}, [], []
    for c in CORRUPTIONS:
        winners[c] = {str(s): min(NON_ORACLE, key=lambda m: e(m, f"{c}_5", s)) for s in seeds}
        vals = np.array([np.mean([e(m, f"{c}_5", s) for s in seeds]) for m in NON_ORACLE])
        ranks_all.append(vals.argsort().argsort() + 1)
        sub = [m for m in NON_ORACLE if m != "atc_ts"]
        v2 = np.array([np.mean([e(m, f"{c}_5", s) for s in seeds]) for m in sub])
        ranks_no_atc.append(v2.argsort().argsort() + 1)
    res["H3"] = {"per_seed_winners": winners, "kendall_w_all_non_oracle": kendall_w(np.array(ranks_all)),
                 "kendall_w_without_atc_ts": kendall_w(np.array(ranks_no_atc))}
    # seed sd for severity-5 tables
    res["sev5_ece_mean_sd"] = {m: {c: [float(np.mean([e(m, f"{c}_5", s) for s in seeds])), float(np.std([e(m, f"{c}_5", s) for s in seeds], ddof=1))]
                                   for c in CORRUPTIONS} for m in METHODS}
    return res


def reliability_analysis(record: dict, n_per_seed: int = 10000, n_sim: int = 2000, seed: int = 0) -> dict:
    """Signed gap, ECE noise floor and a debiased calibration error from pooled reliability curves.

    The pooled curves (3 seeds x 10k examples) store count, mean confidence and accuracy per
    equal-width bin. Noise floor: draw n_per_seed confidences from the pooled histogram (each draw
    takes its bin's mean confidence, so within-bin spread is ignored), draw labels that are
    perfectly calibrated (correct ~ Bernoulli(conf)), and compute plug-in 15-bin ECE. Debiased
    estimate: Kumar et al. (2019)-style per-bin correction of the squared gap,
    sum_b w_b [(acc_b - conf_b)^2 - acc_b (1 - acc_b) / (n_b - 1)], reported as an RMS error.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for key, curve in record["result"]["reliability_pooled_over_seeds"].items():
        cnt = np.array(curve["count"], dtype=float)
        conf = np.array([c if c is not None else 0.0 for c in curve["confidence"]])
        acc = np.array([a if a is not None else 0.0 for a in curve["accuracy"]])
        n = cnt.sum()
        w = cnt / n
        ece = float(np.sum(w * np.abs(acc - conf)))
        signed = float(np.sum(w * (conf - acc)))
        nb = np.maximum(cnt, 2)
        sq = float(np.sum(w * ((acc - conf) ** 2 - acc * (1 - acc) / (nb - 1))))
        p = w / w.sum()
        sims = np.empty(n_sim)
        for i in range(n_sim):
            b = rng.choice(N_BINS, size=n_per_seed, p=p)
            cf = conf[b]
            y = rng.random(n_per_seed) < cf
            gap = np.bincount(b, weights=cf - y, minlength=N_BINS)
            sims[i] = np.abs(gap).sum() / n_per_seed
        out[key] = {"ece_pooled": ece, "signed_gap_pooled": signed, "ece_minus_abs_signed_gap": ece - abs(signed),
                    "debiased_sq_ce": sq, "debiased_rms_ce": float(np.sqrt(max(sq, 0.0))),
                    "noise_floor_mean": float(sims.mean()), "noise_floor_sd": float(sims.std(ddof=1)),
                    "noise_floor_p95": float(np.quantile(sims, 0.95))}
    return out


def atc_table(record: dict) -> dict:
    ta = record["result"]["target_adaptation"]
    rows = {}
    for s, sets in ta.items():
        for name in ["clean", *SEV5]:
            a = sets[name]
            rows[f"{s}|{name}"] = {"true_accuracy": a["true_accuracy"], "atc_estimate": a["atc_estimated_accuracy"],
                                   "error": a["atc_estimated_accuracy"] - a["true_accuracy"],
                                   "atc_temperature": a["atc_temperature"], "oracle_temperature": a["oracle_temperature"],
                                   "id_temperature": record["result"]["fitted_parameters"][s]["temperature"]}
    return rows


# --------------------------------------------------------------------------- Part B (logits)

def verify_logits(logits_dir: Path, record: dict, hashes: dict | None = None) -> dict:
    """Per seed: 'identical' (every logit file matches the registered sha256), 'missing' or 'different'.

    If ``hashes`` is given, every recomputed per-file sha256 is stored in it ({"seed11/val.npy": ...}),
    so the run record carries the evidence and not only the verdict.
    """
    want = record["result"]["logits_sha256"]
    status: dict = {}
    if hashes is not None:
        for rel in want:
            f = logits_dir / rel
            if f.exists():
                hashes[rel] = hashlib.sha256(f.read_bytes()).hexdigest()
    needed = {"val.npy", "clean.npy", *(f"{x}.npy" for x in SEV5)}
    for s in record["result"]["seeds"]:
        files = {rel: sha for rel, sha in want.items() if rel.startswith(f"seed{s}/") and rel.split("/", 1)[1] in needed}
        present = [rel for rel in files if (logits_dir / rel).exists()]
        if not present:
            status[str(s)] = "missing"
        elif len(present) < len(files):
            status[str(s)] = "incomplete"
        elif all(hashlib.sha256((logits_dir / rel).read_bytes()).hexdigest() == sha for rel, sha in files.items()):
            status[str(s)] = "identical"
        else:
            status[str(s)] = "different"
    return status


def regenerate_logits(ckpt_dir: Path, out_logits: Path, record: dict, threads: int = 3) -> dict:
    """Re-create val/clean/severity-5 logits from re-trained checkpoints whose sha256 matches the record.

    Returns per seed 'checkpoint-identical' (logits written), 'checkpoint-different' or 'missing'.
    """
    import torch

    from .corruptions import corrupt
    from .data import load_cifar10, split_train_val
    from .models import ResNetCifar
    from .run import CORRUPTION_SEED, N_VAL, SPLIT_SEED
    from .train import TrainConfig, predict_logits

    torch.set_num_threads(threads)
    want = record["result"]["checkpoint_sha256"]
    cfg = TrainConfig(**record["result"]["config"]["train"])
    status: dict = {}
    todo = []
    for s in record["result"]["seeds"]:
        ck = ckpt_dir / f"seed{s}.pt"
        if not ck.exists():
            status[str(s)] = "missing"
        elif hashlib.sha256(ck.read_bytes()).hexdigest() != want[str(s)]:
            status[str(s)] = "checkpoint-different"
        else:
            status[str(s)] = "checkpoint-identical"
            todo.append(s)
    if not todo:
        return status
    data = load_cifar10(ROOT / "data-cache")
    _, va = split_train_val(len(data.y_train), N_VAL, SPLIT_SEED)
    out_logits.mkdir(parents=True, exist_ok=True)
    np.save(out_logits / "y_val.npy", data.y_train[va])
    np.save(out_logits / "y_test.npy", data.y_test)
    models = {}
    for s in todo:
        m = ResNetCifar(cfg.depth, cfg.width).to(memory_format=torch.channels_last)
        m.load_state_dict(torch.load(ckpt_dir / f"seed{s}.pt", weights_only=True))
        models[s] = m
        (out_logits / f"seed{s}").mkdir(exist_ok=True)
        np.save(out_logits / f"seed{s}" / "val.npy", predict_logits(m, data.x_train[va]))
        np.save(out_logits / f"seed{s}" / "clean.npy", predict_logits(m, data.x_test))
    for c in CORRUPTIONS:
        xc = corrupt(data.x_test, c, 5, CORRUPTION_SEED)
        for s in todo:
            np.save(out_logits / f"seed{s}" / f"{c}_5.npy", predict_logits(models[s], xc))
    return status


def per_example_analysis(logits_dir: Path, record: dict, b_seed_level: int = 10000, seed: int = 1,
                         seeds: list[int] | None = None) -> dict:
    """Hierarchical bootstrap (seeds, then examples), extra label-free baselines, signed gaps.

    Requires the bit-identical logits (checked by the caller). Methods are re-fitted exactly as in
    analysis.py, so the per-seed point metrics must reproduce the registered ones (checked).
    """
    from .calibrators import ATCTemperature, Isotonic, TemperatureScaling, temperature_for_confidence
    from .metrics import bootstrap_weights, equal_width_bins, metrics_from_sums, softmax, stat_matrix

    seeds = seeds or [int(s) for s in record["result"]["seeds"]]
    y_val = np.load(logits_dir / "y_val.npy")
    y = np.load(logits_dir / "y_test.npy")
    n = len(y)
    rng = np.random.default_rng(seed)
    w_ex = bootstrap_weights(n, 2000, seed)  # example-level draws reused inside the hierarchy
    out: dict = {"extra_label_free": {}, "hierarchical": {}, "signed_gap_per_seed": {}, "reproduced_point_ece": {}}
    sums: dict = {}
    stats_keep: dict = {}
    bins_keep: dict = {}
    for s in seeds:
        d = logits_dir / f"seed{s}"
        zv = np.load(d / "val.npy")
        ts = TemperatureScaling().fit(zv, y_val)
        iso = Isotonic().fit(zv, y_val)
        atc = ATCTemperature().fit(zv, y_val, ts.temperature)
        pv = softmax(zv / ts.temperature)
        # ATC-NE: negative-entropy score, threshold fitted the same way as ATC-MC.
        ent_v = (pv * np.log(np.clip(pv, 1e-12, None))).sum(1)
        acc_v = float((zv.argmax(1) == y_val).mean())
        thr_ne = float(np.quantile(ent_v, 1 - acc_v))
        for name in ["clean", *SEV5]:
            z = np.load(d / f"{name}.npy")
            pt = softmax(z / ts.temperature)
            true_acc = float((z.argmax(1) == y).mean())
            est_mc, t_mc = atc.adapt(z)
            est_ne = float(((pt * np.log(np.clip(pt, 1e-12, None))).sum(1) > thr_ne).mean())
            est_ac = float(pt.max(1).mean())  # average confidence: the trivial estimator
            t_ne = temperature_for_confidence(z, est_ne)
            out["extra_label_free"][f"{s}|{name}"] = {"true_accuracy": true_acc, "atc_mc_estimate": est_mc, "atc_ne_estimate": est_ne,
                                                      "average_confidence_estimate": est_ac, "atc_ne_temperature": t_ne}
            probs = {"uncal": softmax(z), "ts": pt, "iso": iso.predict_proba(z), "atc_ts": softmax(z / t_mc),
                     "atc_ne_ts": softmax(z / t_ne), "oracle_ts": softmax(z / TemperatureScaling().fit(z, y).temperature)}
            for m, p in probs.items():
                S = stat_matrix(p, y, N_BINS)
                sums[(s, m, name)] = w_ex @ S  # (B_ex, k)
                stats_keep[(s, m, name)] = S
                bins_keep[(s, m, name)] = equal_width_bins(p.max(1), N_BINS)
                point = metrics_from_sums(S.sum(0), n, N_BINS)
                out["reproduced_point_ece"][f"{s}|{m}|{name}"] = float(point["ece"])
                conf = p.max(1)
                out["signed_gap_per_seed"][f"{s}|{m}|{name}"] = float(conf.mean() - (p.argmax(1) == y).mean())
    if len(seeds) < 3:
        out["hierarchical"] = {"skipped": f"only seeds {seeds} have bit-identical logits; a seed-level bootstrap needs all 3"}
        out["example_level_H5_B10000"] = {"skipped": "needs all 3 seeds"}
        _debiased(out, stats_keep, bins_keep, seeds, n)
        _maxdiff(out, record, seeds)
        return out
    # Hierarchical bootstrap: resample 3 seeds with replacement, then one example-level draw per
    # sampled seed; statistic = mean over the sampled seeds of the paired difference.
    b = b_seed_level
    seed_idx = rng.integers(0, len(seeds), (b, len(seeds)))
    # One example-weight draw per replicate, shared by every sampled network: the networks were
    # scored on the same test images, so their test-sampling errors are correlated.
    ex_idx = np.repeat(rng.integers(0, w_ex.shape[0], (b, 1)), len(seeds), axis=1)

    def ece_draws(m: str, name: str) -> np.ndarray:
        arr = np.stack([metrics_from_sums(sums[(s, m, name)], n, N_BINS)["ece"] for s in seeds])  # (n_seeds, B_ex)
        return arr[seed_idx, ex_idx].mean(1)

    def summarize(dr: np.ndarray, level: float = 0.95) -> dict:
        a = (1 - level) / 2
        lo, hi = np.quantile(dr, [a, 1 - a])
        return {"lo": float(lo), "hi": float(hi), "level": level, "frac_positive": float((dr > 0).mean())}

    h = out["hierarchical"]
    h["note"] = ("Percentile intervals of the seed-mean paired difference under a two-stage bootstrap: seeds resampled with "
                 f"replacement (n = {len(seeds)}), then one test-example draw shared by all sampled networks. With 3 seeds the seed stage has only 10 distinct "
                 "multisets, so these intervals are coarse and optimistic; read them with the t-intervals.")
    h["H2_uncal_minus_ts"] = {c: summarize(ece_draws("uncal", f"{c}_5") - ece_draws("ts", f"{c}_5")) for c in CORRUPTIONS}
    h["H4_ts_sev5_minus_clean"] = {c: summarize(ece_draws("ts", f"{c}_5") - ece_draws("ts", "clean")) for c in CORRUPTIONS}
    h["H5_ts_minus_atc_bonferroni"] = {c: summarize(ece_draws("ts", f"{c}_5") - ece_draws("atc_ts", f"{c}_5"), 1 - 0.05 / 6) for c in CORRUPTIONS}
    h["H1_uncal_minus_ts_clean"] = summarize(ece_draws("uncal", "clean") - ece_draws("ts", "clean"))
    h["atc_ne_minus_atc_mc_sev5"] = {c: summarize(ece_draws("atc_ne_ts", f"{c}_5") - ece_draws("atc_ts", f"{c}_5")) for c in CORRUPTIONS}
    h["seed_mean_ece_atc_ne_sev5"] = {c: float(np.mean([out["reproduced_point_ece"][f"{s}|atc_ne_ts|{c}_5"] for s in seeds])) for c in CORRUPTIONS}
    # Example-level (conditional on the 3 networks) Bonferroni intervals for H5 part 1 with
    # B = 10000, in chunks, to remove the Monte Carlo instability of the B = 1000 tails.
    chunks = []
    for k in range(5):
        wk = bootstrap_weights(n, 2000, 100 + k)
        per = []
        for c in CORRUPTIONS:
            dd = np.mean([metrics_from_sums(wk @ stats_keep[(s, "ts", f"{c}_5")], n, N_BINS)["ece"]
                          - metrics_from_sums(wk @ stats_keep[(s, "atc_ts", f"{c}_5")], n, N_BINS)["ece"] for s in seeds], axis=0)
            per.append(dd)
        chunks.append(np.stack(per))
    allc = np.concatenate(chunks, axis=1)
    out["example_level_H5_B10000"] = {c: summarize(allc[i], 1 - 0.05 / 6) for i, c in enumerate(CORRUPTIONS)}
    _debiased(out, stats_keep, bins_keep, seeds, n)
    _maxdiff(out, record, seeds)
    return out


def _debiased(out: dict, stats_keep: dict, bins_keep: dict, seeds: list[int], n: int) -> None:
    """Per-seed debiased (Kumar et al. 2019 style) RMS calibration error, 15 equal-width bins.

    An L2 quantity (root of a debiased mean squared bin gap), not on the ECE (L1) scale. Bin
    membership comes from each example's equal-width bin index.
    """
    deb = {}
    for s in seeds:
        for m in ("uncal", "ts", "atc_ts", "oracle_ts"):
            for name in ["clean", *SEV5]:
                S = stats_keep[(s, m, name)]
                corr, gap_cols = S[:, 0], S[:, 3:3 + N_BINS]
                member = bins_keep[(s, m, name)][:, None] == np.arange(N_BINS)[None, :]
                cnt = member.sum(0).astype(float)
                gsum = gap_cols.sum(0)
                acc_b = np.where(cnt > 0, (member * corr[:, None]).sum(0) / np.maximum(cnt, 1), 0)
                wb = cnt / n
                sq = float(np.sum(wb * ((gsum / np.maximum(cnt, 1)) ** 2 - acc_b * (1 - acc_b) / np.maximum(cnt - 1, 1))))
                deb[f"{s}|{m}|{name}"] = {"debiased_sq": sq, "debiased_rms": float(np.sqrt(max(sq, 0.0)))}
    out["debiased_per_seed"] = deb


def _maxdiff(out: dict, record: dict, seeds: list[int]) -> None:
    """Reproduction check: re-fitted per-seed ECE vs the registered values."""
    ps = per_seed_table(record)
    maxdiff = max(abs(out["reproduced_point_ece"][f"{s}|{m}|{name}"] - ps[(s, m, name)]["ece"])
                  for s in seeds for m in ("uncal", "ts", "iso", "atc_ts", "oracle_ts") for name in ["clean", *SEV5])
    out["max_abs_diff_vs_registered_ece"] = float(maxdiff)


def main(argv: list[str] | None = None) -> int:
    from lab.registry import Registry

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="directory for CSV/JSON outputs")
    ap.add_argument("--logits", type=Path, default=None, help="optional re-run output dir (with logits/) for Part B")
    ap.add_argument("--checkpoints", type=Path, default=None,
                    help="optional dir of re-trained seed<k>.pt; checkpoints matching the registered sha256 are used to re-create the "
                         "val/clean/severity-5 logits (written to data-cache/exp004-posthoc/logits) for Part B")
    ap.add_argument("--registry-root", type=Path, default=ROOT)
    ap.add_argument("--n-sim", type=int, default=2000)
    ap.add_argument("--b-hier", type=int, default=10000)
    args = ap.parse_args(argv)
    record, digest = load_record(ROOT)
    t0 = time.time()
    with Registry(args.registry_root).run(
        "EXP-004", title="EXP-004 POST HOC seed-level re-analysis (round-1 review)",
        hypothesis="POST HOC, not pre-registered: seed-level robustness of H1-H5; ECE noise floor; signed gap",
        open_problems=["Q-001", "Q-002"], sources=["guo2017", "ovadia2019", "kumar2019"],
        config={"analysis": "seed-level-posthoc", "input_record": {"path": RECORD, "sha256": digest},
                "checkpoints_dir_given": args.checkpoints is not None,
                "n_sim": args.n_sim, "b_hier": args.b_hier, "logits_dir_given": args.logits is not None},
        seeds=record["result"]["seeds"], packages=["numpy", "scipy"],
    ) as run:
        result = {"posthoc": True, "input_record": {"path": RECORD, "sha256": digest},
                  "seed_level": seed_level(record), "reliability": reliability_analysis(record, n_sim=args.n_sim),
                  "atc": atc_table(record)}
        if args.checkpoints is not None:
            regen = ROOT / "data-cache" / "exp004-posthoc"  # gitignored; logits are hashed, never committed
            result["rerun_checkpoints_vs_registered"] = regenerate_logits(args.checkpoints, regen / "logits", record)
            args.logits = regen
        if args.logits is not None:
            recomputed: dict = {}
            status = verify_logits(args.logits / "logits", record, recomputed)
            result["rerun_logits_vs_registered"] = status
            result["rerun_logits_recomputed_sha256"] = recomputed
            ok = [int(s) for s, v in status.items() if v == "identical"]
            for s, v in status.items():
                if v != "identical":
                    run.note_failure(f"seed {s}: re-run logits {v}; excluded from Part B", seed=int(s))
            if ok:
                result["per_example"] = per_example_analysis(args.logits / "logits", record, args.b_hier, seeds=ok)
        run.add_limitation("POST HOC analysis requested in review; n = 3 trained networks, so seed-level tests have df = 2.")
        run.attach_result(json.loads(json.dumps(result, default=float)))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "posthoc.json").write_text(json.dumps(run.record["result"], indent=2), encoding="utf-8")
    _write_csvs(run.record["result"], args.out)
    print(f"registry record {run.path} ({time.time() - t0:.0f}s)")
    return 0


def _write_csvs(res: dict, out: Path) -> None:
    sl = res["seed_level"]
    with open(out / "seed_level_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "corruption", "per_seed_values_pp", "mean_pp", "sd_pp", "level", "t_lo_pp", "t_hi_pp", "p_two_sided", "all_same_sign"])
        for test in ("H2", "H4", "H5_part1"):
            for c, r in sl[test].items():
                w.writerow([test, c, " ".join(f"{v * 100:.2f}" for v in r["values"]), f"{r['mean'] * 100:.2f}", f"{r['sd'] * 100:.2f}",
                            f"{r['level']:.4f}", f"{r['lo'] * 100:.2f}", f"{r['hi'] * 100:.2f}", f"{r['p_two_sided']:.4f}", r["all_same_sign"]])
    with open(out / "reliability_floor.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method|set", "ece_pooled_pct", "signed_gap_pct", "debiased_rms_ce_pct", "noise_floor_mean_pct", "noise_floor_sd_pct"])
        for k, r in sorted(res["reliability"].items()):
            w.writerow([k, f"{r['ece_pooled'] * 100:.3f}", f"{r['signed_gap_pooled'] * 100:.3f}", f"{r['debiased_rms_ce'] * 100:.3f}",
                        f"{r['noise_floor_mean'] * 100:.3f}", f"{r['noise_floor_sd'] * 100:.3f}"])


if __name__ == "__main__":
    raise SystemExit(main())
