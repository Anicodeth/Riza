"""Reviewer g3 (round 1, revision): paired comparison of the three EXP-003 GAT code versions.

Run from the repository root:

    python -m experiments.replications.g3_exp003_paired_versions

Responds to PR #48 thread PRRT_kwDOWVg31s7FCHoa. The three EXP-003 records train GAT with the
same seeds on the same public split, so a version effect must be estimated per seed:
d_i = acc(version B, seed i) - acc(version A, seed i), over the seeds both records contain
(20 for Cora; 12 for Citeseer whenever v1 is involved, because v1 stopped after 12 Citeseer seeds).
The unpaired bootstrap in the first version of the g3 review ignored this pairing.

For each comparison: per-seed differences, mean(d), a percentile bootstrap interval of mean(d)
(B = 10000 resamples of seeds, numpy default_rng(0)), a paired t-interval, the paired t-test
p-value, Cohen's d_z, and Holm-Bonferroni over the family of 6 comparisons
({v2-v1, v3-v2, v3-v1} x {Cora, Citeseer}). Analysis only: no training. Units are accuracy points.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from lab.io import ROOT
from lab.registry import Registry

RUNS = Path("experiments/runs/2026-12-16")
VERSIONS = {
    "v1": ("EXP-003-c40d27b6b3f7f216.json", "c40d27b6b3f7f216efa184c7d05e683c5230286b71426a9e52dfcdc038f13f3a"),
    "v2": ("EXP-003-5bf104ea814b9886.json", None),
    "v3": ("EXP-003-34e478592cff9c4c.json", "34e478592cff9c4c12bd3eb6f0a3e3c67d45088ae3b38a52bab2799aa6a94d52"),
}
COMPARISONS = [("v2", "v1", "attention biases restored"), ("v3", "v2", "per-head input-dropout masks"),
               ("v3", "v1", "both changes")]
DATASETS = ["cora", "citeseer"]
N_BOOT, BOOT_SEED = 10000, 0


def load(version: str) -> tuple[dict, str]:
    name, expected = VERSIONS[version]
    raw = (ROOT / RUNS / name).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if not sha.startswith(name.split("-")[2][:16]) or (expected and sha != expected):
        raise SystemExit(f"{name}: sha256 mismatch")
    return json.loads(raw), sha


def gat_acc(record: dict, dataset: str) -> dict[int, float]:
    return {r["seed"]: 100 * r["test_acc"] for r in record["result"]["runs"]
            if r["model"] == "gat" and r["dataset"] == dataset}


def paired(b: dict[int, float], a: dict[int, float]) -> dict:
    seeds = sorted(set(a) & set(b))
    d = np.array([b[s] - a[s] for s in seeds])
    n = d.size
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, n, (N_BOOT, n))].mean(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    sd = d.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    t = stats.ttest_rel([b[s] for s in seeds], [a[s] for s in seeds])
    return {"seeds": seeds, "n": n, "d": [float(x) for x in d], "mean_d": float(d.mean()),
            "sd_d": float(sd), "boot_ci95": [float(lo), float(hi)],
            "t_ci95": [float(d.mean() - half), float(d.mean() + half)],
            "t": float(t.statistic), "p": float(t.pvalue), "d_z": float(d.mean() / sd)}


def holm(ps: list[float], alpha: float = 0.05) -> list[dict]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out, running, stop = [None] * m, 0.0, False
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * ps[i]))
        reject = not stop and ps[i] <= alpha / (m - k)
        stop = stop or not reject
        out[i] = {"p_holm": running, "reject_at_0.05": reject}
    return out


def main() -> Path:
    records = {v: load(v) for v in VERSIONS}
    registry = Registry(ROOT)
    with registry.run("EXP-003-paired-versions-g3", hypothesis="R-002",
                      title="Reviewer g3: paired per-seed comparison of EXP-003 GAT code versions",
                      sources=["velickovic2018"],
                      config={"inputs": {v: {"path": (RUNS / VERSIONS[v][0]).as_posix(), "sha256": records[v][1]}
                                         for v in VERSIONS},
                              "comparisons": [f"{b}-{a}" for b, a, _ in COMPARISONS], "datasets": DATASETS,
                              "n_boot": N_BOOT, "boot_rng_seed": BOOT_SEED, "family": "6 comparisons, Holm",
                              "method": __doc__},
                      packages=["numpy", "scipy"]) as run:
        rows = []
        for ds in DATASETS:
            for b, a, label in COMPARISONS:
                res = paired(gat_acc(records[b][0], ds), gat_acc(records[a][0], ds))
                rows.append({"dataset": ds, "comparison": f"{b}-{a}", "change": label, **res})
                run.set_uncertainty(f"gat/{ds}/{b}-{a}/paired_diff_pct", n=res["n"], mean=res["mean_d"],
                                    sd=res["sd_d"], ci95_low=res["boot_ci95"][0], ci95_high=res["boot_ci95"][1],
                                    t_ci95_low=res["t_ci95"][0], t_ci95_high=res["t_ci95"][1],
                                    method=f"paired percentile bootstrap over seeds, B={N_BOOT}, rng 0; paired t")
        for row, h in zip(rows, holm([r["p"] for r in rows])):
            row.update(h)
        run.attach_result({"comparisons": rows})
        run.add_limitation("Paired over common seeds only; Citeseer comparisons with v1 use 12 seeds. "
                           "Tests are on the same 1000 test nodes, so seed is the only replicated unit.")
    for r in rows:
        print(f"{r['dataset']:8s} {r['comparison']} n={r['n']:2d} mean={r['mean_d']:+.3f} "
              f"boot=[{r['boot_ci95'][0]:+.3f}, {r['boot_ci95'][1]:+.3f}] "
              f"t=[{r['t_ci95'][0]:+.3f}, {r['t_ci95'][1]:+.3f}] p={r['p']:.4f} "
              f"p_holm={r['p_holm']:.4f} reject={r['reject_at_0.05']} d_z={r['d_z']:+.2f}")
    print(run.path, run.sha256)
    return run.path


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
