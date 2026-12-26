"""Audit the original record or a fresh rerun without importing training code."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr, t


def audit(path):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest().startswith(path.stem.split("-")[-1])
    run = json.loads(data)
    assert run["status"] == "completed" and not run["failures"]
    rows = run["result"]["trials"]
    seeds = range(132600, 132640)
    assert len(rows) == 480 and len(run["datasets"]) == 80
    assert len(set(x["sha256"] for x in run["datasets"])) == 80
    index = {(r["seed"], r["family"], r["arm"]): r for r in rows}
    assert len(index) == len(rows)
    for r in rows:
        assert 0 <= r["correct"] <= 192 and r["epoch"] in range(5, 81, 5)
        assert 0 <= r["projection"] <= 1 + 1e-12
        assert all(0 <= r[k] < np.inf for k in ("variance", "nll", "val_nll"))
    sample = np.random.default_rng(132641).integers(40, size=(10000, 40))
    limits = []
    for f in ["same", "cross"]:
        print(f, "accuracy, mean projection, median V, mean NLL, median epoch, collapses")

        def col(arm, k):
            return np.array([index[i, f, arm][k] for i in seeds])

        for arm in ("plain8", "aligned8", "shuffled8", "detached8", "plain2", "MLP"):
            print(arm, *np.round([col(arm, "correct").mean() / 1.92,
                                  col(arm, "projection").mean(), np.median(col(arm, "variance")),
                                  col(arm, "nll").mean(), np.median(col(arm, "epoch")),
                                  (col(arm, "variance") == 0).sum()], 5))
        print("aligned minus baseline: mean pp, SD, t limits, bootstrap limits, wins/ties/losses")
        for b in ("plain8", "shuffled8", "detached8", "plain2"):
            d = (col("aligned8", "correct") - col(b, "correct")) / 1.92
            sd = d.std(ddof=1)
            half = t.isf(.00625, 39) * sd / np.sqrt(40)
            ci = [d.mean() - half, d.mean() + half]
            boot = np.quantile(d[sample].mean(1), [.00625, .99375])
            if b in ("plain8", "shuffled8"):
                u = run["uncertainty"][f"{f}_vs_{b}_pp"]
                np.testing.assert_allclose([d.mean(), *ci], [u["mean"], *u["ci"]], atol=1e-10)
                limits.append(ci)
            print(b, np.round([d.mean(), sd, *ci, *boot], 4),
                  (d > 0).sum(), (d == 0).sum(), (d < 0).sum())
        dv, df, da = [col("aligned8", k) - col("plain8", k)
                      for k in ("variance", "projection", "correct")]
        print("V up, V up with both down, Spearman", (dv > 0).sum(),
              ((dv > 0) & (df < 0) & (da < 0)).sum(), spearmanr(dv, da).statistic)
        print("exploratory: correct <= 55%, plain8, aligned8, detached8, plain2",
              [int((col(a, "correct") <= .55 * 192).sum())
               for a in ("plain8", "aligned8", "detached8", "plain2")])
    chance = [r["projection"] for r in rows if r["family"] == "cross"
              and r["arm"] == "plain8" and r["correct"] == 96]
    print("exploratory: exactly 50% cross plain8, n and projection range",
          len(chance), min(chance, default=None), max(chance, default=None))
    print("uniform threshold", "rejected" if min(u for _, u in limits) <= 2 else
          "supported" if min(l for l, _ in limits) > 2 else "inconclusive")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
