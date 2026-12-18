"""Recompute EXP-012 decision and descriptive tables from the registered run. No fitting."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

SCORES = ["ens_mi", "ens_entropy", "single_ts_entropy", "ens_maxprob", "single_ts_maxprob", "single_entropy"]
CONTRASTS = dict(d1=("ens_mi", "single_ts_entropy", .05), d2=("ens_mi", "ens_entropy", 0.))

path = Path(sys.argv[1])
assert hashlib.sha256(path.read_bytes()).hexdigest().startswith(path.stem.split("-")[-1])
data = json.loads(path.read_text())
assert data["experiment_id"] == "EXP-012"
print("status", data["status"], "failures", data.get("failures"))
rows = [json.loads(s) for s in data["result"]["rows_jsonl"].splitlines()]
assert [r["seed"] for r in rows] == data["seeds"] and len(rows) == 40
metric = {(m["seed"], m["name"]): m["value"] for m in data["metrics"]}


def col(f):
    return np.array([f(r) if f(r) is not None else np.nan for r in rows], dtype=float)


for sub in ("pooled", "iid", "shift"):
    print(f"\n## {sub}")
    print("ambiguous points, mean", col(lambda r: r["ambiguous"][sub]).mean())
    for model in ("ens", "single", "raw"):
        e = col(lambda r: r["errors"][model][sub])
        print(f"{model:7s} epistemic errors mean {e.mean():.1f} (zero in {int((e == 0).sum())})"
              f"  acc {100*col(lambda r: r['acc'][model][sub]).mean():.2f}%"
              f"  ECE {100*col(lambda r: r['ece'][model][sub]).mean():.2f}%")
    for s in SCORES:
        a = col(lambda r: r["auroc"][s][sub])
        print(f"  AUROC {s:18s} mean {np.nanmean(a):.3f}  sd {np.nanstd(a, ddof=1):.3f}  missing {int(np.isnan(a).sum())}")
print("\ntemperature median", np.median(col(lambda r: r["temperature"])), "range",
      col(lambda r: r["temperature"]).min(), col(lambda r: r["temperature"]).max())
print("seconds total", col(lambda r: r["seconds"]).sum())

for key, (a, b, thr) in CONTRASTS.items():
    v = col(lambda r: r["auroc"][a]["pooled"]) - col(lambda r: r["auroc"][b]["pooled"])
    keep = ~np.isnan(v)
    v = v[keep]
    np.testing.assert_allclose(v, [metric[r["seed"], key] for r, k in zip(rows, keep) if k], atol=1e-12)
    ref = data["uncertainty"][key]
    ci = stats.t.interval(.975, len(v)-1, loc=v.mean(), scale=stats.sem(v))
    np.testing.assert_allclose(ci, ref["ci975"])
    boot = np.random.default_rng(112).choice(v, (20000, len(v))).mean(1)
    np.testing.assert_allclose(np.quantile(boot, [.0125, .9875]), ref["bootstrap"])
    verdict = "supported" if ci[0] > thr else "rejected" if ci[1] < thr else "unresolved"
    print(f"\n{key} = {a} - {b}: n {len(v)} mean {v.mean():.4f} sd {v.std(ddof=1):.4f} "
          f"95% {np.round(ref['ci95'], 4)} 97.5% {np.round(ci, 4)} boot {np.round(ref['bootstrap'], 4)} "
          f"threshold {thr} -> {verdict}")
