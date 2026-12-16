"""Recompute EXP-007 summaries from registered raw rows. No fitting."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

path = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/runs/2026-12-16/EXP-007-106495cb78a42b19.json")
data = json.loads(path.read_bytes())
assert hashlib.sha256(path.read_bytes()).hexdigest()[:16] == path.stem.split("-")[-1]
assert data["status"] == "completed" and data["experiment_id"] == "EXP-007"
r = data["result"]
rows = [dict(zip(r["columns"], row, strict=True)) for row in r["rows"]]
key = {(x["seed"], x["family"], x["b"]): x for x in rows}
assert len(key) == len(rows) == 320
seeds = range(7100, 7132)
for s in seeds:
    assert len({x["split_sha256"] for x in rows if x["seed"] == s}) == 1
assert len(data["metrics"]) == 384
for m in data["metrics"]:
    assert key[m["seed"], m["family"], m["b"]][m["arm"]] == m["value"]
arms = ["raw", "d1", "d2", "d4", "d8", "mix"]
print("b family", *arms, "q8 oracle4_pct d4_errors")
for b in (2, 6, 8, 10, 11):
    gains = []
    for f in ("dispersed", "local"):
        cell = [key[s, f, b] for s in seeds]
        q = np.array([row["q8"] for row in cell])
        a = np.array([[row[k] for k in arms] for row in cell])
        phi = stats.norm.cdf(.5 * ((13-2*b)/13)**4 / np.sqrt(q))
        print(b, f, *(f"{100*v:.4f}" for v in a.mean(0)),
              f"{q.mean():.7f}", f"{100*phi.mean():.4f}", round(1792*(1-a[:, 3]).sum()))
        gains.append(a[:, [3]] - a[:, :2])
    if b == 11:
        gains.append(gains[0] - gains[1])
        for family, g in zip(("dispersed", "local", "interaction"), gains):
            for v, k in zip(g.T, arms[:2]):
                name = family + "_d4_minus_" + k
                ci = stats.t.interval(1-.05/6, 31, loc=v.mean(), scale=stats.sem(v))
                ref = data["uncertainty"][name]
                assert np.allclose([v.mean(), *ci], [ref[k] for k in ("mean", "lo", "hi")])
                print(name, np.round(100*np.array([v.mean(), *ci]), 4), "positive", sum(v>0))
print("Disconnected", [k for k, v in key.items() if v["components"] != 1])
