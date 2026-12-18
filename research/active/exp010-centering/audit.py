"""Recompute EXP-010 contrasts and secondary tables. No fitting."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

path = Path(sys.argv[1] if len(sys.argv)>1 else "experiments/runs/2026-12-17/EXP-010-69d11542c72a30c3.json")
assert hashlib.sha256(path.read_bytes()).hexdigest().startswith(path.stem.split("-")[-1])
data = json.loads(path.read_text())
assert data["status"] == "completed" and data["experiment_id"] == "EXP-010"
rows = [json.loads(s) for s in data["result"]["rows_jsonl"].splitlines()]
assert len(rows) == len({r["split"] for r in rows}) == 256
assert [r["seed"] for r in rows] == data["seeds"]
metric = {(m["seed"],m["name"]): m["value"] for m in data["metrics"]}
assert len(metric) == len(data["metrics"]) == 128
for f in "BRGL":
    subset = [r for r in rows if r["family"]==f]
    assert len(subset) == 64
    def get(k):
        return np.array([r[k] for r in subset])
    a = get("correct")/4.8
    diag = get("diag")
    idx = get("picked")
    assert np.array_equal(diag[:,:,:4].argmax(1), idx)
    idx = np.column_stack((idx, get("hits").argmax(1)))
    pick = np.take_along_axis(a, idx[:,None,:], axis=2)
    gain = pick[:,:,1] - pick[:,:,0]
    best = a[:,0].max(1)
    print(f, "fixed 0/1/2/4/8", a[:,0].mean(0).round(3),
          "mix,majority", (get("extra")/4.8).mean(0).round(3))
    print("A,D,J,M,CV", pick[:,0].mean(0).round(3),
          "regret", (best[:,None]-pick[:,0]).mean(0).round(3))
    print("arm gains",gain.mean(0).round(3),"switches",sum(idx[:,0]!=idx[:,1]))
    print("counts", [np.bincount(v,minlength=5).tolist() for v in idx.T])
    print("overlap",get("overlap").sum(0),"MC",diag[:,:,4].mean(0).round(4),
          "norm ratio",diag[:,:,5].mean(0).round(4))
    if f!="B":
        continue
    print("A,D means per arm",pick[:,:,:2].mean(0).round(3))
    print("best counts",np.bincount(a[:,0].argmax(1),minlength=5))
    for key,v in [("gain",gain[:,0]),("interaction",gain[:,0]-gain[:,1])]:
        ref = data["uncertainty"][key]
        np.testing.assert_allclose(v,[metric[r["seed"],key] for r in subset],atol=1e-10)
        for level in (.95,.975):
            ci = stats.t.interval(level,63,loc=v.mean(),scale=stats.sem(v))
            np.testing.assert_allclose(ci,ref["ci"+str(level)[2:]])
        boot = np.random.default_rng(103).choice(v,(20000,64)).mean(1)
        np.testing.assert_allclose(np.quantile(boot,[.0125,.9875]),ref["bootstrap"])
        print(key, v.mean(),ci,ref["bootstrap"])
