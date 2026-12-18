"""Recompute EXP-011 decision and descriptive tables from the registered run. No fitting."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

ARMS = ["raw-unit", "raw-meanvar", "raw-diag", "std-unit", "cv-scalar"]
COLS = ["0", "1", "2", "4", "8", "mix"]

path = Path(sys.argv[1])
assert hashlib.sha256(path.read_bytes()).hexdigest().startswith(path.stem.split("-")[-1])
data = json.loads(path.read_text())
assert data["experiment_id"] == "EXP-011", data["experiment_id"]
print("status", data["status"], "failures", data.get("failures"))
rows = [json.loads(s) for s in data["result"]["rows_jsonl"].splitlines()]
assert len(rows) == len({r["split"] for r in rows}) == 240
assert [r["seed"] for r in rows] == data["seeds"]
metric = {(m["seed"], m["name"]): m["value"] for m in data["metrics"]}


def acc(subset, cond, arm, key="correct"):
    return np.array([[c[key] for c in r[cond]["cells"][arm]] for r in subset], dtype=float)


for f in "BRG":
    subset = [r for r in rows if r["family"] == f]
    assert len(subset) == 80
    for cond in ("iso", "aniso"):
        print(f"\n## {f} {cond}  (accuracy % by depth {COLS})")
        gap = max(r[cond]["std_diag_gap"] for r in subset)
        print("max |std-unit - raw-diag| logit gap", f"{gap:.2e}")
        for arm in ARMS:
            a = acc(subset, cond, arm)/4.8
            cv = np.array([r[cond]["cv_depth"].get(arm, -1) for r in subset])
            cvacc = a[np.arange(80), cv].mean() if arm in subset[0][cond]["cv_depth"] else float("nan")
            d = np.array([r["d_pick"] for r in subset])
            print(f"{arm:12s}", a.mean(0).round(2), f"cvdepth {cvacc:.2f}", f"D-pick {a[np.arange(80), d].mean():.2f}")
        for arm in ARMS:
            edf = acc(subset, cond, arm, "edf").mean(0).round(2)
            cond_n = np.median(acc(subset, cond, arm, "cond"), 0)
            m50 = np.array([[c["margin"][2] for c in r[cond]["cells"][arm]] for r in subset]).mean(0).round(3)
            print(f"  {arm:12s} edf {edf}  median cond {np.array2string(cond_n, precision=1)}  median margin {m50}")
        cs = np.array([[c["c"] for c in r[cond]["cells"]["cv-scalar"]] for r in subset])
        print("  cv-scalar chosen c, median by depth", np.median(cs, 0))
        print("  overlap", np.sum([r[cond]["overlap"] for r in subset], 0))
    print("D picks", np.bincount([r["d_pick"] for r in subset], minlength=5))

subset = [r for r in rows if r["family"] == "B"]
a = {arm: acc(subset, "iso", arm)[:, 3]/4.8 for arm in ARMS}
for key, v, (lo_band, hi_band) in [("equivalence", a["raw-meanvar"]-a["raw-diag"], (-1, 1)),
                                    ("superiority", a["raw-meanvar"]-a["raw-unit"], (2, None))]:
    np.testing.assert_allclose(v, [metric[r["seed"], key] for r in subset], atol=1e-10)
    ref = data["uncertainty"][key]
    ci = stats.t.interval(.975, 79, loc=v.mean(), scale=stats.sem(v))
    np.testing.assert_allclose(ci, ref["ci975"])
    boot = np.random.default_rng(111).choice(v, (20000, 80)).mean(1)
    np.testing.assert_allclose(np.quantile(boot, [.0125, .9875]), ref["bootstrap"])
    if key == "equivalence":
        verdict = ("equivalent" if lo_band < ci[0] and ci[1] < hi_band else
                   "not equivalent" if ci[1] < lo_band or ci[0] > hi_band else "unresolved")
    else:
        verdict = "supported" if ci[0] > lo_band else "rejected" if ci[1] < lo_band else "unresolved"
    print(f"\n{key}: mean {v.mean():.3f} sd {v.std(ddof=1):.3f} 95% {np.round(ref['ci95'], 3)} "
          f"97.5% {np.round(ci, 3)} boot {np.round(ref['bootstrap'], 3)} -> {verdict}")
