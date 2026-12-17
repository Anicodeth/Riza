"""Reconstruct EXP-008 from raw counts. Diagnostics added after scoring."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy import stats

bad = Path("experiments/runs/2026-12-17/EXP-008-82fa3fe9aabb27d8.json")
path = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/runs/2026-12-17/EXP-008-926fb8ea8068a822.json")
for p in [bad, path]:
    assert hashlib.sha256(p.read_bytes()).hexdigest().startswith(p.stem.split("-")[-1])
run = json.loads(path.read_text())
failed = json.loads(bad.read_text())
assert failed["status"] == "failed" and run["status"] == "completed"
assert failed["metrics"] == run["metrics"][:96]
assert failed["datasets"] == run["datasets"][:48]
assert len(run["metrics"]) == 192
rows = run["result"]["rows"]
assert len(rows) == 96 == len({r["split"] for r in rows})
lookup = {(m["seed"], m["selector"]): m["value"] for m in run["metrics"]}
K = [0, 1, 2, 4, 8]
for family in ["block", "torus"]:
    subset = [r for r in rows if r["family"] == family]
    assert len(subset) == 48
    print(family, "mean degree, labeled edges, duplicate excess and test overlap",
          np.mean([r["degree"] for r in subset]), np.mean([r["edges"] for r in subset]),
          sum(r["spatial_duplicates"] for r in subset), sum(r["spatial_cross_test"] for r in subset))
    for scenario in ["white", "spatial", "null"]:
        cells = [r[scenario] for r in subset]
        correct = np.array([c["correct"] for c in cells])
        scores = np.array([c["estimate"] for c in cells])
        exact = np.array([c["exact"] for c in cells])
        rms = np.array([r["rms"] for r in subset])
        choices = np.array([[K.index(k) for k in c["selected"]+[c["full_score_depth"]]]
                            for c in cells])
        assert np.array_equal(choices[:, 0], (abs(scores)/rms).argmax(1))
        assert np.array_equal(choices[:, 1], np.argmax([c["cv_hits"] for c in cells], axis=1))
        assert np.array_equal(choices[:, 4], (abs(exact)/rms).argmax(1))
        acc = 100*correct/480
        chosen = np.take_along_axis(acc, choices, axis=1)
        best = acc[:, :5].max(1)
        print(scenario, "0/1/2/4/8/mix/majority", acc.mean(0).round(3),
              "walk/cv/hold/hom/full", chosen.mean(0).round(3), "best", best.mean().round(3))
        if scenario != "white":
            continue
        print("first best counts", np.bincount(acc[:, :5].argmax(1), minlength=5))
        print("mean RMS",rms.mean(0).round(5),"mean full score",(abs(exact)/rms).mean(0).round(4))
        for i, row in enumerate(subset):
            for j, label in enumerate(["walk", "cv"]):
                assert np.isclose(chosen[i, j]/100, lookup[row["seed"], label])
        d = chosen[:, 0] - chosen[:, 1]
        ci = stats.t.interval(.975, 47, loc=d.mean(), scale=stats.sem(d))
        target = run["uncertainty"][family]
        assert np.allclose([d.mean(), *ci], [target[k] for k in ("mean","low","high")])
        boot = np.random.default_rng(9123).choice(d,(20000,48)).mean(1)
        assert np.allclose(np.quantile(boot,[.0125,.9875]),target["bootstrap"])
        print("delta, t CI, bootstrap, win/tie/loss",d.mean(),ci,target["bootstrap"],
              (d>0).sum(), (d==0).sum(), (d<0).sum())
        for j in [0,1,4]:
            print("selector", j, "counts",np.bincount(choices[:,j],minlength=5),
                  "regret",(best-chosen[:, j]).mean(),"below best",sum(chosen[:, j]<best))
        print("signed bias", (scores-exact).mean(0).round(4),
              "RMSE",np.sqrt(np.mean((scores-exact)**2,axis=0)).round(4))
        print("walk vs full depth mismatch",np.sum(choices[:,0]!=choices[:,4]))
