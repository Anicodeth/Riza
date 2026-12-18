"""EXP-011. Protocol in research/active/exp011-penalty/PLAN.md."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import stats

from lab import registry
from experiments.exp010 import K, N, diagnostic, digest, draw

FAMILIES = {f: range(s, s+80) for f, s in zip("BRG", [11100, 11200, 11300])}
ARMS = ["raw-unit", "raw-meanvar", "raw-diag", "std-unit", "cv-scalar"]
GRID = 4.0**np.arange(-3, 4)
SCALES = 10**np.linspace(-1, 1, 8)
DEPTH4 = K.index(4)


def fit(z, labels, tr, te, arm, c=1.):
    """Centered ridge, intercept fixed at the training-label mean. Returns test logits and the Hessian."""
    mu = z[tr].mean(0)
    var = z[tr].var(0)
    var[var == 0] = 1
    a, b = z[tr]-mu, z[te]-mu
    if arm == "std-unit":
        a, b, pen = a/np.sqrt(var), b/np.sqrt(var), np.ones_like(var)
    elif arm == "raw-unit":
        pen = np.ones_like(var)
    elif arm == "raw-meanvar":
        pen = np.full_like(var, c*var.mean())
    elif arm == "raw-diag":
        pen = var
    else:
        raise ValueError(arm)
    h = a.T @ a + np.diag(pen)
    bias = labels.mean()
    return b @ np.linalg.solve(h, a.T @ (labels-bias)) + bias, h, a


def passes(m, second=None):
    """Two four-fold passes over m training positions: ordered, then a fixed label-free permutation."""
    order = np.random.default_rng(m).permutation(m) if second is None else second
    return [np.arange(m), order]


def cv_hits(z, labels, tr, scorer, second=None):
    hits = 0
    for order in passes(len(tr), second):
        for val in order.reshape(4, -1):
            keep = np.setdiff1d(order, val)
            hits += np.sum((scorer(z, labels[keep], tr[keep], tr[val]) >= 0) == (labels[val] > 0))
    return hits


def pick_c(z, labels, tr, second=None):
    hits = [cv_hits(z, labels, tr, lambda z, l, a, b, c=c: fit(z, l, a, b, "raw-meanvar", c)[0], second)
            for c in GRID]
    return GRID[len(GRID)-1-int(np.argmax(hits[::-1]))]


def scorer(arm):
    if arm == "cv-scalar":
        return lambda z, l, a, b: fit(z, l, a, b, "raw-meanvar", pick_c(z, l, a))[0]
    return lambda z, l, a, b: fit(z, l, a, b, arm)[0]


def readout(z, observed, tr, te, ytest, arm, second):
    c = pick_c(z, observed, tr, second) if arm == "cv-scalar" else 1.
    logit, h, a = fit(z, observed, tr, te, "raw-meanvar" if arm == "cv-scalar" else arm, c)
    margin = ytest*logit
    edf = np.trace(a @ np.linalg.solve(h, a.T))
    return logit, dict(correct=int(np.sum((logit >= 0) == (ytest > 0))), c=float(c),
                       cond=float(np.linalg.cond(h)), edf=float(edf),
                       margin=[float(margin.mean()), *np.quantile(margin, [.1, .5, .9]).tolist()])


def condition(blocks, y, ids, second, run, seed, family, name):
    tr, te = ids[:32], ids[32:]
    observed, ytest = y[tr], y[te]
    cells = {arm: [] for arm in ARMS}
    logits = {}
    for arm in ARMS:
        for j, z in enumerate(blocks + [np.column_stack(blocks[:3])]):
            logits[arm, j], info = readout(z, observed, tr, te, ytest, arm, second)
            cells[arm].append(info)
    gap = max(float(np.max(abs(logits["std-unit", j]-logits["raw-diag", j]))) for j in range(len(K)+1))
    if gap > 1e-8:
        run.note_failure(f"{family} {name}: std-unit and raw-diag logits differ by {gap:.3g}", seed=seed)
    cv_depth = {arm: int(np.argmax([cv_hits(z, observed, tr, scorer(arm), second) for z in blocks]))
                for arm in ["raw-unit", "raw-meanvar", "raw-diag", "cv-scalar"]}
    overlap = []
    for z in blocks:
        _, group = np.unique(z.round(12), axis=0, return_inverse=True)
        overlap.append(int(np.isin(group[te], group[tr]).sum()))
    frozen = digest(*[logits[k] for k in sorted(logits)])
    return dict(cells=cells, cv_depth=cv_depth, overlap=overlap, std_diag_gap=gap, frozen=frozen)


def cell(seed, family, run):
    p, x, y, ids, second = draw(seed, family)
    scales = SCALES[np.random.default_rng([seed, 7]).permutation(8)]
    run.datasets.append(registry.Dataset(f"draw-{seed}", "penalty-v1", digest(p, x, y, ids, second, scales)))
    powers = [np.eye(N), p]
    for _ in K[2:]:
        powers.append(powers[-1] @ powers[-1])
    out = dict(seed=seed, family=family, split=digest(ids, second), scales=scales.tolist())
    for name, feats in (("iso", x), ("aniso", x*scales)):
        out[name] = condition([w @ feats for w in powers], y, ids, second, run, seed, family, name)
    # Full-label EXP-010 diagnostic D, computed after every prediction above is frozen.
    probes = np.random.default_rng([seed, 42]).standard_normal((N, 64))
    out["d_pick"] = int(np.argmax([diagnostic(w, y, ids, probes)[1] for w in powers]))
    iso = out["iso"]["cells"]
    acc = {arm: iso[arm][DEPTH4]["correct"]*100/480 for arm in ARMS}
    return out, (acc["raw-meanvar"]-acc["raw-diag"], acc["raw-meanvar"]-acc["raw-unit"])


def summary(d):
    boot = np.random.default_rng(111).choice(d, (20000, len(d))).mean(1)
    half = stats.t.ppf([.975, .9875], len(d)-1)*stats.sem(d)
    return dict(n=len(d), mean=float(d.mean()), sd=float(d.std(ddof=1)),
                ci95=[float(d.mean()-half[0]), float(d.mean()+half[0])],
                ci975=[float(d.mean()-half[1]), float(d.mean()+half[1])],
                bootstrap=np.quantile(boot, [.0125, .9875]).tolist(),
                method="paired graph t intervals and percentile bootstrap, points")


def main():
    config = dict(command="OPENBLAS_NUM_THREADS=1 python -m experiments.exp011",
                  source_ref=os.environ.get("RIZA_SOURCE_REF", "see git"),
                  sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  depths=K, arms=ARMS, grid=GRID.tolist(), scales=SCALES.tolist(),
                  conditions=["iso", "aniso"], n=N, train=32, test=480,
                  cells="per arm: depths 0,1,2,4,8 then mixed 0/1/2",
                  d_pick="index into depths of EXP-010 diagnostic D", rows="JSON Lines, one per draw")
    with registry.run("EXP-011", hypothesis="exp011-penalty", open_problems=["Q-008"],
                      sources=["wu2019"], title="Scalar versus diagonal ridge penalty after propagation",
                      config=config, seeds=[s for group in FAMILIES.values() for s in group],
                      packages=["numpy", "scipy"]) as run:
        run.add_limitation("Synthetic, transductive, linear closed-form readout, 32 labels.")
        rows, paired = [], []
        for family, seeds in FAMILIES.items():
            for seed in seeds:
                t = time.perf_counter()
                row, g = cell(seed, family, run)
                row["seconds"] = time.perf_counter()-t
                rows.append(json.dumps(row, separators=(",", ":")))
                if family == "B":
                    paired.append(g)
                    for key, v in zip(("equivalence", "superiority"), g):
                        run.log_metric(key, float(v), seed=seed, split="test", family=family)
        for key, d in zip(("equivalence", "superiority"), np.array(paired).T):
            run.set_uncertainty(key, **summary(d))
        run.attach_result(dict(rows_jsonl="\n".join(rows)+"\n"))
    print(run.path)


if __name__ == "__main__":
    main()
