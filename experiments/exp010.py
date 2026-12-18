"""EXP-010. Protocol in research/active/exp010-centering/PLAN.md."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import stats
from scipy.special import ndtr

from lab import registry

N = 512
K = [0, 1, 2, 4, 8]
FAMILIES = {f: range(s, s+64) for f, s in zip("BRGL", [10100, 10200, 10300, 10400])}
# Subtract feature mean, divide by SD, fix intercept to label mean.
ARMS = [(1, 1, 1), (0, 1, 1), (1, 0, 1), (0, 0, 1), (1, 1, 0), (0, 1, 0)]


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def draw(seed, family):
    rng = np.random.default_rng(seed)
    i = np.arange(N)
    if family == "B":
        y = rng.choice([-1., 1.], N)
        w = rng.uniform(.5, 1.5, N)
        p = 12*np.outer(w, w)*(1-.7*np.outer(y, y))/(N-1)
        a = np.triu(rng.random((N, N)) < p, 1)
        a = a | a.T
    elif family == "G":
        xy = rng.random((N, 2))
        y = np.sign(np.sin(4*np.pi*xy[:, 0]))
        d = abs(xy[:, None]-xy[None])
        a = (np.minimum(d, 1-d)**2).sum(2) <= 12/((N-1)*np.pi)
    elif family == "R":
        m = N//2
        y = np.repeat([1., -1.], m)
        a = np.zeros((N, N), dtype=bool)
        a[i, (i+1) % m + (i//m)*m] = True
        for offset in rng.choice(m, 10, replace=False):
            a[:m, m:][i[:m], (i[:m]+offset) % m] = True
        a = a | a.T
    elif family == "L":
        y = np.where(i % 256 < 128, 1., -1.)
        d = abs(i[:, None]-i)
        a = np.minimum(d, N-d) <= 6
    else:
        raise ValueError(family)
    np.fill_diagonal(a, True)
    if family in "RL":
        assert np.all(a.sum(1) == 13)
    root = np.sqrt(a.sum(1))
    p = a/np.outer(root, root)
    assert np.allclose(p, p.T) and np.allclose(p @ root, root)
    x = rng.standard_normal((N, 8))
    x[:, 0] += .5*y
    ids = rng.permutation(N)
    assert np.unique(ids).size == N
    return p, x, y, ids, rng.permutation(32)


def ridge(z, labels, tr, te, center, scale, intercept):
    train = z[tr]
    mu = train.mean(0) if center else 0.
    sd = train.std(0)
    sd[sd == 0] = 1
    design = (z-mu)/(sd if scale else 1.)
    a = design[tr]
    bias = labels.mean() if intercept else 0.
    coef = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (labels-bias))
    return design[te] @ coef + bias


def predict(blocks, ids, second, y):
    tr, te = ids[:32], ids[32:]
    observed = y[tr]
    hits = np.zeros(len(K), dtype=int)
    for order in (np.arange(32), second):
        for val in order.reshape(4, 8):
            fit = np.setdiff1d(order, val)
            for j, z in enumerate(blocks):
                v = ridge(z, observed[fit], tr[fit], tr[val], *ARMS[0])
                hits[j] += np.sum((v >= 0) == (observed[val] > 0))
    scores = np.array([[ridge(z, observed, tr, te, *arm) for z in blocks] for arm in ARMS])
    mix = ridge(np.column_stack(blocks[:3]), observed, tr, te, *ARMS[0])
    others = np.stack([mix, np.full(len(te), observed.mean())])
    return scores >= 0, others >= 0, hits


def projected(w, tr):
    return w-w[tr].mean(0)


def diagnostic(w, y, ids, probes):
    v = projected(w, ids[:32])
    norms = np.array([np.linalg.norm(w), np.linalg.norm(v)])
    if np.min(norms) < 1e-12:
        raise ValueError("degenerate propagation")
    original = abs(y @ (w @ y))/np.sqrt(N)
    vy = v @ y
    adjusted = abs(y @ vy)/np.sqrt(N)
    row = np.linalg.norm(v, axis=1)
    prob = ndtr(.5*y*vy / np.maximum(row, 1e-12)).mean()
    te = ids[32:]
    ratio = np.mean((v[te] @ probes)**2) / np.mean(row[te]**2)
    return [original/norms[0], original/norms[1], adjusted/norms[1],
            max(prob, 1-prob), ratio, norms[1]/norms[0]]


def cell(seed, family, run):
    p, x, y, ids, second = draw(seed, family)
    run.datasets.append(registry.Dataset(f"draw-{seed}", "center-v1", digest(p,x,y,ids,second)))
    tr, te = ids[:32], ids[32:]
    powers = [np.eye(N), p]
    for _ in K[2:]:
        powers.append(powers[-1] @ powers[-1])
    blocks = [w @ x for w in powers]
    overlap = []
    for z in blocks:
        _, group = np.unique(z.round(12), axis=0, return_inverse=True)
        overlap.append(int(np.isin(group[te], group[tr]).sum()))
    pred, other, hits = predict(blocks, ids, second, y)
    frozen = digest(pred, other, hits)
    probes = np.random.default_rng([seed, 42]).standard_normal((N, 64))
    diag = np.array([diagnostic(w, y, ids, probes) for w in powers])
    picked = diag[:, :4].argmax(0)
    correct = (pred == (y[te] > 0)).sum(-1)
    extra = (other == (y[te] > 0)).sum(-1)
    gains = (correct[:, picked[1]]-correct[:, picked[0]]) * (100/len(te))
    return dict(seed=seed, family=family, split=digest(ids, second), frozen=frozen,
                overlap=overlap, correct=correct.tolist(), extra=extra.tolist(),
                hits=hits.tolist(), picked=picked.tolist(), diag=diag.tolist()), gains


def summary(d):
    boot = np.random.default_rng(103).choice(d, (20000, len(d))).mean(1)
    half = stats.t.ppf([.975, .9875], len(d)-1)*stats.sem(d)
    return dict(n=len(d), mean=float(d.mean()), sd=float(d.std(ddof=1)),
                ci95=[float(d.mean()-half[0]), float(d.mean()+half[0])],
                ci975=[float(d.mean()-half[1]), float(d.mean()+half[1])],
                bootstrap=np.quantile(boot, [.0125,.9875]).tolist(),
                method="paired graph t intervals and percentile bootstrap, points")


def main():
    config = dict(command="OPENBLAS_NUM_THREADS=1 python -m experiments.exp010",
                  source_ref=os.environ.get("RIZA_SOURCE_REF","see git"),
                  sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  depths=K, arms=ARMS, arm_flags=["center","scale","label_mean"],
                  extra=["mixed","majority"], n=N, train=32, test=480,
                  diag=["A","D","J","M","probe_ratio","norm_ratio"],
                  picked="indices into depths for A,D,J,M", rows="JSON Lines, one per draw")
    with registry.run("EXP-010", hypothesis="exp010-centering", open_problems=["Q-008"],
                      sources=["wu2019"], title="Centering the propagation noise diagnostic",
                      config=config, seeds=[s for group in FAMILIES.values() for s in group],
                      packages=["numpy","scipy"]) as run:
        run.add_limitation("Full-label diagnostic only. Synthetic, transductive, fixed regular ring.")
        rows, paired = [], []
        for family, seeds in FAMILIES.items():
            for seed in seeds:
                t = time.perf_counter()
                row, g = cell(seed, family, run)
                row["seconds"] = time.perf_counter()-t
                rows.append(json.dumps(row, separators=(",",":")))
                if family == "B":
                    paired.append([g[0], g[0]-g[1]])
                    for key, v in zip(("gain","interaction"), paired[-1]):
                        run.log_metric(key, float(v), seed=seed, split="test", family=family)
        for key, d in zip(("gain","interaction"), np.array(paired).T):
            run.set_uncertainty(key, **summary(d))
        run.attach_result(dict(rows_jsonl="\n".join(rows)+"\n"))
    print(run.path)


if __name__ == "__main__":
    main()
