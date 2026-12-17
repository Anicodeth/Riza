"""EXP-008. See research/active/exp008-selector/PLAN.md."""
import hashlib
import os
from pathlib import Path
import time

import numpy as np
from scipy import stats

from lab import registry

N = 512
K = [0, 1, 2, 4, 8]
FAMILIES = {"block": range(8100, 8148), "torus": range(8200, 8248)}
SOURCE = Path(__file__)


def digest(*arrays):
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def draw(seed, family):
    rng = np.random.default_rng(seed)
    if family == "block":
        y = rng.choice([-1., 1.], N)
        w = rng.uniform(.5, 1.5, N)
        prob = 12 * np.outer(w, w) * (1 - .7 * np.outer(y, y)) / (N - 1)
        a = np.triu(rng.random((N, N)) < prob, 1)
        a = a | a.T
    else:
        xy = rng.random((N, 2))
        y = np.sign(np.sin(4 * np.pi * xy[:, 0]))
        delta = np.abs(xy[:, None] - xy[None])
        a = (np.minimum(delta, 1-delta)**2).sum(2) <= 12 / ((N-1)*np.pi)
    np.fill_diagonal(a, True)
    root = np.sqrt(a.sum(1))
    p = a / np.outer(root, root)
    assert np.allclose(p, p.T) and np.allclose(p @ root, root)
    z = rng.standard_normal((N, 8))
    ids = rng.permutation(N)
    folds = np.stack([np.arange(32), rng.permutation(32)])
    null = rng.choice([-1., 1.], N)
    assert len(np.unique(ids)) == N
    return p, y, z, ids, folds, null


def moments(p, train):
    """Only retain observed submatrices and label-free traces."""
    out = []
    w = np.eye(len(p))
    for k in K:
        if k:
            w = p if k == 1 else w @ w
        out.append((w[np.ix_(train, train)], float(w.trace()),
                    float(np.sqrt(np.sum(w*w) / len(p)))))
    return out


def signed(sub, trace, labels, n):
    m = len(labels)
    pi = m * (m-1) / (n * (n-1))
    return (trace + (labels @ sub @ labels - sub.trace()) / pi) / n


def ridge(x, labels, tr, te):
    # labels is an aligned vector for tr, never a global target.
    a = x[tr]
    mu, scale = a.mean(0), a.std(0)
    scale[scale == 0] = 1
    a = (a - mu) / scale
    bias = labels.mean()
    coef = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (labels-bias))
    return np.where(((x[te]-mu)/scale) @ coef + bias >= 0, 1, -1)


def propagate(p, x):
    out = [x]
    for k in range(1, 9):
        x = p @ x
        if k in K:
            out.append(x)
    return out


def fit(p, x, ids, folds, mom, observed):
    tr, te = ids[:32], ids[32:]
    s = np.array([signed(sub, trace, observed, len(p)) for sub, trace, _ in mom])
    walk = int(np.argmax(np.abs(s) / [m[2] for m in mom]))
    i, j = np.where(np.triu(mom[1][0] > 0, 1))
    hom = int(np.sum(observed[i] == observed[j]) > len(i)/2)
    blocks = propagate(p, x)
    hits = []
    for order in folds:
        for val in order.reshape(4, 8):
            fit_idx = np.setdiff1d(order, val)
            hits.append([int(np.sum(ridge(b, observed[fit_idx], tr[fit_idx], tr[val])
                                    == observed[val])) for b in blocks])
    choices = [walk, int(np.argmax(np.sum(hits, axis=0))), int(np.argmax(hits[3])), hom]
    pred = [ridge(b, observed, tr, te) for b in blocks + [np.column_stack(blocks[:3])]]
    pred.append(np.full(len(te), 1 if observed.mean() >= 0 else -1))
    return choices, np.asarray(pred), s, np.sum(hits, axis=0)


def locked(p, x, ids, folds, mom, y):
    return fit(p, x, ids, folds, mom, y[ids[:32]])


def score(p, ids, mom, y, fitted):
    choices, pred, estimate, hits = fitted
    correct = (pred == y[ids[32:]]).sum(1)
    exact = np.array([y @ v / len(y) for v in propagate(p, y)])
    full = int(np.argmax(abs(exact) / [m[2] for m in mom]))
    return dict(selected=[K[i] for i in choices], correct=correct.tolist(),
                estimate=estimate.tolist(), exact=exact.tolist(),
                full_score_depth=K[full], cv_hits=hits.tolist(),
                pred_sha256=digest(pred))


def interval(d):
    ci = stats.t.interval(.975, len(d)-1, loc=d.mean(), scale=stats.sem(d))
    boot = np.random.default_rng(9123).choice(d, (20000, len(d))).mean(1)
    return dict(n=len(d), mean=float(d.mean()), sd=float(d.std(ddof=1)),
                low=float(ci[0]), high=float(ci[1]),
                bootstrap=np.quantile(boot, [.0125, .9875]).tolist(),
                method="percentage points, paired t 97.5%, percentile bootstrap sensitivity")


def main():
    cfg = dict(source_ref=os.environ.get("RIZA_SOURCE_REF", "see git"),
               code_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               n=N, labels=32, depths=K, test=480, selected=["walk", "cv", "hold", "hom"],
               correct=K+["mix", "majority"], command="OPENBLAS_NUM_THREADS=1 python -m experiments.exp008")
    with registry.run("EXP-008", hypothesis="exp008-selector", open_problems=["Q-008"],
                      sources=["wu2019"], title="Depth selection with scarce labels",
                      config=cfg, seeds=[s for ss in FAMILIES.values() for s in ss],
                      packages=["numpy", "scipy"]) as run:
        run.add_limitation("Synthetic transductive binary tasks. Only two generators and one label budget.")
        rows = []
        for family, seeds in FAMILIES.items():
            diff = []
            for seed in seeds:
                t = time.perf_counter()
                p, y, z, ids, folds, null = draw(seed, family)
                mom = moments(p, ids[:32])
                graph = dict(family=family, seed=seed, split=digest(ids, folds),
                             rms=[m[2] for m in mom], degree=float((p>0).sum()/N-1),
                             edges=int(np.sum(mom[1][0]>0)-32)//2)
                x = z.copy()
                x[:, 0] += .5*y
                spatial = (p @ z) / np.linalg.norm(p, axis=1)[:, None]
                spatial[:, 0] += .5*y
                assert len(np.unique(x, axis=0)) == N
                # Distinct vertices can have identical closed neighborhoods.
                _, inverse, counts = np.unique(spatial, axis=0, return_inverse=True,
                                               return_counts=True)
                graph["spatial_duplicates"] = int(N-len(counts))
                graph["spatial_cross_test"] = 0
                for group in np.flatnonzero(counts > 1):
                    twins = np.flatnonzero(inverse.ravel() == group)
                    assert np.all(p[twins] == p[twins[0]]) and np.all(y[twins] == y[twins[0]])
                    train_count = int(np.isin(twins, ids[:32]).sum())
                    if train_count:
                        graph["spatial_cross_test"] += len(twins)-train_count
                run.datasets.append(registry.Dataset(f"seed-{seed}", "selector-v1",
                                                     digest(p, y, x, spatial, null, ids, folds)))
                conditions = [("white", x, y), ("spatial", spatial, y), ("null", x, null)]
                frozen = [locked(p, data, ids, folds, mom, target) for _, data, target in conditions]
                for (name, _, target), predictions in zip(conditions, frozen):
                    graph[name] = score(p, ids, mom, target, predictions)
                cell = graph["white"]
                acc = [cell["correct"][K.index(k)] / 480 for k in cell["selected"][:2]]
                for label, value in zip(("walk", "cv"), acc):
                    run.log_metric("accuracy", value, seed=seed, split="test",
                                   family=family, selector=label)
                diff.append(100*(acc[0]-acc[1]))
                graph["seconds"] = time.perf_counter()-t
                rows.append(graph)
            run.set_uncertainty(family, **interval(np.array(diff)))
        run.attach_result(dict(rows=rows))
    print(run.path)


if __name__ == "__main__":
    main()
