"""EXP-007. Run from repository root with python -m experiments.q008_return."""
import hashlib
import os
from pathlib import Path

import numpy as np
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

from lab import registry

M = 1024
SEEDS = list(range(7100, 7132))
CROSS = (2, 6, 8, 10, 11)
ARMS = ("raw", "d1", "d2", "d4", "d8", "mix")
Y = np.repeat([1., -1.], M)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def graph(b, local, seed):
    """Two circulant diagonal blocks and a circulant cross block."""
    rng = np.random.default_rng([seed, b, 1])
    count = (12 - b) // 2
    offsets = (np.arange(1, count + 1) if local else
               rng.choice(M // 2 - 1, count, replace=False) + 1)
    within = [0, *offsets, *(-offsets)]
    if b % 2:
        within.append(M // 2)
    cross = np.arange(b) - b // 2 if local else rng.choice(M, b, replace=False)
    idx = np.arange(M)[:, None]
    a = (idx + within) % M
    top = np.column_stack((a, M + (idx + cross) % M))
    bottom = np.column_stack((M + a, (idx - cross) % M))
    col = np.vstack((top, bottom)).ravel()
    p = sparse.csr_matrix((np.full(col.size, 1 / 13), (np.arange(2*M).repeat(13), col)),
                          shape=(2*M, 2*M))
    assert p.nnz == 26*M and (p != p.T).nnz == 0
    assert np.allclose(p @ Y, (13 - 2*b)/13 * Y)
    return p


def sample(seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((2*M, 8))
    x[:, 0] += 0.5 * Y
    train = np.zeros(2*M, dtype=bool)
    for start in (0, M):
        train[start + rng.permutation(M)[:128]] = True
    assert train.sum() == 256 and Y[train].sum() == 0
    assert np.unique(x, axis=0).shape == x.shape
    return x, train


def accuracy(z, train):
    a = z[train]
    v = (z - a.mean(0)) / a.std(0)
    a = v[train]
    w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ Y[train])
    return float(np.mean(np.where(v[~train] @ w >= 0, 1, -1) == Y[~train]))


def evaluate(p, x, train):
    impulse = np.zeros((2*M, 1))
    impulse[0] = 1
    state = np.column_stack((x, impulse))
    blocks = [x]
    for k in range(1, 9):
        state = p @ state
        if k in (1, 2, 4, 8):
            blocks.append(state[:, :-1])
        if k == 4:
            q8 = float(state[:, -1] @ state[:, -1])
    blocks.append(np.column_stack(blocks[:3]))
    return [accuracy(z, train) for z in blocks], q8


def intervals(results):
    # axes: seed, family (dispersed then local), arm
    n = len(results)
    critical = stats.t.ppf(1 - .05 / 12, n - 1)
    out = {}
    for i, arm in enumerate(ARMS[:2]):
        d = results[:, :, 3] - results[:, :, i]
        for label, v in zip(("dispersed", "local", "interaction"),
                            (d[:, 0], d[:, 1], d[:, 0] - d[:, 1])):
            delta = critical * stats.sem(v)
            out[label + "_d4_minus_" + arm] = dict(
                mean=float(v.mean()), sd=float(v.std(ddof=1)), n=n,
                lo=float(v.mean()-delta), hi=float(v.mean()+delta),
                method="paired seed t, Bonferroni 6, family alpha .05")
    return out


def main():
    config = dict(command="OPENBLAS_NUM_THREADS=1 python -m experiments.q008_return",
                  source_ref=os.environ.get("RIZA_SOURCE_REF", "see git"),
                  generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cross=list(CROSS), arms=list(ARMS), nodes=2*M, seed_pairing=True)
    with registry.run("EXP-007", hypothesis="q008-return", open_problems=["Q-008"],
                      sources=["wu2019", "zhu2020"], seeds=SEEDS, config=config,
                      title="Four-step propagation at fixed class mixing",
                      packages=["numpy", "scipy"]) as run:
        run.add_limitation("Synthetic equitable graphs. Local topology fixed. Inference over paired seeds only.")
        rows, primary = [], []
        for seed in SEEDS:
            x, train = sample(seed)
            run.datasets.append(registry.Dataset(f"features-{seed}", "paired-offset-v1", digest(x, Y)))
            split = digest(train)
            for b in CROSS:
                pair = []
                for family in ("dispersed", "local"):
                    p = graph(b, family == "local", seed)
                    scores, q8 = evaluate(p, x, train)
                    pair.append(scores)
                    rows.append([seed, b, family, split, digest(p.indptr, p.indices, p.data),
                                 int(connected_components(p, directed=False, return_labels=False)),
                                 q8, *scores])
                if b == 11:
                    primary.append(pair)
                    for j, family in enumerate(("dispersed", "local")):
                        for arm, value in zip(ARMS, pair[j]):
                            run.log_metric("accuracy", value, seed=seed, split="test",
                                           family=family, b=b, arm=arm)
        for name, summary in intervals(np.asarray(primary)).items():
            run.set_uncertainty(name, **summary)
        run.attach_result(dict(columns=["seed", "b", "family", "split_sha256", "csr_sha256",
                                        "components", "q8", *ARMS], rows=rows))
    print(run.path)


if __name__ == "__main__":
    main()
