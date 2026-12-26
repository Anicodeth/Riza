"""EXP-013. Matched nonlinear GCN ablations. See the protocol for estimands."""
import hashlib
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
from scipy.stats import t

from lab import registry

SEEDS = list(range(132600, 132640))
FAMILIES = ("same", "cross")
ARMS = {"plain8": (8, 0.), "aligned8": (8, .1), "shuffled8": (8, .1),
        "detached8": (8, .1), "plain2": (2, 0.), "MLP": (0, 0.)}
EPOCHS = 80


def draw(seed, family):
    """Paired random numbers across regimes, including splits and initial weights."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.repeat([-1., 1.], 128))
    ids = np.stack([rng.permutation(np.flatnonzero(y == c)) for c in (-1, 1)])
    splits = tuple(i.ravel() for i in np.split(ids, [16, 32], axis=1))
    x = rng.normal(size=(256, 16)) + .25 * y[:, None]
    same, cross = (12, 2) if family == "same" else (2, 12)
    prob = np.where(y[:, None] == y, same / 127, cross / 128)
    upper = np.triu(rng.random(prob.shape) < prob, 1)
    adj = (upper | upper.T) + np.eye(256)
    scale = adj.sum(1) ** -.5
    p = csr_matrix(adj * (scale[:, None] * scale))
    perm = rng.permutation(len(y))
    initial = [rng.normal(size=(16, 16)) * np.sqrt(2 / 16) for _ in range(9)]
    initial.append(rng.normal(size=16) / 4)
    digest = hashlib.sha256()
    for z in (x, y, adj, *splits, perm, *initial):
        digest.update(z.astype("<f8").tobytes())
    return p, x, y, splits, perm, initial, digest.hexdigest()


def forward(p, x, weights, a, order):
    h = np.maximum(x @ weights[0], 0)
    residual = h[order]
    history = [(x, h)]
    for w in weights[1:-1]:
        mixed = (1 - a) * (p @ h) + a * residual
        h = np.maximum(mixed @ w, 0)
        history.append((mixed, h))
    return h @ weights[-1], history


def backward(p, weights, a, order, history, delta, detach):
    """P is symmetric. Accumulate skip gradients in original node order."""
    grads = [None] * len(weights)
    grads[-1] = history[-1][1].T @ delta
    dh = delta[:, None] * weights[-1]
    skip = np.zeros_like(dh)
    for i in range(len(history) - 1, 0, -1):
        mixed, h = history[i]
        dz = dh * (h > 0)
        grads[i] = mixed.T @ dz
        dm = dz @ weights[i].T
        if a and not detach:
            skip[order] += a * dm
        dh = (1 - a) * (p @ dm)
    x, h0 = history[0]
    grads[0] = x.T @ ((dh + skip) * (h0 > 0))
    return grads


def fit(p, x, tr, yt, va, yv, perm, initial, arm):
    depth, a = ARMS[arm]
    order = perm if arm == "shuffled8" else np.arange(len(x))
    w = [z.copy() for z in initial[:depth + 1] + initial[-1:]]
    m, v = [[np.zeros_like(z) for z in w] for _ in range(2)]
    best = np.inf
    for epoch in range(1, EPOCHS + 1):
        logits, history = forward(p, x, w, a, order)
        delta = np.zeros(len(x))
        delta[tr] = -yt * expit(-yt * logits[tr]) / len(tr)
        grad = backward(p, w, a, order, history, delta, arm == "detached8")
        for i, g in enumerate(grad):
            g += .0005 * w[i]
            m[i] = .9 * m[i] + .1 * g
            v[i] = .999 * v[i] + .001 * g**2
            w[i] -= .01 * (m[i] / (1 - .9**epoch)) / (np.sqrt(v[i] / (1 - .999**epoch)) + 1e-8)
        if epoch % 5 == 0:
            z, h = forward(p, x, w, a, order)
            loss = np.logaddexp(0, -yv * z[va]).mean()
            if not np.isfinite(loss):
                raise ArithmeticError("nonfinite validation loss")
            if loss < best:
                best = loss
                chosen = epoch, float(loss), z, h[-1][1]
    return chosen


def score(y, z, h):
    hc = h - h.mean(0)
    yc = y - y.mean()
    energy = float((hc**2).sum())
    fraction = float(((yc @ hc)**2).sum() / ((yc @ yc) * energy)) if energy else 0.
    return dict(correct=int(((z >= 0) == (y > 0)).sum()), variance=energy / len(y),
                projection=fraction, nll=float(np.logaddexp(0, -y * z).mean()))


def main():
    config = dict(source_ref=os.environ.get("RIZA_SOURCE_REF", "see git"),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  arms=ARMS, epochs=EPOCHS, lr=.01, l2=.0005, checkpoint_every=5,
                  split=[32, 32, 192], generator="paired-block-256 v1", width=16)
    with registry.run("EXP-013", hypothesis="exp013-residual", open_problems=["Q-006"],
                      title="Initial residuals and useful signal in trained GCNs",
                      sources=["oono2020", "chen2020"], seeds=SEEDS, config=config,
                      packages=["numpy", "scipy"]) as run:
        run.add_limitation("Synthetic transductive binary graphs only. One initialization per draw.")
        run.add_limitation("Reinjection alters optimization and forward mixing. Not full GCNII.")
        rows = []
        run.attach_result(dict(trials=rows))
        contrasts = {}
        for seed in SEEDS:
            for family in FAMILIES:
                p, x, y, (tr, va, te), perm, initial, digest = draw(seed, family)
                run.datasets.append(registry.Dataset(f"{seed}-{family}", "v1", digest))
                counts = {}
                for arm in ARMS:
                    ep, loss, z, h = fit(p, x, tr, y[tr], va, y[va], perm, initial, arm)
                    row = score(y[te], z[te], h[te])
                    rows.append(dict(seed=seed, family=family, arm=arm, epoch=ep,
                                     val_nll=loss, **row))
                    counts[arm] = row["correct"]
                for base in ("plain8", "shuffled8"):
                    key = f"{family}_vs_{base}_pp"
                    d = 100 * (counts["aligned8"] - counts[base]) / len(te)
                    contrasts.setdefault(key, []).append(d)
                    run.log_metric(key, d, seed=seed, split="test")
        for key, ds in contrasts.items():
            n = len(ds)
            avg = float(np.mean(ds))
            half = float(t.ppf(1 - .05 / 8, n - 1) * np.std(ds, ddof=1) / np.sqrt(n))
            run.set_uncertainty(key, mean=avg, n=n, ci=[avg - half, avg + half],
                                method="paired t, Bonferroni 98.75% per interval")


if __name__ == "__main__":
    main()
