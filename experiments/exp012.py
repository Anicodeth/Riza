"""EXP-012. Protocol in research/active/exp012-disagreement/PLAN.md."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import optimize, stats
import torch

from lab import registry

SEEDS = range(12000, 12040)
MEMBERS, STEPS = 5, 200
SIZES = dict(train=256, val=1000, iid=4000, shift=4000)
SCORES = ["ens_mi", "ens_entropy", "single_ts_entropy", "ens_maxprob", "single_ts_maxprob", "single_entropy"]


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def draw(seed):
    rng = np.random.default_rng(seed)
    out = {}
    for name, n in SIZES.items():
        y = rng.integers(0, 3, n)
        x = rng.standard_normal((n, 8))
        x[np.arange(n), y] += 2.
        if name == "shift":
            x[:, 3:] += 3.
        out[name] = (x, y)
    return out


def bayes(x):
    z = 2*x[:, :3]
    z = np.exp(z-z.max(1, keepdims=True))
    return z/z.sum(1, keepdims=True)


def train(x, y, steps, seed):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                              torch.nn.ReLU(), torch.nn.Linear(64, 3)).double()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(xt), yt).backward()
        opt.step()
    return lambda a: net(torch.from_numpy(a)).detach().numpy()


def softmax(z):
    z = np.exp(z-z.max(1, keepdims=True))
    return z/z.sum(1, keepdims=True)


def entropy(p):
    return -(p*np.log(np.clip(p, 1e-300, None))).sum(-1)


def temperature(logits, y):
    def nll(t):
        z = logits/np.exp(t)
        return -(z[np.arange(len(y)), y]-np.log(np.exp(z-z.max(1, keepdims=True)).sum(1))-z.max(1)).mean()
    return float(np.exp(optimize.minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def auroc(score, pos, neg):
    """P(score of a positive > score of a negative), ties one half. None if either group is empty."""
    if not pos.any() or not neg.any():
        return None
    r = stats.rankdata(np.concatenate([score[pos], score[neg]]))
    n1, n0 = pos.sum(), neg.sum()
    return float((r[:n1].sum()-n1*(n1+1)/2)/(n1*n0))


def ece(p, y, bins=15):
    conf, hit = p.max(1), p.argmax(1) == y
    idx = np.minimum((conf*bins).astype(int), bins-1)
    return float(sum(abs(hit[idx == b].mean()-conf[idx == b].mean())*np.mean(idx == b)
                     for b in range(bins) if np.any(idx == b)))


def scores(data, seed):
    """Fit the ensemble and the single model; return test probabilities and scores. Test labels unused."""
    (xtr, ytr), (xv, yv) = data["train"], data["val"]
    x = np.vstack([data["iid"][0], data["shift"][0]])
    members = np.stack([softmax(train(xtr, ytr, STEPS, 100*seed+m)(x)) for m in range(MEMBERS)])
    single = train(xtr, ytr, MEMBERS*STEPS, 100*seed+50)
    t = temperature(single(xv), yv)
    raw = softmax(single(x))
    ts = softmax(single(x)/t)
    mean = members.mean(0)
    s = dict(ens_mi=entropy(mean)-entropy(members).mean(0), ens_entropy=entropy(mean),
             single_ts_entropy=entropy(ts), ens_maxprob=1-mean.max(1), single_ts_maxprob=1-ts.max(1),
             single_entropy=entropy(raw))
    return dict(ens=mean, single=ts, raw=raw), s, t


def cell(seed, run):
    data = draw(seed)
    run.datasets.append(registry.Dataset(f"draw-{seed}", "ambig-v1", digest(*[a for v in data.values() for a in v])))
    probs, s, t = scores(data, seed)
    x = np.vstack([data["iid"][0], data["shift"][0]])
    y = np.concatenate([data["iid"][1], data["shift"][1]])
    star = bayes(x)
    conf, best = star.max(1), star.argmax(1)
    ambiguous = conf <= .6
    owner = dict(ens_mi="ens", ens_entropy="ens", ens_maxprob="ens",
                 single_ts_entropy="single", single_ts_maxprob="single", single_entropy="raw")
    subsets = dict(pooled=np.ones(len(y), bool), iid=np.arange(len(y)) < SIZES["iid"],
                   shift=np.arange(len(y)) >= SIZES["iid"])
    row = dict(seed=seed, temperature=t, frozen=digest(*probs.values(), *s.values()), auroc={}, errors={},
               ambiguous={k: int((ambiguous & m).sum()) for k, m in subsets.items()}, acc={}, ece={})
    for model, p in probs.items():
        wrong = (conf >= .9) & (p.argmax(1) != best)
        row["errors"][model] = {k: int((wrong & m).sum()) for k, m in subsets.items()}
        row["acc"][model] = {k: float(np.mean(p[m].argmax(1) == y[m])) for k, m in subsets.items()}
        row["ece"][model] = {k: ece(p[m], y[m]) for k, m in subsets.items()}
    for name, score in s.items():
        wrong = (conf >= .9) & (probs[owner[name]].argmax(1) != best)
        row["auroc"][name] = {k: auroc(score, wrong & m, ambiguous & m) for k, m in subsets.items()}
    return row


def summary(d):
    boot = np.random.default_rng(112).choice(d, (20000, len(d))).mean(1)
    half = stats.t.ppf([.975, .9875], len(d)-1)*stats.sem(d)
    return dict(n=len(d), mean=float(d.mean()), sd=float(d.std(ddof=1)),
                ci95=[float(d.mean()-half[0]), float(d.mean()+half[0])],
                ci975=[float(d.mean()-half[1]), float(d.mean()+half[1])],
                bootstrap=np.quantile(boot, [.0125, .9875]).tolist(),
                method="paired replicate t intervals and percentile bootstrap, AUROC units")


CONTRASTS = dict(d1=("ens_mi", "single_ts_entropy"), d2=("ens_mi", "ens_entropy"))


def main():
    torch.set_num_threads(2)
    config = dict(command="OPENBLAS_NUM_THREADS=1 python -m experiments.exp012",
                  source_ref=os.environ.get("RIZA_SOURCE_REF", "see git"),
                  sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  sizes=SIZES, members=MEMBERS, member_steps=STEPS, single_steps=MEMBERS*STEPS,
                  mlp="8-64-64-3 relu float64", optimizer="adam lr 1e-2 wd 1e-4 full batch",
                  ambiguous="bayes max <= 0.6", epistemic_error="bayes max >= 0.9 and model argmax != bayes argmax",
                  contrasts=CONTRASTS, torch=torch.__version__, rows="JSON Lines, one per replicate")
    with registry.run("EXP-012", hypothesis="exp012-disagreement", open_problems=["Q-004"],
                      sources=["lakshminarayanan2017", "guo2017"],
                      title="Ensemble disagreement versus ambiguity at matched compute",
                      config=config, seeds=list(SEEDS), packages=["numpy", "scipy", "torch"]) as run:
        run.add_limitation("Synthetic Gaussian classes with a known Bayes posterior, small MLPs, one shift type.")
        rows, paired = [], {k: [] for k in CONTRASTS}
        for seed in SEEDS:
            t = time.perf_counter()
            row = cell(seed, run)
            row["seconds"] = time.perf_counter()-t
            rows.append(json.dumps(row, separators=(",", ":")))
            for key, (a, b) in CONTRASTS.items():
                va, vb = row["auroc"][a]["pooled"], row["auroc"][b]["pooled"]
                if va is None or vb is None:
                    run.note_failure(f"{key}: no epistemic errors or no ambiguous points", seed=seed)
                    continue
                paired[key].append(va-vb)
                run.log_metric(key, va-vb, seed=seed, split="test")
        for key, d in paired.items():
            run.set_uncertainty(key, **summary(np.array(d)))
        run.attach_result(dict(rows_jsonl="\n".join(rows)+"\n"))
    print(run.path)


if __name__ == "__main__":
    main()
