"""Deterministic, dependency-free CPU investigations.

These are mechanism probes, not original-paper benchmark replications.
"""
from __future__ import annotations
import math
import random
import statistics
from typing import Sequence

SEEDS = (11, 23, 37, 53, 71)
TEMPERATURES = [0.25+i*0.025 for i in range(151)]

def sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    exp = math.exp(z)
    return exp / (1 + exp)

def metrics(samples: Sequence[tuple[float,int]], t: float, bins: int = 10) -> dict[str,float]:
    if not samples or t <= 0:
        raise ValueError("nonempty samples and positive temperature required")
    groups = [[] for _ in range(bins)]
    nll = brier = correct = 0.0
    for z,y in samples:
        p = sigmoid(z/t)
        p = max(1e-15, min(1-1e-15,p))
        nll -= y*math.log(p)+(1-y)*math.log(1-p)
        brier += (p-y)**2
        pred = int(p >= 0.5)
        ok = int(pred == y)
        correct += ok
        conf = max(p,1-p)
        groups[min(bins-1,int(conf*bins))].append((conf,ok))
    n = len(samples)
    ece = sum(abs(sum(p for p,_ in b) - sum(y for _,y in b))/n for b in groups if b)
    return {"nll":nll/n,"brier":brier/n,"accuracy":correct/n,"ece":ece}

def synthetic(seed: int, n: int, true_shift: float = 1.0) -> list[tuple[float,int]]:
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        latent = rng.gauss(0,1.5)
        y = int(rng.random() < sigmoid(latent*true_shift))
        data.append((latent*2.5,y))
    return data

def calibration() -> dict:
    rows = []
    for seed in SEEDS:
        val = synthetic(seed, 1200)
        test = synthetic(seed+10000, 2400)
        shift = synthetic(seed+20000, 2400, true_shift=0.45)
        temperature = min(TEMPERATURES, key=lambda t: metrics(val,t)["nll"])
        rows.append({"seed":seed,"temperature":temperature,
                     "baseline":metrics(test,1),"scaled":metrics(test,temperature),
                     "shift_baseline":metrics(shift,1),"shift_scaled":metrics(shift,temperature)})
    def aggregate(group: str) -> dict:
        return {key:{"mean":statistics.mean(row[group][key] for row in rows),
                     "sd":statistics.stdev(row[group][key] for row in rows)}
                for key in rows[0][group]}
    return {"id":"EXP-001","title":"Temperature scaling under distribution shift",
            "domain":"AI reliability","source_ids":["guo2017"],"status":"Preliminary",
            "method":"Binary synthetic logits with known overconfidence. Tune temperature on separate validation data by minimum negative log likelihood. Evaluate held-out IID and shifted labels over five seeds.",
            "limitations":"Synthetic binary data; temperature grid; no trained neural network. This is a mechanism probe, not a reproduction of the paper's datasets or reported benchmark.",
            "falsification":"Scaling fails to improve held-out mean NLL, or improves IID while harming shifted NLL.",
            "seeds":list(SEEDS),"config":{"validation_n":1200,"test_n":2400,"shift_n":2400,"logit_multiplier":2.5,"shift_factor":0.45,"ece_bins":10,"temperature_grid":[TEMPERATURES[0],TEMPERATURES[-1],0.025]},
            "metrics":{"baseline":aggregate("baseline"),"scaled":aggregate("scaled"),
                       "shift_baseline":aggregate("shift_baseline"),"shift_scaled":aggregate("shift_scaled")},"runs":rows}

def diffusion_step(x: list[float], skip: float, initial: list[float]) -> list[float]:
    size=len(x)
    return [(1-skip)*(x[(i-1)%size]+x[i]+x[(i+1)%size])/3+skip*initial[i] for i in range(size)]

def graph_diffusion() -> dict:
    depths = [0,1,2,4,8,16,32,64]
    records=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        initial=[rng.gauss(0,1) for _ in range(40)]
        for skip,name in [(0.0,"Plain diffusion"),(0.15,"Initial residual")]:
            x=initial[:]
            base=statistics.pvariance(initial)
            for depth in range(65):
                if depth in depths:
                    records.append({"seed":seed,"depth":depth,"method":name,
                                    "variance_ratio":statistics.pvariance(x)/base})
                x=diffusion_step(x,skip,initial)
    summary=[]
    for depth in depths:
        for method in ("Plain diffusion","Initial residual"):
            data=[r["variance_ratio"] for r in records if r["method"]==method and r["depth"]==depth]
            summary.append({"depth":depth,"method":method,"mean":statistics.mean(data),"sd":statistics.stdev(data)})
    return {"id":"EXP-002","title":"Depth and representation collapse in graph diffusion","domain":"Graph learning",
            "source_ids":["oono2020"],"status":"Preliminary",
            "method":"Repeated normalized averaging on a 40-node cycle with self loops; compare plain propagation to 0.15 initial-feature residual. Five independent random initial signals.",
            "limitations":"Linear scalar diffusion, synthetic regular graph, no learning or attention; not a full GNN or original benchmark replication.",
            "falsification":"Feature variance does not decay with plain diffusion, or residual fails to retain more variance at depth 64.",
            "seeds":list(SEEDS),"config":{"nodes":40,"depths":depths,"skip_values":[0,0.15]},"series":summary,"runs":records}
