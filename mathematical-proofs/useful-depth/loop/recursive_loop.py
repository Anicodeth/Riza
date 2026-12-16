"""Recursive research loop for the useful-depth program (workstream E).

Each iteration turns the latest registered evidence into the next registered experiment:

  1. EVALUATE  read the newest EXP-006* record in experiments/registry.jsonl and score every
               machine-checkable hypothesis in hypotheses.json (supported / falsified / untested).
  2. DIAGNOSE  find the a-priori predictor with the most best-depth misses, and the design factor
               (n, dbar, gamma, s) whose values are most associated with its error |dL|.
  3. PROPOSE   write a pre-registered proposal (proposals/iter-<k>.json): an auto-generated hypothesis
               ("error of P is monotone in factor F"), a targeted design that sweeps F outside and
               between the values seen so far, a falsification rule and a stop rule. The proposal's
               sha256 goes into the run config before any data are generated.
  4. EXECUTE   run the design inside lab.registry as EXP-006.loop<k> (recorded even if it fails), reusing
               exp006.csbm_cell. The same run is an out-of-sample test of H2 on new graphs and new designs.
  5. RECURSE   evaluate the new record, update the auto-hypothesis verdict, and go to 2, until a stop
               rule fires (budget, no misses left, no factor associated with error, or max iterations).

Policy layer (the proposer improves itself, in the sense of Dean's distinction between self-improvement
and recursive self-improvement; see PROGRAM.md "Recursive research loop"):
  * two proposal STRATEGIES:
      - "sweep":  sweep the factor most associated with the most-missing a-priori predictor's error;
      - "screen": value-of-experiment screening. Score ~100 candidate designs with a FAST EVALUATOR (the
                  theory's node-exact best depth on one small sampled graph, about 2 s per design, instead
                  of about 1 min per executed cell) and run only the designs where the strongest a-priori
                  predictor is predicted to fail most.
  * each judged iteration records its realized information YIELD (new failures found per cell; a failure
    of the main theory, i.e. a node-exact miss, counts 3x);
  * the next strategy is chosen by UCB1 over those yields, so the loop's own track record decides how it
    proposes. The yields and UCB scores are written into every proposal (a ledger of the proposer's
    performance).

Guard rails (RESEARCH_CHARTER.md): the loop never edits evidence statuses in PROGRAM.md or any
summary; it writes *proposed* status changes into outcome files for human or independent review.
It never deletes or rewrites registry records.

Usage (from the worktree root, after committing so the registry records a clean tree):
    "E:/Work Projects/riza-venv/Scripts/python" mathematical-proofs/useful-depth/loop/recursive_loop.py \
        --iterations 2 --budget-min 25
    add --dry-run to only evaluate and write the next proposal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NUM = HERE.parent / "numerical"
sys.path.insert(0, str(NUM))
sys.path.insert(0, str(ROOT))

REGISTRY_ROOT = ROOT                            # overridable (tests use a temporary registry)
FACTORS = ("n", "dbar", "gamma", "feature_snr_s")
A_PRIORI = ("mean_field", "closed_form")        # predictors that see only (n, dbar, gamma, s)
STATUS_ORDER = ("Speculative", "Hypothesis", "Preliminary")   # the loop may never propose above this


# ---------------------------------------------------------------------------
# evidence access
# ---------------------------------------------------------------------------

def registry_entries(root: Path = ROOT) -> list[dict]:
    lines = (root / "experiments" / "registry.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def load_record(entry: dict, root: Path = ROOT) -> dict:
    data = json.loads((root / entry["path"]).read_text(encoding="utf-8"))
    return data.get("result", data)          # registry records nest the payload under "result"


def evidence_records(root: Path = ROOT) -> list[tuple[dict, dict]]:
    """Current EXP-006 record plus all completed loop records, as (entry, result) pairs.

    The superseded EXP-006 records are excluded; the current one is the last indexed 'EXP-006' entry.
    """
    entries = [e for e in registry_entries(root) if e.get("status") == "completed"]
    base = [e for e in entries if e["id"] == "EXP-006"]
    loops = [e for e in entries if e["id"].startswith("EXP-006.loop")]
    out = []
    if base:
        out.append((base[-1], load_record(base[-1], root)))
    out += [(e, load_record(e, root)) for e in loops]
    return out


def all_cells(records) -> list[dict]:
    cells = []
    for entry, res in records:
        for c in res.get("csbm", {}).get("cells", []):
            c = dict(c); c["_source"] = entry["path"]
            cells.append(c)
    return cells


def _num(v):
    if isinstance(v, str):
        return float(v)
    return v


def misses(cells, predictor):
    """Per-cell |dL| and one-SE hit for a predictor (cells where it made a finite prediction)."""
    rows = []
    for c in cells:
        p = c["Lstar_predicted"].get(predictor)
        if p is None or (isinstance(p, (int, float, str)) and not math.isfinite(_num(p))):
            continue
        rows.append({"cell": {f: c[f] for f in FACTORS}, "dL": abs(_num(p) - c["Lstar_empirical"]),
                     "hit": bool(c["Lstar_hit_within_one_se"].get(predictor)),
                     "exact": bool(c.get("Lstar_exact_match", {}).get(predictor))})
    return rows


# ---------------------------------------------------------------------------
# hypotheses
# ---------------------------------------------------------------------------

def load_hypotheses() -> list[dict]:
    return json.loads((HERE / "hypotheses.json").read_text(encoding="utf-8"))["hypotheses"]


def evaluate_hypotheses(records, hyps) -> list[dict]:
    cells = all_cells(records)
    planetoid = next((r.get("planetoid") for _, r in records if r.get("planetoid")), None)
    out = []
    for h in hyps:
        c = h.get("check")
        verdict, detail = "untested", {}
        if c and c["kind"] == "csbm_hit_rate" and cells:
            rows = misses(cells, c["predictor"])
            rate = sum(r["hit"] for r in rows) / len(rows) if rows else float("nan")
            verdict = "supported" if rate >= c["min_rate"] else "falsified"
            detail = {"hit_rate": round(rate, 4), "cells": len(rows), "min_rate": c["min_rate"],
                      "exact_rate": round(sum(r["exact"] for r in rows) / len(rows), 4) if rows else None}
            if c.get("beats"):
                other = misses(cells, c["beats"])
                orate = sum(r["hit"] for r in other) / len(other) if other else float("nan")
                detail["baseline"] = {"predictor": c["beats"], "hit_rate": round(orate, 4)}
                if not rate > orate:
                    verdict = "falsified"
        elif c and c["kind"] == "planetoid_hits" and planetoid:
            ds = planetoid["datasets"]
            hits = {k: sum(bool(d["Lstar_hit_within_one_se"].get(k)) for d in ds.values()) for k in (c["predictor"], c["baseline"])}
            verdict = "supported" if hits[c["predictor"]] >= hits[c["baseline"]] else "falsified"
            detail = {"hits": hits, "datasets": len(ds),
                      "note": "post hoc and oracle labels; cannot move status above Preliminary"}
        out.append({"id": h["id"], "verdict": verdict, "detail": detail, "current_status": h["status"],
                    "proposed_status": propose_status(h["status"], verdict)})
    return out


def propose_status(current: str, verdict: str) -> str:
    """Never proposes above Preliminary; promotion beyond needs independent review."""
    if verdict == "falsified":
        return "Hypothesis (falsified by loop; needs review)"
    if verdict == "supported" and current in ("Speculative", "Hypothesis"):
        return "Preliminary"
    return current


# ---------------------------------------------------------------------------
# diagnosis and design
# ---------------------------------------------------------------------------

def tested_pairs() -> set[tuple[str, str]]:
    """(predictor, factor) pairs whose proposal was executed and judged (has an outcome file).
    A proposal whose run failed stays on disk as history but does not block a retry."""
    out = set()
    for f in (HERE / "outcomes").glob("iter-*.json"):
        k = f.stem.split("-")[1]
        prop = HERE / "proposals" / f"iter-{k}.json"
        d = json.loads(prop.read_text(encoding="utf-8"))["diagnosis"]
        if "factor" in d:
            out.add((d["predictor"], d["factor"]))
    return out


def diagnose(cells, skip=frozenset()):
    """Most-missing a-priori predictor first; within it the factor most associated with |dL|.
    (predictor, factor) pairs already tested by earlier iterations are skipped, so each recursion
    step asks a new question. Factors with |Spearman| < 0.3 are not worth a sweep."""
    from scipy.stats import spearmanr
    cands = []
    for p in A_PRIORI:
        rows = misses(cells, p)
        n_miss = sum(not r["hit"] for r in rows)
        if not rows or n_miss == 0:
            continue
        assoc = {}
        for f in FACTORS:
            x = [r["cell"][f] for r in rows]; y = [r["dL"] for r in rows]
            if len(set(x)) < 2 or len(set(y)) < 2:
                continue
            rho = spearmanr(x, y).correlation
            if rho == rho:
                assoc[f] = round(float(rho), 4)
        for f, rho in assoc.items():
            if (p, f) not in skip and abs(rho) >= 0.3:
                cands.append((n_miss, abs(rho), p, f, assoc, rows))
    if not cands:
        return None
    n_miss, _, p, f, assoc, rows = max(cands, key=lambda t: (t[0], t[1]))
    return {"predictor": p, "misses": n_miss, "cells": len(rows), "rows": rows, "factor": f, "assoc": assoc,
            "skipped_pairs": sorted(map(list, skip))}


def design_sweep(diag, cells, k):
    """Sweep the diagnosed factor over values outside and between those seen; fix the rest at the
    values of the predictor's worst cell. Six points, never more."""
    worst = max(diag["rows"], key=lambda r: r["dL"])["cell"]
    seen = sorted({c[diag["factor"]] for c in cells})
    f = diag["factor"]
    if f == "dbar":
        vals = sorted({4, 5, 8, 12, 16, 30} - set(seen)) or [4, 8, 12, 16, 30, 40]
    elif f == "gamma":
        vals = sorted({0.2, 0.4, 0.5, 0.7, 0.8, 0.9} - set(seen))
    elif f == "feature_snr_s":
        vals = sorted({0.35, 0.75, 1.5, 3.0, 4.0} - set(seen))
    else:  # n
        vals = sorted({300, 1000, 1500} - set(seen))
    vals = vals[:6]
    base = dict(worst)
    if f != "n":
        base["n"] = 1000 if worst["n"] >= 1000 else worst["n"]   # keep iteration cost bounded
    grid = []
    for v in vals:
        cell = dict(base); cell[f] = v
        if cell["dbar"] * cell["gamma"] ** 2 <= 1:      # below detectability: still informative, keep
            pass
        grid.append(cell)
    return grid


STRATEGIES = ("sweep", "screen")


def _cells_of(record_path: str) -> list[dict]:
    return json.loads((ROOT / record_path).read_text(encoding="utf-8"))["result"]["csbm"]["cells"]


def realized_yield(proposal: dict, new_cells: list[dict]) -> dict:
    """Information yield of an executed design: new a-priori failures plus 3x main-theory failures, per cell."""
    p = proposal["diagnosis"]["predictor"]
    rows = misses(new_cells, p)
    a_miss = sum(not r["hit"] for r in rows)
    inf_pred = sum(1 for c in new_cells if isinstance(c["Lstar_predicted"].get(p), str))   # 'inf': a failure too
    node = misses(new_cells, "node_exact_accuracy")
    n_miss = sum(not r["hit"] for r in node)
    cells = max(1, len(new_cells))
    return {"apriori_predictor": p, "apriori_failures": a_miss + inf_pred, "theory_failures": n_miss,
            "cells": len(new_cells), "yield": round((a_miss + inf_pred + 3 * n_miss) / cells, 4)}


def policy_state() -> dict:
    """Per-strategy yields from judged iterations, and UCB1 scores for choosing the next strategy."""
    hist = {s_: [] for s_ in STRATEGIES}
    for f in sorted((HERE / "outcomes").glob("iter-*.json")):
        o = json.loads(f.read_text(encoding="utf-8"))
        prop = json.loads((HERE / "proposals" / f"iter-{f.stem.split('-')[1]}.json").read_text(encoding="utf-8"))
        strat = prop.get("strategy", "sweep")
        y = o.get("yield") or realized_yield(prop, _cells_of(o["record"]["path"]))
        hist.setdefault(strat, []).append(y["yield"])
    total = sum(len(v) for v in hist.values())
    ucb = {}
    for s_, ys in hist.items():
        ucb[s_] = float("inf") if not ys else round(sum(ys) / len(ys) + math.sqrt(2 * math.log(max(total, 1)) / len(ys)), 4)
    return {"yields": hist, "ucb": ucb, "n_judged": total}


def choose_strategy(state: dict) -> str:
    """UCB1; untried strategies first (inf), ties broken by STRATEGIES order."""
    best = max(STRATEGIES, key=lambda s_: (state["ucb"].get(s_, float("inf")), -STRATEGIES.index(s_)))
    return best


def strongest_apriori(cells) -> str:
    """The a-priori predictor with the highest one-SE hit rate: the one worth stress-testing."""
    rates = {}
    for p in A_PRIORI:
        rows = misses(cells, p)
        if rows:
            rates[p] = sum(r["hit"] for r in rows) / len(rows)
    return max(rates, key=rates.get)


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def design_screen(cells, k, n_pick: int = 6, n_screen: int = 600, record: bool = True, candidates=None):
    """Value-of-experiment screening with the theory as a fast evaluator.

    The screen is itself a stochastic experiment (it samples graphs), so it runs inside its own
    lab.registry context, EXP-006.loop<k>-screen, and attaches EVERY candidate's result before the
    proposal is built. An interrupted or failed screen is therefore recorded as failed.
    """
    if record:
        from lab.registry import Registry
        with Registry(REGISTRY_ROOT).run(f"EXP-006.loop{k}-screen", hypothesis="value-of-experiment screening (fast evaluator)",
                                sources=["oono2020", "wu2019"], seeds=[20261216 + 1000 * k + 1],
                                config={"n_pick": n_pick, "n_screen": n_screen,
                                        "loop_code_sha256_lf": _lf_sha256(Path(__file__))},
                                packages=["numpy", "scipy"], title=f"Loop iteration {k}: screening candidate designs") as run:
            p, grid, info = design_screen(cells, k, n_pick, n_screen, record=False, candidates=candidates)
            run.attach_result({"strongest_apriori": p, "picked_grid": grid, **info})
        info = {kk: v for kk, v in info.items() if kk != "all_candidates"}
        info["screen_record"] = {"path": str(run.path.relative_to(REGISTRY_ROOT)).replace("\\", "/"), "sha256": run.sha256}
        return p, grid, info
    import numpy as np
    import usefuldepth as ud
    p = strongest_apriori(cells)
    seen = {(c["dbar"], c["gamma"], c["feature_snr_s"]) for c in cells}
    cands = candidates if candidates is not None else [
        (d, g, s_) for d in (4, 5, 6, 8, 10, 12, 16, 20, 30) for g in (0.3, 0.5, 0.7, 0.9)
        for s_ in (0.5, 1.0, 2.0) if (d, g, s_) not in seen]
    Ls = list(range(0, 25))
    rng = np.random.default_rng(20261216 + 1000 * k + 1)
    scored = []
    for d, g, s_ in cands:
        A, y, _, _ = ud.sample_csbm(n_screen, d, g, rng)
        lam, U = np.linalg.eigh(ud.normalized_adjacency(A).toarray())
        node = int(np.argmax(ud.node_exact_accuracy(lam, U, s_ * (y - 0.5), y, 1.0, Ls, n_grid=101, n_refine=1)))
        S2 = 0.25 * s_ * s_
        if p == "mean_field":
            ap = int(np.argmax(ud.mean_field_J(n_screen, d, g, S2, Ls)["J"]))
        else:
            mf = ud.mean_field_J(n_screen, d, g, S2, Ls)
            cf = ud.closed_form_Lstar(n_screen, mf["kappa"], abs(mf["lam_s"]), min(mf["R_edge"], 0.999), mf["eps"], S2) if mf["eps"] < 1 else 0.0
            ap = 99 if math.isinf(cf) else int(round(cf))
        scored.append({"dbar": d, "gamma": g, "feature_snr_s": s_, "screen_node_exact": node, "screen_apriori": ap,
                       "predicted_dL": abs(ap - node)})
    scored.sort(key=lambda r: (-r["predicted_dL"], r["dbar"], r["gamma"], r["feature_snr_s"]))
    picked, used = [], set()
    for r in scored:                      # diversity: at most one pick per (dbar, gamma)
        if (r["dbar"], r["gamma"]) in used:
            continue
        used.add((r["dbar"], r["gamma"])); picked.append(r)
        if len(picked) == n_pick:
            break
    grid = [{"n": 1000, "dbar": r["dbar"], "gamma": r["gamma"], "feature_snr_s": r["feature_snr_s"]} for r in picked]
    return p, grid, {"candidates": len(scored), "n_screen": n_screen, "picked": picked,
                     "predicted_dL_distribution": sorted(r["predicted_dL"] for r in scored),
                     "all_candidates": scored}


def make_proposal(k, records, evaluation, diag, grid, parent):
    if diag.get("strategy") == "screen":
        auto_h = {
            "id": f"UD-AUTO-{k}",
            "statement": (f"The a-priori predictor '{diag['predictor']}' misses the one-SE set at least half of the "
                          f"{len(grid)} designs that the fast evaluator ranked as its worst (out of "
                          f"{diag['screening']['candidates']} screened)."),
            "status": "Hypothesis",
            "generated_by": "recursive_loop.py strategy 'screen' (value-of-experiment screening with Theorem B as fast evaluator)",
            "falsification": "It hits the one-SE set in more than half of the screened designs (the screen did not find real failures).",
        }
        return {
            "iteration": k, "date": date.today().isoformat(), "strategy": "screen", "policy": diag["policy"],
            "parent_records": [{"path": e["path"], "sha256": e["sha256"]} for e, _ in records],
            "evaluation_of_registered_hypotheses": evaluation,
            "diagnosis": {kk: v for kk, v in diag.items() if kk not in ("rows", "policy")},
            "auto_hypothesis": auto_h,
            "also_tests": "H2 out of sample, at designs chosen to be hard",
            "design": {"cells": grid, "graphs_per_cell": 6, "feature_draws_per_graph": 6, "L_grid": list(range(0, 33)),
                       "seed": 20261216 + 1000 * k},
            "stop_rules": ["budget exhausted", "max iterations"],
            "guard_rails": "Statuses are proposed only; PROGRAM.md and summaries are edited by humans after review.",
            "parent": parent,
        }
    sign = diag["assoc"][diag["factor"]]
    direction = "increasing" if sign > 0 else "decreasing"
    auto_h = {
        "id": f"UD-AUTO-{k}",
        "statement": (f"The best-depth error |dL| of the a-priori predictor '{diag['predictor']}' is monotone "
                      f"{direction} in {diag['factor']} (Spearman on the cells seen so far: {sign})."),
        "status": "Hypothesis",
        "generated_by": "recursive_loop.py (diagnose: most-missing a-priori predictor, most-associated factor)",
        "falsification": (f"On the new cells, Spearman({diag['factor']}, |dL|) has the opposite sign of {sign} "
                          "or absolute value below 0.3."),
    }
    return {
        "iteration": k, "date": date.today().isoformat(), "strategy": "sweep", "policy": diag.get("policy"),
        "parent_records": [{"path": e["path"], "sha256": e["sha256"]} for e, _ in records],
        "evaluation_of_registered_hypotheses": evaluation,
        "diagnosis": {kk: v for kk, v in diag.items() if kk not in ("rows", "policy")},
        "auto_hypothesis": auto_h,
        "also_tests": "H2 out of sample (node-exact hit rate on new graphs and new design points)",
        "design": {"cells": grid, "graphs_per_cell": 6, "feature_draws_per_graph": 6, "L_grid": list(range(0, 33)),
                   "seed": 20261216 + 1000 * k},
        "stop_rules": ["budget exhausted", "no a-priori predictor misses", "no factor associated with error",
                       "auto-hypothesis falsified twice in a row", "max iterations"],
        "guard_rails": "Statuses are proposed only; PROGRAM.md and summaries are edited by humans after review.",
        "parent": parent,
    }


def write_json(path: Path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------

def execute(proposal, proposal_path, proposal_sha):
    import numpy as np
    import exp006
    from lab.registry import Registry
    k = proposal["iteration"]
    d = proposal["design"]
    reg = Registry(REGISTRY_ROOT)
    with reg.run(f"EXP-006.loop{k}", hypothesis=proposal["auto_hypothesis"]["id"] + " + H2 out-of-sample",
                 sources=["oono2020", "kipf2017", "wu2019", "rusch2023"],
                 config={"proposal": str(proposal_path.relative_to(ROOT)).replace("\\", "/"),
                         "proposal_sha256": proposal_sha, "design": d,
                         "core_code_sha256_lf": exp006._lf_sha256(NUM / "usefuldepth.py"),
                         "experiment_code_sha256_lf": exp006._lf_sha256(NUM / "exp006.py"),
                         "loop_code_sha256_lf": exp006._lf_sha256(Path(__file__))},
                 seeds=[d["seed"]], packages=["numpy", "scipy"],
                 title=f"Recursive loop iteration {k}: {proposal['auto_hypothesis']['statement'][:120]}") as run:
        rng = np.random.default_rng(d["seed"])
        cells = []
        for c in d["cells"]:
            t = time.time()
            dbar = int(c["dbar"]) if float(c["dbar"]).is_integer() else float(c["dbar"])  # seeds need ints
            cell = exp006.csbm_cell(int(c["n"]), dbar, float(c["gamma"]), float(c["feature_snr_s"]),
                                    d["graphs_per_cell"], d["feature_draws_per_graph"], d["L_grid"], rng,
                                    label=f"loop{k}")
            cell["seconds"] = round(time.time() - t, 2)
            cells.append(cell)
            print(f"[loop{k}] {c} L*emp={cell['Lstar_empirical']} pred={cell['Lstar_predicted']}", flush=True)
        run.add_limitation("Auto-generated design; 6 cells, 6 graphs per cell; linear SGC only.")
        run.attach_result(exp006.sanitize({"csbm": {"cells": cells, "L_grid": d["L_grid"],
                                                    "graphs_per_cell": d["graphs_per_cell"],
                                                    "feature_draws_per_graph": d["feature_draws_per_graph"]},
                                           "proposal": proposal}))
    return run.path, run.sha256


def judge_auto(proposal, new_cells):
    from scipy.stats import spearmanr
    y = realized_yield(proposal, new_cells)
    if proposal.get("strategy") == "screen":
        p = proposal["diagnosis"]["predictor"]
        fails = y["apriori_failures"]
        ok = fails * 2 >= len(new_cells)
        node = misses(new_cells, "node_exact_accuracy")
        return {"auto_hypothesis": proposal["auto_hypothesis"]["id"], "strategy": "screen", "yield": y,
                "verdict": "supported" if ok else "falsified",
                "apriori_failures": fails, "cells": len(new_cells),
                "screen_predicted_vs_realized": [
                    {"design": {k_: c[k_] for k_ in ("dbar", "gamma", "feature_snr_s")},
                     "realized_Lstar": c["Lstar_empirical"], "realized_apriori": c["Lstar_predicted"].get(p),
                     "realized_node_exact": c["Lstar_predicted"].get("node_exact_accuracy")} for c in new_cells],
                "H2_out_of_sample": {"node_exact_hit": sum(r["hit"] for r in node), "node_exact_exact": sum(r["exact"] for r in node),
                                     "cells": len(node),
                                     "mean_field_hit": sum(r["hit"] for r in misses(new_cells, "mean_field")),
                                     "gap_only_hit": sum(r["hit"] for r in misses(new_cells, "gap_only"))},
                "proposed_status": "Preliminary" if ok else "Hypothesis (falsified by loop; needs review)"}
    diag = proposal["diagnosis"]; f = diag["factor"]; p = diag["predictor"]
    rows = misses(new_cells, p)
    x = [r["cell"][f] for r in rows]; dls = [r["dL"] for r in rows]     # do not reuse `y` (the yield dict)
    rho = spearmanr(x, dls).correlation if len(set(x)) > 1 and len(set(dls)) > 1 else float("nan")
    sign = diag["assoc"][f]
    ok = rho == rho and abs(rho) >= 0.3 and (rho > 0) == (sign > 0)
    node = misses(new_cells, "node_exact_accuracy")
    return {"auto_hypothesis": proposal["auto_hypothesis"]["id"], "strategy": "sweep", "yield": y,
            "verdict": "supported" if ok else "falsified",
            "spearman_new_cells": None if rho != rho else round(float(rho), 4),
            "dL_by_factor": sorted(zip(x, dls)),
            "H2_out_of_sample": {"node_exact_hit": sum(r["hit"] for r in node), "node_exact_exact": sum(r["exact"] for r in node),
                                 "cells": len(node),
                                 "mean_field_hit": sum(r["hit"] for r in misses(new_cells, "mean_field")),
                                 "gap_only_hit": sum(r["hit"] for r in misses(new_cells, "gap_only"))},
            "proposed_status": "Preliminary" if ok else "Hypothesis (falsified by loop; needs review)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=1)
    ap.add_argument("--budget-min", type=float, default=25.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    hyps = load_hypotheses()
    k = 1 + len(list((HERE / "proposals").glob("iter-*.json")))
    parent = None
    for it in range(args.iterations):
        records = evidence_records()
        cells = all_cells(records)
        evaluation = evaluate_hypotheses(records, hyps)
        state = policy_state()
        strategy = choose_strategy(state)
        print(f"[policy] yields={state['yields']} ucb={state['ucb']} -> strategy={strategy}")
        if strategy == "screen":
            p_, grid, screening = design_screen(cells, k)
            diag = {"predictor": p_, "strategy": "screen", "screening": screening, "policy": state}
        else:
            diag = diagnose(cells, frozenset(tested_pairs()))
            if diag is None:
                print("stop: no a-priori misses or no associated factor"); break
            diag["policy"] = state
            grid = design_sweep(diag, cells, k)
        if not grid:
            print("stop: design space exhausted"); break
        proposal = make_proposal(k, records, evaluation, diag, grid, parent)
        if args.dry_run:
            print(json.dumps({kk: proposal[kk] for kk in ("auto_hypothesis", "diagnosis", "design")}, indent=1)[:3000])
            print(json.dumps(evaluation, indent=1)[:2000])
            break
        ppath = HERE / "proposals" / f"iter-{k}.json"
        psha = write_json(ppath, proposal)       # pre-registration: written before any data exist
        print(f"[loop] wrote {ppath.name} sha256={psha[:16]}: {proposal['auto_hypothesis']['statement']}")
        if (time.time() - t0) / 60 > args.budget_min:
            print("stop: budget exhausted before execution"); break
        rpath, rsha = execute(proposal, ppath, psha)
        new = json.loads(Path(rpath).read_text(encoding="utf-8"))["result"]["csbm"]["cells"]
        outcome = judge_auto(proposal, new)
        outcome.update({"record": {"path": str(Path(rpath).relative_to(ROOT)).replace("\\", "/"), "sha256": rsha},
                        "proposal": {"path": f"mathematical-proofs/useful-depth/loop/proposals/{ppath.name}", "sha256": psha},
                        "evaluation_after": evaluate_hypotheses(evidence_records(), hyps)})
        write_json(HERE / "outcomes" / f"iter-{k}.json", outcome)
        print(f"[loop] iter {k} [{outcome['strategy']}]: {outcome['verdict']} yield={outcome['yield']['yield']}; H2 oos {outcome['H2_out_of_sample']}")
        parent = {"iteration": k, "verdict": outcome["verdict"]}
        k += 1
        if (time.time() - t0) / 60 > args.budget_min:
            print("stop: budget exhausted"); break


if __name__ == "__main__":
    main()
