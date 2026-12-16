"""Deterministic research-cycle runner and public bundle exporter."""
from __future__ import annotations
import datetime as dt
import platform
import sys
from pathlib import Path
from typing import Callable
from . import __version__
from .agents import consult, provider_from_env
from .experiments import calibration, graph_diffusion
from .io import ROOT, read_json, write_json, sha256
from .models import Paper, Claim
from .publish import load_corrections, load_findings, load_tensions
from .review import public_publications
from .registry import Registry, Run
from .sources import discover

PUBLIC="website/public"  # served by the Next.js site; imported at build time

def current_commit() -> str:
    state=Registry().git()
    return state.commit if state.commit!="unknown" else "uncommitted"

def _log_raw_metrics(run: Run, result: dict) -> None:
    """Copy seed-level observations and their across-seed summaries into the registry record."""
    if result["id"]=="EXP-001":
        for row in result["runs"]:
            for split in ("baseline","scaled","shift_baseline","shift_scaled"):
                for name,value in row[split].items():
                    run.log_metric(name,value,seed=row["seed"],split=split)
            run.log_metric("temperature",row["temperature"],seed=row["seed"],split="validation")
        for split,values in result["metrics"].items():
            for name,s in values.items():
                run.set_uncertainty(f"{split}.{name}",mean=s["mean"],sd=s["sd"],n=len(result["seeds"]),
                                    method="sample sd across seeds")
    elif result["id"]=="EXP-002":
        for r in result["runs"]:
            run.log_metric("variance_ratio",r["variance_ratio"],seed=r["seed"],depth=r["depth"],method=r["method"])
        for s in result["series"]:
            run.set_uncertainty(f"variance_ratio[{s['method']},depth={s['depth']}]",mean=s["mean"],sd=s["sd"],
                                n=len(result["seeds"]),method="sample sd across seeds")

def run_registered(registry: Registry, experiment: Callable[[], dict], *, experiment_id: str,
                   day: str, projects: list[dict], problems: list[dict]) -> tuple[dict, Run]:
    """Execute one experiment inside the registry; the result payload is unchanged."""
    project=next((p for p in projects if p.get("experiment_id")==experiment_id),None)
    with registry.run(experiment_id,day=day,hypothesis=project["id"] if project else None) as rec:
        result=experiment()
        result["provenance"]={"lab_version":__version__,"python":sys.version.split()[0],"platform":platform.system(),
            "commit":current_commit(),"experiment_code_sha256":sha256(ROOT/"lab/experiments.py"),"run_day":day}
        rec.title=result["title"]
        rec.sources=list(result["source_ids"])
        rec.open_problems=[q["id"] for q in problems if q["source_id"] in result["source_ids"]]
        rec.config={**result["config"],"experiment_code_sha256":result["provenance"]["experiment_code_sha256"]}
        rec.seeds=list(result["seeds"])
        rec.add_limitation(result["limitations"])
        _log_raw_metrics(rec,result)
        rec.attach_result(result)
    return result,rec

def run(*, day: str, live: bool=False, llm: bool=False, output: Path=ROOT) -> dict:
    dt.date.fromisoformat(day)
    out=output.resolve()
    papers=read_json(ROOT/"knowledge-base/papers.json")
    projects=read_json(ROOT/"research/active/projects.json")
    problems=read_json(ROOT/"research/open-problems/backlog.json")
    for p in papers: Paper(**p).validate()
    status={"mode":"live" if live else "offline","discovery":"curated sources only","agent_mode":"disabled"}
    # Retain previously reviewed public metadata, without upgrading candidate status.
    previous=ROOT/PUBLIC/"data.json"
    if previous.exists():
        known={p["id"]:p for p in papers}
        for p in read_json(previous).get("papers",[]):
            Paper(**p).validate()
            known.setdefault(p["id"],p)
        papers=list(known.values())
    focus=problems[dt.date.fromisoformat(day).toordinal()%len(problems)]
    status["focus_problem"]=focus["id"]
    if live:
        try:
            fresh,digest=discover(20)
            known={p["id"]:p for p in papers}
            for p in fresh: known.setdefault(p.id,p.to_dict())
            papers=list(known.values())
            status.update(discovery="arXiv metadata acquired",source_snapshot_sha256=digest,discovered=len(fresh))
        except Exception as e:
            status.update(discovery="source unavailable; retained curated catalog",discovery_error=type(e).__name__)
    registry=Registry(out)
    results=[]
    artifacts=[]
    for experiment_id,experiment in (("EXP-001",calibration),("EXP-002",graph_diffusion)):
        result,rec=run_registered(registry,experiment,experiment_id=experiment_id,day=day,
                                  projects=projects,problems=problems)
        assert rec.path is not None and rec.sha256 is not None
        results.append(result)
        artifacts.append({"path":rec.path.relative_to(out).as_posix(),"sha256":rec.sha256})
        Claim(result["id"],result["title"],result["status"],(artifacts[-1]["path"],),result["limitations"]).validate()
    drafts=[]
    if llm:
        try:
            focus_paper=next(p for p in papers if p["id"]==focus["source_id"])
            drafts=consult(provider_from_env(),focus_paper,["theoretical_mathematician","ml_scientist","statistician",
                "skeptical_reviewer","replication_scientist","research_engineer"])
            status["agent_mode"]="configured; outputs restricted to private drafts"
        except Exception as e:
            status["agent_mode"]="configuration unavailable: "+type(e).__name__
    m=results[0]["metrics"]
    graph=results[1]["series"]
    journal={"date":day,"title":"Mechanism probes and evidence audit",
             "summary":f"Executed two CPU mechanism probes with five seeds each. IID NLL: {m['baseline']['nll']['mean']:.4f} → {m['scaled']['nll']['mean']:.4f}.",
             "limitations":"No independent replication or peer review performed. Discovery status is recorded separately.",
             "focus_problem":focus["id"],"focus_question":focus["question"],
             "next_steps":[focus["method"],"Repeat calibration on a trained model with locked validation/test split.","Test graph diffusion on irregular graphs and trained GNN baselines.","Verify full-text metadata before promoting new source candidates."],
             "retrospective":"Separate method probes from dataset-level replications; retain raw runs and uncertainty; explicitly record unsuccessful source and agent calls.",
             "status":status,"artifacts":artifacts}
    write_json(out/"research-journal"/(day+".json"),journal)
    if drafts: write_json(out/"private-drafts"/(day+".json"),drafts)
    # No proposal content enters the public export. Curated and discovered records retain separate source statuses.
    history={p.stem:read_json(p) for p in (ROOT/"research-journal").glob("*.json")}
    history.update({p.stem:read_json(p) for p in (out/"research-journal").glob("*.json")})
    ordered_history=[history[key] for key in sorted(history,reverse=True)[:14]]
    findings=load_findings(ROOT)
    bundle={"lab":{"name":"Riza Open Research Lab","version":__version__,"as_of":day,"description":"An open research institution for reproducible AI science."},
        "papers":papers,"projects":projects,"problems":problems,"experiments":results,
        "journal":ordered_history,"artifact_manifest":artifacts,
        "findings":findings,"publications":public_publications(ROOT),"corrections":load_corrections(ROOT),"tensions":load_tensions(ROOT),
        "counts":{"curated_papers":sum(p["status"]=="Peer-reviewed" for p in papers),"papers":len(papers),
                  "investigations":len(projects),"experiments":len(results)+len(findings),"open_problems":len(problems),
                  "independent_replications":0}}
    write_json(out/PUBLIC/"data.json",bundle)
    # Durable export for hosting or contributor handoff.
    for r in results: write_json(out/PUBLIC/(r["id"]+".json"),r)
    return bundle

def export(*, root: Path=ROOT) -> dict:
    """Refresh the curated parts of the public bundle without running experiments.

    Papers, projects, problems, reviewed findings, publications, corrections and contradictions are
    re-read from the repository; experiment results and the journal are kept from the last run, so a
    content-only update never appends new run files to the registry.
    """
    path=root/PUBLIC/"data.json"
    bundle=read_json(path)
    papers=read_json(root/"knowledge-base/papers.json")
    for p in papers: Paper(**p).validate()
    known={p["id"]:p for p in papers}
    for p in bundle.get("papers",[]):
        known.setdefault(p["id"],p)  # keep previously reviewed discovery metadata
    papers=list(known.values())
    findings=load_findings(root)
    bundle.update(papers=papers,projects=read_json(root/"research/active/projects.json"),
                  problems=read_json(root/"research/open-problems/backlog.json"),findings=findings,
                  publications=public_publications(root),corrections=load_corrections(root),tensions=load_tensions(root))
    bundle["counts"]={**bundle.get("counts",{}),"curated_papers":sum(p["status"]=="Peer-reviewed" for p in papers),
                      "papers":len(papers),"investigations":len(bundle["projects"]),
                      "experiments":len(bundle.get("experiments",[]))+len(findings),"open_problems":len(bundle["problems"])}
    write_json(path,bundle)
    return bundle
