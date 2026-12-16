"""Deterministic research-cycle runner and public bundle exporter."""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import platform
import sys
import subprocess
from pathlib import Path
from . import __version__
from .agents import ChatEndpoint, consult
from .experiments import calibration, graph_diffusion
from .io import ROOT, read_json, write_json, sha256
from .models import Paper, Claim
from .sources import discover

def current_commit() -> str:
    p=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True)
    return p.stdout.strip() if p.returncode==0 else "uncommitted"

def run(*, day: str, live: bool=False, llm: bool=False, output: Path=ROOT) -> dict:
    dt.date.fromisoformat(day)
    out=output.resolve()
    papers=read_json(ROOT/"knowledge-base/papers.json")
    projects=read_json(ROOT/"research/active/projects.json")
    problems=read_json(ROOT/"research/open-problems/backlog.json")
    for p in papers: Paper(**p).validate()
    status={"mode":"live" if live else "offline","discovery":"curated sources only","agent_mode":"disabled"}
    # Retain previously reviewed public metadata, without upgrading candidate status.
    previous=ROOT/"website/data.json"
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
    results=[calibration(),graph_diffusion()]
    artifacts=[]
    for result in results:
        result["provenance"]={"lab_version":__version__,"python":sys.version.split()[0],"platform":platform.system(),
            "commit":current_commit(),"experiment_code_sha256":sha256(ROOT/"lab/experiments.py"),"run_day":day}
        digest=hashlib.sha256(json.dumps(result,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        path=out/"experiments"/"runs"/day/(result["id"]+"-"+digest[:16]+".json")
        write_json(path,result)
        artifacts.append({"path":str(path.relative_to(out)),"sha256":sha256(path)})
        Claim(result["id"],result["title"],result["status"],(artifacts[-1]["path"],),result["limitations"]).validate()
    drafts=[]
    if llm:
        try:
            focus_paper=next(p for p in papers if p["id"]==focus["source_id"])
            drafts=consult(ChatEndpoint(),focus_paper,["theoretical_mathematician","ml_scientist","statistician",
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
    bundle={"lab":{"name":"Riza Open Research Lab","version":__version__,"as_of":day,"description":"An open research institution for reproducible AI science."},
        "papers":papers,"projects":projects,"problems":problems,"experiments":results,
        "journal":ordered_history,"artifact_manifest":artifacts,
        "counts":{"curated_papers":sum(p["status"]=="Peer-reviewed" for p in papers),"papers":len(papers),
                  "investigations":len(projects),"experiments":len(results),"open_problems":len(problems),"independent_replications":0}}
    write_json(out/"website/data.json",bundle)
    # Durable export for hosting or contributor handoff.
    for r in results: write_json(out/"website"/(r["id"]+".json"),r)
    return bundle
