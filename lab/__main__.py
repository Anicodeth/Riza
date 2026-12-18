import argparse
import datetime
import json
import sys
from pathlib import Path
from .pipeline import export, run
from .io import ROOT
from . import artifacts
from .registry import Registry
from . import review as reviewing
from . import integrity as integrity_checks
from . import lifecycle

def verify(root: Path) -> int:
    reg=Registry(root)
    problems=reg.verify()
    if not problems:
        for orphan in reg.orphans():
            print("warning: unregistered run file "+orphan,file=sys.stderr)
    for p in problems:
        print("FAIL "+p,file=sys.stderr)
    entries=0 if any("invalid JSON" in p for p in problems) else len(reg.entries())
    print(json.dumps({"registry":reg.index_path.as_posix(),"entries":entries,"problems":len(problems)}))
    return 1 if problems else 0

def exchange(args: argparse.Namespace) -> int:
    root=args.root
    if args.action=="validate":
        paths=[Path(p) for p in args.paths] if args.paths else None
        problems=artifacts.validate_all(paths,root)
        for p in problems:
            print("FAIL "+p,file=sys.stderr)
        count=len(paths) if paths else len(list(artifacts.iter_paths(root)))
        print(json.dumps({"records":count,"problems":len(problems)}))
        return 1 if problems else 0
    rows=[]
    for path in artifacts.iter_paths(root):
        rel=path.relative_to(root).as_posix()
        try:
            r=artifacts.load(path)
        except (ValueError,OSError,json.JSONDecodeError) as e:
            rows.append({"path":rel,"error":str(e)})
            continue
        if args.kind and r.kind!=args.kind:
            continue
        rows.append({"path":rel,"kind":r.kind,"id":r.id,"author":r.author,"title":r.title,"created_at":r.created_at})
    print(json.dumps(rows,indent=2,ensure_ascii=False))
    return 0

def review(args: argparse.Namespace) -> int:
    """Validate every publication record, or list each one with its review state."""
    base=args.root/"publications"
    rows,problems=[],[]
    for folder in sorted(base.iterdir()) if base.exists() else []:
        if not (folder/"meta.json").exists():
            continue
        try:
            pub=reviewing.load_publication(folder,args.root)
        except (reviewing.ReviewError,OSError,ValueError,KeyError) as e:
            problems.append(f"{folder.name}: {e}")
            continue
        last=pub["rounds"][-1]["reviews"] if pub["rounds"] else []
        rows.append({"slug":pub["slug"],"status":pub["status"],"rounds":len(pub["rounds"]),
                     "last_round":[f"{r['reviewer']['expertise']}: {r['recommendation']}" for r in last],
                     "decision":(pub["decision"] or {}).get("decision")})
    for p in problems:
        print("FAIL "+p,file=sys.stderr)
    print(json.dumps(rows if args.action=="status" else {"publications":len(rows),"problems":len(problems)},indent=2))
    return 1 if problems else 0

def integrity(args: argparse.Namespace) -> int:
    """Run every integrity check; exit 1 if any fails (warnings and waived items do not fail)."""
    results=integrity_checks.run_all(args.root.resolve(),set(args.only) if args.only else None)
    if args.json:
        print(json.dumps([{"check":c.name,"ok":c.ok,"items":c.items,"problems":c.problems,
                           "waived":c.waived,"warnings":c.warnings} for c in results],indent=2))
    else:
        for c in results:
            print(f"{'PASS' if c.ok else 'FAIL'} {c.name:<13} {c.items:>4} checked  {c.description}")
            for p in c.problems: print("  FAIL   "+p)
            for w in c.waived: print("  WAIVED "+w)
            for w in c.warnings: print("  WARN   "+w)
        failed=[c.name for c in results if not c.ok]
        print(json.dumps({"checks":len(results),"failed":failed,
                          "waived":sum(len(c.waived) for c in results),
                          "warnings":sum(len(c.warnings) for c in results)}))
    return 0 if all(c.ok for c in results) else 1

def show_lifecycle(args: argparse.Namespace) -> int:
    report=lifecycle.check(args.root.resolve())
    rows=[s.to_dict() for s in report.subjects if not args.subject or s.id in args.subject]
    if args.history:
        print(json.dumps(rows,indent=2))
    else:
        print(json.dumps({s["id"]:s["state"] for s in rows},indent=2))
    return 0

def chain(args: argparse.Namespace) -> int:
    reg=Registry(args.root.resolve())
    if args.action=="init":
        link=reg.chain_init()
        print(json.dumps({"genesis_lines":link["n"],"head":link["chain"]}))
        return 0
    if args.action=="sync":
        added=reg.chain_sync()
        print(json.dumps({"links_added":added,"head":(reg.chain_head() or {}).get("chain")}))
        return 0
    problems,unchained=reg.verify_chain()
    head=reg.chain_head() or {}
    print(json.dumps({"head":head.get("chain"),"chained_lines":head.get("n"),"unchained":len(unchained),"problems":problems}))
    return 1 if problems else 0

def main() -> None:
    p=argparse.ArgumentParser(description="Riza Open Research Lab")
    sub=p.add_subparsers(dest="command",required=True)
    cycle=sub.add_parser("run",help="Execute a bounded research cycle")
    cycle.add_argument("--day",default=datetime.date.today().isoformat())
    cycle.add_argument("--live",action="store_true",help="Fetch current arXiv metadata")
    cycle.add_argument("--llm",action="store_true",help="Use the configured model provider for independent draft reviews")
    cycle.add_argument("--output",type=Path,default=ROOT)
    ver=sub.add_parser("verify",help="Re-hash every artifact listed in experiments/registry.jsonl")
    ver.add_argument("--root",type=Path,default=ROOT,help="Registry root: the repository or a run output directory")
    ex=sub.add_parser("exchange",help="List or validate research/exchange records")
    ex.add_argument("action",choices=["list","validate"])
    ex.add_argument("paths",nargs="*",help="validate only these record files (default: all)")
    ex.add_argument("--kind",choices=sorted(artifacts.KINDS))
    ex.add_argument("--root",type=Path,default=ROOT)
    sub.add_parser("export",help="Refresh the public bundle from curated sources without running experiments")
    rv=sub.add_parser("review",help="Validate publication review records or show their status")
    rv.add_argument("action",choices=["status","validate"])
    rv.add_argument("--root",type=Path,default=ROOT)
    ig=sub.add_parser("integrity",help="Run every integrity check (registry, exchange, publications, summaries, lifecycle, programs, bundle)")
    ig.add_argument("--root",type=Path,default=ROOT)
    ig.add_argument("--only",nargs="*",choices=[name for name,_,_ in integrity_checks.CHECKS])
    ig.add_argument("--json",action="store_true")
    lc=sub.add_parser("lifecycle",help="Show each open problem's derived lifecycle state")
    lc.add_argument("subject",nargs="*",help="problem ids (default: all)")
    lc.add_argument("--history",action="store_true",help="include transitions and evidence")
    lc.add_argument("--root",type=Path,default=ROOT)
    ch=sub.add_parser("chain",help="Hash chain over experiments/registry.jsonl: status, one-time init, or sync after a reviewed merge")
    ch.add_argument("action",choices=["status","init","sync"])
    ch.add_argument("--root",type=Path,default=ROOT)
    args=p.parse_args()
    if args.command=="run":
        bundle=run(day=args.day,live=args.live,llm=args.llm,output=args.output)
        print(json.dumps({"counts":bundle["counts"],"journal":bundle["journal"][0]},indent=2))
    elif args.command=="verify":
        sys.exit(verify(args.root.resolve()))
    elif args.command=="exchange":
        sys.exit(exchange(args))
    elif args.command=="export":
        print(json.dumps(export()["counts"],indent=2))
    elif args.command=="review":
        sys.exit(review(args))
    elif args.command=="integrity":
        sys.exit(integrity(args))
    elif args.command=="lifecycle":
        sys.exit(show_lifecycle(args))
    elif args.command=="chain":
        sys.exit(chain(args))
if __name__=="__main__":
    main()
