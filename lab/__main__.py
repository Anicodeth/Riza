import argparse
import datetime
import json
from pathlib import Path
from .pipeline import run
from .io import ROOT

def main() -> None:
    p=argparse.ArgumentParser(description="Riza Open Research Lab")
    sub=p.add_subparsers(dest="command",required=True)
    cycle=sub.add_parser("run",help="Execute a bounded research cycle")
    cycle.add_argument("--day",default=datetime.date.today().isoformat())
    cycle.add_argument("--live",action="store_true",help="Fetch current arXiv metadata")
    cycle.add_argument("--llm",action="store_true",help="Use configured model endpoint for independent draft reviews")
    cycle.add_argument("--output",type=Path,default=ROOT)
    args=p.parse_args()
    if args.command=="run":
        bundle=run(day=args.day,live=args.live,llm=args.llm,output=args.output)
        print(json.dumps({"counts":bundle["counts"],"journal":bundle["journal"][0]},indent=2))
if __name__=="__main__":
    main()
