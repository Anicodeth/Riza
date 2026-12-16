"""Register an EXP-004 training invocation that ended without writing its own registry record.

``run.py`` opens a registry run around every stage, but a process that is killed (SIGKILL /
``taskkill /F``) cannot write it. This tool creates the missing record afterwards from the
invocation's output directory: its stage log, ``train_meta.json`` and checkpoint hashes. The
record is always ``partial`` and says that it was created after the fact, so its
``resources.wall_time_s`` measures record creation only; the real durations are in the log.

    python -m experiments.calibration.record_rerun --out data-cache/exp004-repro --reason "<why it stopped>"
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORD = "experiments/runs/2026-12-16/EXP-004-98ac2c40e2756f1e.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_result(out: Path, reason: str, registered: dict) -> dict:
    meta = json.loads((out / "train_meta.json").read_text(encoding="utf-8"))
    log = (out / "run.log").read_text(encoding="utf-8")
    ckpts = {p.stem.removeprefix("seed"): sha256(p) for p in sorted((out / "ckpt").glob("seed*.pt"))}
    logits = {f"{p.parent.name}/{p.name}": sha256(p) for p in sorted((out / "logits").glob("seed*/*.npy"))}
    want_ck = registered["result"]["checkpoint_sha256"]
    want_lg = registered["result"]["logits_sha256"]
    return {
        "kind": "re-run of EXP-004 training (reproduction check)",
        "created_after_the_fact": True,
        "stop_reason": reason,
        "compared_with": RECORD,
        "train_meta": meta,
        "checkpoint_sha256": ckpts,
        "checkpoint_matches_registered": {s: want_ck.get(s) == h for s, h in ckpts.items()},
        "logits_sha256": logits,
        "logits_match_registered": {k: want_lg.get(k) == h for k, h in logits.items()},
        "stage_log": log.splitlines(),
        "note": "resources.wall_time_s of this record measures record creation only; per-epoch and per-seed durations are in stage_log.",
    }


def main(argv: list[str] | None = None) -> int:
    from lab.registry import Dataset, Registry

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="output directory of the interrupted run.py invocation")
    ap.add_argument("--reason", required=True, help="why the invocation stopped without a record")
    ap.add_argument("--registry-root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    registered = json.loads((ROOT / RECORD).read_text(encoding="utf-8"))
    result = build_result(args.out, args.reason, registered)
    meta = result["train_meta"]
    with Registry(args.registry_root).run(
        "EXP-004", title="EXP-004 training re-run (record created after the process was stopped)",
        hypothesis="Reproduction check: the committed code re-creates the registered networks bit for bit",
        open_problems=["Q-001", "Q-002"], sources=["guo2017"],
        config={"analysis": "training-rerun-record", "train": meta.get("config"), "seeds_requested": meta.get("seeds_requested"),
                "split_seed": meta.get("split_seed"), "corruption_seed": meta.get("corruption_seed")},
        seeds=[int(s) for s in meta.get("seeds", {})],
        datasets=[Dataset("cifar-10-python.tar.gz", "md5:" + meta["dataset_md5"], meta["dataset_sha256"])],
        packages=["torch", "numpy"],
    ) as run:
        run.mark_partial(f"training invocation stopped before completion: {args.reason}")
        trained = set(meta.get("seeds", {}))
        for s in meta.get("seeds_requested", []):
            if str(s) not in trained:
                run.note_failure(f"seed {s} not trained in this invocation", seed=int(s))
        run.add_limitation("Record created after the fact from the invocation's log and outputs; not written by the running process.")
        run.attach_result(result)
    print(f"registry record {run.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
