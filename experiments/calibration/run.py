"""EXP-004 CLI: train CIFAR-10 ResNets, score clean + corrupted test sets, fit calibrators, report.

    pip install -r requirements-research.txt --extra-index-url https://download.pytorch.org/whl/cpu
    python -m experiments.calibration.run --out <dir> --registry-root <scratch dir> [--stage all|train|logits|analyze]
    (WARNING: without --registry-root, every invocation appends a run record to THIS repository's lab registry)

Outputs: checkpoints, logits and logs go to <dir>; CSV tables and figures go to <dir>/report unless
--report-dir is given (the committed results were produced with
--report-dir research/active/calibration-shift). Every invocation appends one run record to the
registry under --registry-root (default: this repository). Replicators who do not want to add
records to the lab registry should pass --registry-root <scratch dir>.

Stages are resumable: checkpoints and logits already present in ``<dir>`` are reused (their
sha256s are recorded), so re-running the full command after an interruption completes the run
without retraining. Checkpoints, logits and data stay out of Git; only hashes are published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (11, 23, 37, 53, 71)
MIN_SEEDS = 3
SPLIT_SEED = 2026
CORRUPTION_SEED = 1903
N_VAL = 5000


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "experiments/calibration"], capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except Exception:  # pragma: no cover
        return True


def log_to(path: Path):
    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


class IncompatibleOutputError(RuntimeError):
    """Raised when an output directory was produced with a different configuration than requested."""


def expected_meta(cfg, seeds: tuple[int, ...]) -> dict:
    """The settings an output directory is bound to; any difference forbids reusing its contents."""
    return {"config": cfg.to_dict(), "seeds_requested": list(seeds), "split_seed": SPLIT_SEED, "n_val": N_VAL,
            "corruption_seed": CORRUPTION_SEED}


def load_meta(out: Path) -> dict | None:
    path = out / "train_meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def check_compatible(out: Path, cfg, seeds: tuple[int, ...]) -> dict | None:
    """Validate cached metadata against the requested run *before* anything in ``out`` is modified.

    Returns the cached metadata (or None for a fresh directory). Raises IncompatibleOutputError on
    any mismatch (epochs, width, other training settings, seed list, split or corruption seed), and
    when a reused checkpoint no longer matches its recorded sha256. Metadata written before a key
    existed is checked only on the keys it has.
    """
    meta = load_meta(out)
    if meta is None:
        return None
    want = expected_meta(cfg, seeds)
    problems = []
    if "config" not in meta:
        problems.append("cached metadata has no training config")
    for key, value in want.items():
        if key in meta and meta[key] != value:
            problems.append(f"{key}: cached {meta[key]!r} != requested {value!r}")
    extra = sorted(int(s) for s in meta.get("seeds", {}) if int(s) not in seeds)
    if extra:
        problems.append(f"cached checkpoints for seeds {extra} are not in the requested seed list {list(seeds)}")
    for s, info in meta.get("seeds", {}).items():
        ck = out / "ckpt" / f"seed{s}.pt"
        if ck.exists() and info.get("checkpoint_sha256") and sha256_file(ck) != info["checkpoint_sha256"]:
            problems.append(f"checkpoint {ck.name} does not match its recorded sha256")
    if problems:
        raise IncompatibleOutputError(f"{out} cannot be reused for this run; use a fresh --out or matching settings: "
                                      + "; ".join(problems))
    return meta


def stage_train(out: Path, cfg, budget_min: float, log, seeds: tuple[int, ...] = SEEDS, run=None) -> dict:
    cached = check_compatible(out, cfg, seeds)
    import torch
    from .data import load_cifar10, split_train_val
    from .train import predict_logits, train_model

    data = load_cifar10(ROOT / "data-cache")
    tr, va = split_train_val(len(data.y_train), N_VAL, SPLIT_SEED)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "logits").mkdir(parents=True, exist_ok=True)
    np.save(out / "logits" / "y_val.npy", data.y_train[va])
    np.save(out / "logits" / "y_test.npy", data.y_test)
    if run is not None:
        _add_dataset(run, data.sha256, data.md5)
    meta_path = out / "train_meta.json"
    meta = cached or {"seeds": {}}
    meta["skipped_seeds"] = []  # recomputed on every invocation
    meta.update({"dataset_sha256": data.sha256, "dataset_md5": data.md5, "n_train": len(tr),
                 "val_idx_sha256": sha256_bytes(va.astype(np.int64).tobytes()), **expected_meta(cfg, seeds)})
    t_start = time.time()
    per_seed = []
    for seed in seeds:
        ck = out / "ckpt" / f"seed{seed}.pt"
        if str(seed) in meta["seeds"] and ck.exists():
            log(f"seed {seed}: checkpoint exists, skipping training")
            continue
        done = len(meta["seeds"])
        elapsed = (time.time() - t_start) / 60
        est = (np.mean(per_seed) if per_seed else 0.0) / 60
        if done >= MIN_SEEDS and elapsed + est > budget_min:
            log(f"seed {seed}: skipped, training budget {budget_min} min would be exceeded (elapsed {elapsed:.1f}, est/seed {est:.1f})")
            meta["skipped_seeds"].append({"seed": seed, "reason": "compute budget"})
            if run is not None:
                run.note_failure(f"seed {seed} not trained: compute budget", seed=seed)
            continue
        log(f"seed {seed}: training {cfg.to_dict()}")
        model, info = train_model(data.x_train[tr], data.y_train[tr], cfg, seed, log)
        per_seed.append(info["train_seconds"])
        torch.save(model.state_dict(), ck)
        val_logits = predict_logits(model, data.x_train[va])
        test_logits = predict_logits(model, data.x_test)
        sd = out / "logits" / f"seed{seed}"
        sd.mkdir(exist_ok=True)
        np.save(sd / "val.npy", val_logits)
        np.save(sd / "clean.npy", test_logits)
        info.update({"checkpoint_sha256": sha256_file(ck), "val_acc": float((val_logits.argmax(1) == data.y_train[va]).mean()),
                     "test_acc": float((test_logits.argmax(1) == data.y_test).mean())})
        log(f"seed {seed}: val acc {info['val_acc']:.4f} test acc {info['test_acc']:.4f} ({info['train_seconds']:.0f}s)")
        meta["seeds"][str(seed)] = info
        meta_path.write_text(json.dumps(meta, indent=2))
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def stage_logits(out: Path, cfg, log, seeds: tuple[int, ...] = SEEDS, run=None) -> dict:
    import torch
    from .corruptions import CORRUPTIONS, corrupt
    from .data import load_cifar10
    from .models import ResNetCifar
    from .train import predict_logits

    meta = check_compatible(out, cfg, seeds)
    if meta is None:
        raise IncompatibleOutputError(f"{out}: no train_meta.json; run --stage train first")
    torch.set_num_threads(cfg.threads)
    data = load_cifar10(ROOT / "data-cache")
    if run is not None:
        _add_dataset(run, data.sha256, data.md5)
    meta_path = out / "train_meta.json"
    trained = tuple(sorted(int(s) for s in meta["seeds"]))
    models = {}
    for s in trained:
        m = ResNetCifar(cfg.depth, cfg.width).to(memory_format=torch.channels_last)
        m.load_state_dict(torch.load(out / "ckpt" / f"seed{s}.pt", weights_only=True))
        models[s] = m
    sets = meta.setdefault("shift_sets", {})
    for name in CORRUPTIONS:
        for sev in range(1, 6):
            key = f"{name}_{sev}"
            if key in sets and all((out / "logits" / f"seed{s}" / f"{key}.npy").exists() for s in trained):
                continue
            t = time.time()
            xc = corrupt(data.x_test, name, sev, CORRUPTION_SEED)
            sets[key] = {"sha256_uint8": sha256_bytes(xc.tobytes()), "corrupt_seconds": time.time() - t}
            for s in trained:
                np.save(out / "logits" / f"seed{s}" / f"{key}.npy", predict_logits(models[s], xc))
            sets[key]["score_seconds"] = time.time() - t
            log(f"{key}: done in {time.time() - t:.0f}s")
            meta_path.write_text(json.dumps(meta, indent=2))
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def _add_dataset(run, sha: str, md5: str) -> None:
    from lab.registry import Dataset

    if not any(d.sha256 == sha for d in run.datasets):
        run.datasets.append(Dataset.coerce({"name": "cifar-10-python.tar.gz", "version": "md5:" + md5, "sha256": sha}))


def _record_analysis(run, artifact: dict) -> None:
    for r in artifact["summary"]:
        if r["metric"] in ("ece", "nll", "accuracy") and (r["set"] == "clean" or r["severity"] == 5):
            run.log_metric(f"{r['metric']}_seed_mean", r["seed_mean"], split=r["set"], method=r["method"],
                           ci95=[r["ci95_lo"], r["ci95_hi"]], seed_sd=r["seed_sd"])
    run.set_uncertainty("all_metrics", method="95% percentile bootstrap over test examples (paired, B in config) "
                        "of the seed mean; plus sd across trained seeds", n_seeds=len(artifact["seeds"]))
    for f in artifact["failures"]:
        run.note_failure(f)
    run.add_limitation(artifact["limitations"])
    for d in artifact["deviations"]:
        run.add_limitation("deviation: " + d)


def main(argv: list[str] | None = None) -> int:
    from lab.registry import Registry

    from .train import TrainConfig

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--stage", default="all", choices=["all", "train", "logits", "analyze"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--train-budget-min", type=float, default=80.0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--registry-root", type=Path, default=ROOT, help="repo root holding experiments/registry.jsonl and experiments/runs/")
    ap.add_argument("--report-dir", type=Path, default=None, help="CSV/figure output directory (default: <out>/report)")
    args = ap.parse_args(argv)
    out: Path = args.out.resolve()
    if args.report_dir is None:
        args.report_dir = out / "report"
    seeds = tuple(args.seeds)
    cfg = TrainConfig(epochs=args.epochs, width=args.width)
    # Fail fast, before creating or touching anything in --out or the registry.
    check_compatible(out, cfg, seeds)
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "run.log")
    t0 = time.time()
    log(f"EXP-004 start stage={args.stage} python={platform.python_version()} argv={argv if argv is not None else sys.argv[1:]}")
    from .analysis import SOURCES

    # One registry run per invocation, opened around the real work: an exception in any stage is
    # recorded as a failed run, and resources.wall_time_s measures the stages themselves.
    with Registry(args.registry_root).run(
        "EXP-004", title=f"Post-hoc calibration under corruption shift (stage={args.stage})",
        hypothesis="H1-H5 in research/active/calibration-shift/PREREGISTRATION.md",
        open_problems=["Q-001", "Q-002"], sources=[s["id"] for s in SOURCES],
        config={"stage": args.stage, "train": cfg.to_dict(), "seeds_requested": list(seeds), "split_seed": SPLIT_SEED,
                "n_val": N_VAL, "corruption_seed": CORRUPTION_SEED, "bootstrap": args.bootstrap,
                "train_budget_min": args.train_budget_min},
        seeds=list(seeds), packages=["torch", "numpy", "scipy", "matplotlib"],
    ) as run:
        result: dict = {"stage": args.stage}
        if args.stage in ("all", "train"):
            meta = stage_train(out, cfg, args.train_budget_min, log, seeds, run)
            result["training"] = {s: {k: v for k, v in i.items() if k != "history"} for s, i in meta["seeds"].items()}
        if args.stage in ("all", "logits"):
            meta = stage_logits(out, cfg, log, seeds, run)
            result["shift_sets"] = meta.get("shift_sets", {})
        if args.stage in ("all", "analyze"):
            from .analysis import analyze

            meta = check_compatible(out, cfg, seeds)
            if meta is None:
                raise IncompatibleOutputError(f"{out}: nothing to analyze; run --stage train and --stage logits first")
            _add_dataset(run, meta["dataset_sha256"], meta["dataset_md5"])
            if args.stage == "analyze":  # stand-alone analysis: carry the cached skipped-seed record
                for d in meta.get("skipped_seeds", []):
                    run.note_failure(f"seed {d['seed']} not trained: {d['reason']}", seed=d["seed"])
            artifact = analyze(out, cfg, args.bootstrap, args.report_dir, git_commit(), git_dirty(), log)
            _record_analysis(run, {**artifact, "failures": [f for f in artifact["failures"] if "not trained" not in f]})
            result = artifact
        run.attach_result(result)
    log(f"registry record {run.path} sha256 {run.sha256}")
    log(f"stage {args.stage} finished in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
