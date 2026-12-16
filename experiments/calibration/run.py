"""EXP-004 CLI: train CIFAR-10 ResNets, score clean + corrupted test sets, fit calibrators, report.

    python -m experiments.calibration.run --out <dir> [--stage all|train|logits|analyze]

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


def stage_train(out: Path, cfg, budget_min: float, log) -> None:
    import torch
    from .data import load_cifar10, split_train_val
    from .train import predict_logits, train_model

    data = load_cifar10(ROOT / "data-cache")
    tr, va = split_train_val(len(data.y_train), N_VAL, SPLIT_SEED)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "logits").mkdir(parents=True, exist_ok=True)
    np.save(out / "logits" / "y_val.npy", data.y_train[va])
    np.save(out / "logits" / "y_test.npy", data.y_test)
    meta_path = out / "train_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"seeds": {}, "skipped_seeds": []}
    meta.update({"dataset_sha256": data.sha256, "dataset_md5": data.md5, "split_seed": SPLIT_SEED, "n_train": len(tr), "n_val": len(va),
                 "val_idx_sha256": sha256_bytes(va.astype(np.int64).tobytes()), "config": cfg.to_dict()})
    t_start = time.time()
    per_seed = []
    for seed in SEEDS:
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


def stage_logits(out: Path, cfg, log) -> None:
    import torch
    from .corruptions import CORRUPTIONS, corrupt
    from .data import load_cifar10
    from .models import ResNetCifar
    from .train import predict_logits

    torch.set_num_threads(cfg.threads)
    data = load_cifar10(ROOT / "data-cache")
    meta_path = out / "train_meta.json"
    meta = json.loads(meta_path.read_text())
    seeds = sorted(int(s) for s in meta["seeds"])
    models = {}
    for s in seeds:
        m = ResNetCifar(cfg.depth, cfg.width).to(memory_format=torch.channels_last)
        m.load_state_dict(torch.load(out / "ckpt" / f"seed{s}.pt", weights_only=True))
        models[s] = m
    sets = meta.setdefault("shift_sets", {})
    for name in CORRUPTIONS:
        for sev in range(1, 6):
            key = f"{name}_{sev}"
            if key in sets and all((out / "logits" / f"seed{s}" / f"{key}.npy").exists() for s in seeds):
                continue
            t = time.time()
            xc = corrupt(data.x_test, name, sev, CORRUPTION_SEED)
            sets[key] = {"sha256_uint8": sha256_bytes(xc.tobytes()), "corrupt_seconds": time.time() - t}
            for s in seeds:
                np.save(out / "logits" / f"seed{s}" / f"{key}.npy", predict_logits(models[s], xc))
            sets[key]["score_seconds"] = time.time() - t
            log(f"{key}: done in {time.time() - t:.0f}s")
            meta_path.write_text(json.dumps(meta, indent=2))
    meta_path.write_text(json.dumps(meta, indent=2))


def main(argv: list[str] | None = None) -> int:
    from .train import TrainConfig

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--stage", default="all", choices=["all", "train", "logits", "analyze"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--train-budget-min", type=float, default=80.0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--registry-root", type=Path, default=ROOT, help="repo root holding experiments/registry.jsonl and experiments/runs/")
    ap.add_argument("--report-dir", type=Path, default=ROOT / "research" / "active" / "calibration-shift")
    args = ap.parse_args(argv)
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "run.log")
    cfg = TrainConfig(epochs=args.epochs, width=args.width)
    t0 = time.time()
    log(f"EXP-004 start stage={args.stage} python={platform.python_version()} argv={sys.argv[1:]}")
    if args.stage in ("all", "train"):
        stage_train(out, cfg, args.train_budget_min, log)
    if args.stage in ("all", "logits"):
        stage_logits(out, cfg, log)
    if args.stage in ("all", "analyze"):
        from .analysis import analyze

        path = analyze(out, cfg, args.bootstrap, args.registry_root, args.report_dir, git_commit(), git_dirty(), log)
        log(f"artifact written: {path}")
    log(f"stage {args.stage} finished in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
