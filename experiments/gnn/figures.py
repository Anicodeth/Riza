"""Render PNG figures and the CSV behind each from an EXP-003 / EXP-005 artifact.

``python -m experiments.gnn.figures <artifact.json> <out_dir>``
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def render(artifact: Path, out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rec = json.loads(Path(artifact).read_text(encoding="utf-8"))
    rec = rec.get("result", rec)  # lab.registry record -> experiment payload
    out.mkdir(parents=True, exist_ok=True)
    src = f"source artifact: {Path(artifact).name}"
    written = []
    if rec["id"] == "EXP-003":
        rows = [r for r in rec["aggregates"] if r.get("n", 0) > 0]
        _write_csv(out / "exp003_accuracy_vs_published.csv", rows)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        labels = [f"{r['model'].upper()}\n{r['dataset']}" for r in rows]
        xs = range(len(rows))
        ax.errorbar([x - 0.1 for x in xs], [r["mean"] for r in rows],
                    yerr=[[r["mean"] - r["ci95_low"] for r in rows], [r["ci95_high"] - r["mean"] for r in rows]],
                    fmt="o", color="#1f4e79", capsize=4, label="this lab: mean, 95% bootstrap CI")
        ax.errorbar([x + 0.1 for x in xs], [r["published"] for r in rows],
                    yerr=[r["published_sd"] or 0 for r in rows], fmt="s", color="#c0504d", capsize=4,
                    label="published (GAT: ± sd)")
        ax.set_xticks(list(xs), labels)
        ax.set_ylabel("test accuracy (%)")
        ax.set_title("GCN / GAT on Planetoid public split: reproduction vs published", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        ax.grid(axis="y", alpha=0.3)
        fig.text(0.01, 0.01, src, fontsize=6, color="gray")
        fig.tight_layout()
        p = out / "exp003_accuracy_vs_published.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written += [p, out / "exp003_accuracy_vs_published.csv"]
        return written

    rows = rec["aggregates"]
    _write_csv(out / "exp005_depth_summary.csv", rows)
    written.append(out / "exp005_depth_summary.csv")
    datasets = [d for d in ("cora", "citeseer", "texas") if any(r["dataset"] == d for r in rows)]
    models = ["mlp", "gcn", "gat", "gcn_res", "gcnii", "gcn_pairnorm", "transformer"]
    colors = dict(zip(models, ["#7f7f7f", "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]))
    for metric, ylabel, log in (("test_acc", "test accuracy (%)", False),
                                ("dirichlet", "normalized Dirichlet energy", True),
                                ("eff_rank", "effective rank", False)):
        fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.6), squeeze=False)
        for ax, ds in zip(axes[0], datasets):
            for m in models:
                rs = sorted((r for r in rows if r["dataset"] == ds and r["model"] == m), key=lambda r: r["depth"])
                if not rs:
                    continue
                d = [r["depth"] for r in rs]
                ax.plot(d, [r[f"{metric}_mean"] for r in rs], "o-", ms=3, color=colors[m], label=m)
                ax.fill_between(d, [r[f"{metric}_ci95_low"] for r in rs], [r[f"{metric}_ci95_high"] for r in rs],
                                color=colors[m], alpha=0.15, lw=0)
            ax.set_xscale("log", base=2)
            if log:
                ax.set_yscale("log")
            ax.set_title(ds)
            ax.set_xlabel("depth (layers)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=7, frameon=False)
        fig.text(0.01, 0.01, src + "  (bands: 95% bootstrap CI of the mean)", fontsize=6, color="gray")
        fig.tight_layout()
        p = out / f"exp005_{metric}_vs_depth.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)
    return written


if __name__ == "__main__":
    for path in render(Path(sys.argv[1]), Path(sys.argv[2])):
        print(path)
