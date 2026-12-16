"""Public-facing records: reviewed experiment summaries, corrections and knowledge-graph tensions.

Run artifacts are immutable and machine-shaped. A summary in experiments/summaries/<ID>.json is the
human-reviewed, public statement of what a run showed. It must cite an artifact that the registry
indexes with a matching sha256, so the website can never show a finding without verifiable evidence.
"""
from __future__ import annotations
import json
from pathlib import Path
from .io import read_json, sha256

EVIDENCE = {"Speculative", "Hypothesis", "Preliminary", "Experimentally supported", "Replicated",
            "Formally verified", "Peer-reviewed"}
REQUIRED = ("id", "title", "status", "domain", "question", "headline", "findings", "limitations", "artifact")


def _registry_index(root: Path) -> dict[str, str]:
    index = root / "experiments" / "registry.jsonl"
    if not index.exists():
        return {}
    entries = (json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip())
    return {e["path"]: e["sha256"] for e in entries}


def validate_summary(summary: dict, root: Path, index: dict[str, str]) -> None:
    missing = [k for k in REQUIRED if not summary.get(k)]
    if missing:
        raise ValueError(f"{summary.get('id', '?')}: missing {missing}")
    if summary["status"] not in EVIDENCE:
        raise ValueError(f"{summary['id']}: unknown evidence status {summary['status']!r}")
    if summary["status"] in {"Replicated", "Peer-reviewed", "Formally verified"}:
        raise ValueError(f"{summary['id']}: {summary['status']} needs an external record, not a lab summary")
    art = summary["artifact"]
    path, digest = art.get("path"), art.get("sha256")
    if index.get(path) != digest:
        raise ValueError(f"{summary['id']}: artifact {path} is not indexed in the registry with sha256 {digest}")
    if sha256(root / path) != digest:
        raise ValueError(f"{summary['id']}: artifact {path} does not match its recorded sha256")
    table = summary.get("table")
    if table and any(len(row) != len(table["columns"]) for row in table["rows"]):
        raise ValueError(f"{summary['id']}: table rows must match its columns")


def load_findings(root: Path) -> list[dict]:
    index = _registry_index(root)
    findings = []
    for path in sorted((root / "experiments" / "summaries").glob("*.json")):
        summary = read_json(path)
        validate_summary(summary, root, index)
        findings.append(summary)
    return findings


def load_corrections(root: Path) -> list[dict]:
    path = root / "research" / "corrections.json"
    return read_json(path) if path.exists() else []


def load_tensions(root: Path) -> list[dict]:
    """Contradiction edges from the knowledge graph, flattened for display."""
    path = root / "knowledge-base" / "graph.json"
    if not path.exists():
        return []
    graph = read_json(path)
    return [{"source": e["source"], "target": e["target"], "note": e.get("evidence", e.get("note", ""))}
            for e in graph.get("edges", []) if e.get("type") == "contradicts"]
