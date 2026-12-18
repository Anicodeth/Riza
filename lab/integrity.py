"""``python -m lab integrity``: every cross-record invariant the lab relies on, in one command.

Each check reads the repository as it is and reports problems; nothing is repaired. CI runs the
whole suite on every push and PR (.github/workflows/ci.yml). A check either passes or fails;
warnings are printed but do not fail. Lifecycle violations listed in
``research/lifecycle-waivers.json`` are printed as WAIVED, and a waiver that matches nothing
fails the suite. Standard library only.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Callable

from .io import ROOT, sha256

BUNDLE = Path("website") / "public" / "data.json"
# Keys the exporter (lab/pipeline.py) writes; anything else in the public bundle is unexpected.
BUNDLE_KEYS = {"lab", "papers", "projects", "problems", "experiments", "journal", "artifact_manifest",
               "findings", "publications", "corrections", "tensions", "counts"}


@dataclasses.dataclass
class Check:
    name: str
    description: str
    items: int = 0
    problems: list[str] = dataclasses.field(default_factory=list)
    warnings: list[str] = dataclasses.field(default_factory=list)
    waived: list[str] = dataclasses.field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def check_registry(root: Path, c: Check) -> None:
    from .registry import Registry
    reg = Registry(root)
    c.problems += reg.verify()
    if not c.problems:
        c.items = len(reg.entries())
        c.warnings += [f"unregistered run file {o}" for o in reg.orphans()]


def check_exchange(root: Path, c: Check) -> None:
    from . import artifacts
    c.items = len(list(artifacts.iter_paths(root)))
    c.problems += artifacts.validate_all(None, root)


def check_publications(root: Path, c: Check) -> None:
    """The review gate (lab/review.py) plus: every artifact is a registry-indexed, non-failed run."""
    from . import review
    from .registry import Registry
    try:
        index = {e["path"]: e for e in Registry(root).entries()}
    except ValueError as e:
        c.problems.append(str(e))
        return
    for meta_path in sorted((root / "publications").glob("*/meta.json")):
        folder = meta_path.parent
        c.items += 1
        try:
            pub = review.load_publication(folder, root)
        except (review.ReviewError, OSError, ValueError, KeyError) as e:
            c.problems.append(f"{folder.name}: {e}")
            continue
        for art in pub.get("artifacts", []):
            entry = index.get(art.get("path"))
            if entry is None:
                c.problems.append(f"{folder.name}: artifact {art.get('path')} is not indexed in the registry")
            elif entry["sha256"] != art.get("sha256"):
                c.problems.append(f"{folder.name}: artifact {art['path']} sha256 differs from its registry entry")
            elif entry["status"] == "failed":
                c.problems.append(f"{folder.name}: artifact {art['path']} is a failed run")


def check_summaries(root: Path, c: Check) -> None:
    from .publish import _registry_index, validate_summary
    index = _registry_index(root)
    for path in sorted((root / "experiments/summaries").glob("*.json")):
        c.items += 1
        try:
            validate_summary(_read(path), root, index)
        except (ValueError, OSError, KeyError, TypeError) as e:
            c.problems.append(f"{path.name}: {e}")


def check_lifecycle(root: Path, c: Check) -> None:
    from . import lifecycle
    try:
        report = lifecycle.check(root)
    except (ValueError, OSError, KeyError) as e:
        c.problems.append(f"lifecycle could not be derived: {e}")
        return
    c.items = len(report.subjects)
    c.problems += [v.message for v in report.violations]
    c.problems += [f"stale waiver {w['subject']} {w['rule']}: no longer matches a violation; remove it"
                   for w in report.stale_waivers]
    c.waived += [f"{v.message} [waiver: {reason}]" for v, reason in report.waived]
    c.warnings += report.warnings


def check_programs(root: Path, c: Check) -> None:
    from . import programs
    try:
        c.items, problems = programs.check(root)
    except (ValueError, OSError, KeyError) as e:
        problems = [f"program manifests could not be checked: {e}"]
    c.problems += problems


def check_bundle(root: Path, c: Check) -> None:
    """The website reads only website/public/data.json: it must match the records it was exported from."""
    from .publish import load_corrections, load_findings, load_tensions
    from .registry import Registry
    from .review import public_publications
    path = root / BUNDLE
    try:
        bundle = _read(path)
    except (OSError, ValueError) as e:
        c.problems.append(f"{BUNDLE.as_posix()}: unreadable ({e})")
        return
    extra = set(bundle) - BUNDLE_KEYS
    if extra:
        c.problems.append(f"{BUNDLE.as_posix()}: unexpected keys {sorted(extra)} (private drafts never enter the bundle)")
    missing = BUNDLE_KEYS - set(bundle)
    if missing:
        c.problems.append(f"{BUNDLE.as_posix()}: missing keys {sorted(missing)}")
        return
    sources: dict[str, Callable[[], Any]] = {
        "projects": lambda: _read(root / "research/active/projects.json"),
        "problems": lambda: _read(root / "research/open-problems/backlog.json"),
        "findings": lambda: load_findings(root),
        "publications": lambda: public_publications(root),
        "corrections": lambda: load_corrections(root),
        "tensions": lambda: load_tensions(root),
    }
    for key, load in sources.items():
        c.items += 1
        try:
            expected = load()
        except (ValueError, OSError, KeyError) as e:
            c.problems.append(f"bundle.{key}: source records invalid ({e})")
            continue
        if bundle[key] != expected:
            c.problems.append(f"bundle.{key} differs from its source records; run `python -m lab export`")
    index = {e["path"]: e["sha256"] for e in Registry(root).entries()}
    for art in bundle["artifact_manifest"]:
        c.items += 1
        p = art.get("path")
        if index.get(p) != art.get("sha256"):
            c.problems.append(f"bundle.artifact_manifest: {p} is not indexed in the registry with that sha256")
        elif not (root / p).is_file() or sha256(root / p) != art["sha256"]:
            c.problems.append(f"bundle.artifact_manifest: {p} is missing or does not match its sha256")
    for exp in bundle["experiments"]:
        c.items += 1
        twin = root / "website/public" / f"{exp.get('id')}.json"
        if not twin.is_file() or _read(twin) != exp:
            c.problems.append(f"bundle.experiments: {exp.get('id')} differs from website/public/{exp.get('id')}.json")
    counts = bundle["counts"]
    expected_counts = {"investigations": len(bundle["projects"]), "open_problems": len(bundle["problems"]),
                       "papers": len(bundle["papers"]),
                       "experiments": len(bundle["experiments"]) + len(bundle["findings"])}
    for key, value in expected_counts.items():
        if counts.get(key) != value:
            c.problems.append(f"bundle.counts.{key} is {counts.get(key)!r}; the bundle holds {value}")


CHECKS: tuple[tuple[str, str, Callable[[Path, Check], None]], ...] = (
    ("registry", "run files match their sha256; index matches its hash chain", check_registry),
    ("exchange", "research/exchange records are valid", check_exchange),
    ("publications", "review gate passes; artifacts are indexed, non-failed runs", check_publications),
    ("summaries", "public summaries cite registry-indexed artifacts", check_summaries),
    ("lifecycle", "every problem's derived history follows the allowed transitions", check_lifecycle),
    ("programs", "program manifests own every record exactly once", check_programs),
    ("bundle", "website/public/data.json matches the records", check_bundle),
)


def run_all(root: Path = ROOT, only: set[str] | None = None) -> list[Check]:
    root = Path(root).resolve()
    results = []
    for name, description, fn in CHECKS:
        if only and name not in only:
            continue
        c = Check(name, description)
        try:
            fn(root, c)
        except Exception as e:  # a crashing check is a failing check, never a silent pass
            c.problems.append(f"check crashed: {type(e).__name__}: {e}")
        results.append(c)
    return results
