"""Research programs: the lab's modules, each declared by a manifest.

The kernel (``lab/``: registry, exchange records, review gate, lifecycle, integrity) is shared
and owned by no program. Everything domain-specific belongs to exactly one program, declared in
``research/programs/<id>.json`` (docs/adr/0005-research-programs-as-modules.md)::

    {
      "schema": "riza.program/1",
      "id": "reliability",                 # equals the file name
      "title": "Reliability",
      "domain": "AI reliability",          # the domain string used by backlog, projects, summaries
      "status": "active",                  # active iff it owns an Active project
      "question": "...",
      "owns": {
        "problems": ["Q-001", ...],        # backlog ids
        "projects": ["R-001"],             # research/active/projects.json ids
        "experiments": ["EXP-001", ...],   # experiment families; EXP-006 owns EXP-006.loop1, EXP-006-replication-t3
        "publications": ["calibration-under-shift"],
        "paths": ["research/active/calibration-shift", ...]
      },
      "routes": ["/research/useful-depth"] # program-specific website routes (shared routes are kernel)
    }

``validate`` takes already-loaded data so tests can exercise each rule; ``check`` loads the
repository. Standard library only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .io import ROOT

SCHEMA = "riza.program/1"
PROGRAMS = Path("research") / "programs"
STATUSES = ("active", "planned")
_ID = re.compile(r"^[a-z][a-z0-9-]{1,39}$")
_ROUTE = re.compile(r"^/[a-z0-9\-/\[\]]*$")
_KEYS = {"schema", "id", "title", "domain", "status", "question", "owns", "routes"}
_OWNS = {"problems", "projects", "experiments", "publications", "paths"}


def family_of(experiment_id: str, families: Iterable[str]) -> list[str]:
    """Families that own an experiment id: the id itself, or the family followed by '.' or '-'."""
    return [f for f in families if experiment_id == f or experiment_id.startswith((f + ".", f + "-"))]


def _route_page(root: Path, route: str) -> Path:
    parts = [p for p in route.strip("/").split("/") if p]
    return root.joinpath("website", "app", *parts, "page.tsx")


def validate(manifests: Mapping[str, Mapping[str, Any]], *, problems: Sequence[Mapping[str, Any]],
             projects: Sequence[Mapping[str, Any]], experiment_ids: Iterable[str],
             publications: Mapping[str, Sequence[str]], summaries: Sequence[Mapping[str, Any]],
             root: Path) -> list[str]:
    """Return problems with the manifests. ``manifests`` maps file stem -> manifest;
    ``publications`` maps slug -> experiment ids of its artifacts."""
    out: list[str] = []
    valid: dict[str, Mapping[str, Any]] = {}
    for stem, m in sorted(manifests.items()):
        where = f"{PROGRAMS.as_posix()}/{stem}.json"
        if not isinstance(m, Mapping):
            out.append(f"{where}: must be a JSON object")
            continue
        unknown = set(m) - _KEYS
        missing = _KEYS - set(m)
        if unknown or missing:
            out.append(f"{where}: unknown fields {sorted(unknown)}, missing fields {sorted(missing)}")
            continue
        if m["schema"] != SCHEMA:
            out.append(f"{where}: schema must be {SCHEMA}")
        if not isinstance(m["id"], str) or not _ID.match(m["id"]) or m["id"] != stem:
            out.append(f"{where}: id must match {_ID.pattern} and equal the file name")
        if m["status"] not in STATUSES:
            out.append(f"{where}: status must be one of {STATUSES}")
        for key in ("title", "domain", "question"):
            if not isinstance(m[key], str) or not m[key].strip():
                out.append(f"{where}: {key} must be non-empty text")
        owns = m["owns"]
        if not isinstance(owns, Mapping) or set(owns) != _OWNS or any(
                not isinstance(v, list) or any(not isinstance(x, str) or not x for x in v) for v in owns.values()):
            out.append(f"{where}: owns must have exactly {sorted(_OWNS)}, each a list of non-empty strings")
            continue
        if not isinstance(m["routes"], list) or any(not isinstance(r, str) or not _ROUTE.match(r) for r in m["routes"]):
            out.append(f"{where}: routes must be a list of site paths like /research/topic")
            continue
        valid[stem] = m

    domains: dict[str, str] = {}
    for stem, m in valid.items():
        if m["domain"] in domains:
            out.append(f"programs {domains[m['domain']]} and {stem} both claim domain {m['domain']!r}")
        domains.setdefault(m["domain"], stem)

    def owners(kind: str) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for stem, m in valid.items():
            for item in m["owns"][kind]:
                found.setdefault(item, []).append(stem)
        return found

    # Problems and projects: owned exactly once, by the program of their domain.
    for kind, records in (("problems", problems), ("projects", projects)):
        own = owners(kind)
        ids = {r["id"] for r in records}
        for item in sorted(set(own) - ids):
            out.append(f"{', '.join(own[item])}: owns unknown {kind[:-1]} {item}")
        for r in records:
            who = own.get(r["id"], [])
            if len(who) != 1:
                out.append(f"{kind[:-1]} {r['id']} must be owned by exactly one program (owned by {who or 'none'})")
            elif valid[who[0]]["domain"] != r.get("domain"):
                out.append(f"{kind[:-1]} {r['id']} has domain {r.get('domain')!r} but is owned by "
                           f"{who[0]} ({valid[who[0]]['domain']!r})")

    # Program status follows its projects.
    stage = {p["id"]: p.get("stage") for p in projects}
    for stem, m in valid.items():
        active = any(stage.get(r) == "Active" for r in m["owns"]["projects"])
        if (m["status"] == "active") != active:
            out.append(f"{stem}: status {m['status']!r} but {'an' if active else 'no'} owned project is Active")

    # Experiments: every registered experiment id belongs to exactly one family.
    families = owners("experiments")
    for fam, who in sorted(families.items()):
        if len(who) > 1:
            out.append(f"experiment family {fam} is claimed by {', '.join(who)}")
    experiment_ids = sorted(set(experiment_ids))
    for eid in experiment_ids:
        fams = family_of(eid, families)
        stems = sorted({s for f in fams for s in families[f]})
        if len(stems) != 1:
            out.append(f"registered experiment {eid} must belong to exactly one program (matches {stems or 'none'})")
    for fam in sorted(families):
        if not any(family_of(eid, [fam]) for eid in experiment_ids):
            out.append(f"{', '.join(families[fam])}: experiment family {fam} has no registered run")

    def program_of(eid: str) -> str | None:
        stems = {s for f in family_of(eid, families) for s in families[f]}
        return stems.pop() if len(stems) == 1 else None

    # Publications: owned exactly once, and their artifacts come from the same program.
    pubs = owners("publications")
    for slug in sorted(set(pubs) - set(publications)):
        out.append(f"{', '.join(pubs[slug])}: owns unknown publication {slug}")
    for slug, eids in sorted(publications.items()):
        who = pubs.get(slug, [])
        if len(who) != 1:
            out.append(f"publication {slug} must be owned by exactly one program (owned by {who or 'none'})")
            continue
        for eid in eids:
            if program_of(eid) not in (None, who[0]):
                out.append(f"publication {slug} ({who[0]}) cites {eid}, which belongs to {program_of(eid)}")

    # Summaries: the domain shown on the site matches the program that owns the experiment.
    for s in summaries:
        prog = program_of(str(s.get("id", "")))
        if prog and valid[prog]["domain"] != s.get("domain"):
            out.append(f"summary {s.get('id')} has domain {s.get('domain')!r} but {s.get('id')} belongs to {prog}")

    # Paths and routes exist, and no two programs claim the same path or route.
    for item, who in sorted(owners("paths").items()):
        if len(who) > 1:
            out.append(f"path {item} is claimed by {', '.join(who)}")
        if not (root / item).exists():
            out.append(f"{', '.join(who)}: path {item} does not exist")
    routes: dict[str, list[str]] = {}
    for stem, m in valid.items():
        for r in m["routes"]:
            routes.setdefault(r, []).append(stem)
    for r, who in sorted(routes.items()):
        if len(who) > 1:
            out.append(f"route {r} is claimed by {', '.join(who)}")
        if not _route_page(root, r).is_file():
            out.append(f"{', '.join(who)}: route {r} has no website/app{r}/page.tsx")
    return out


def load(root: Path = ROOT) -> dict[str, Any]:
    base = Path(root) / PROGRAMS
    out: dict[str, Any] = {}
    for path in sorted(base.glob("*.json")) if base.exists() else []:
        out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return out


def check(root: Path = ROOT) -> tuple[int, list[str]]:
    """(number of manifests, problems) for the repository at ``root``."""
    from .registry import Registry

    root = Path(root).resolve()
    try:
        manifests = load(root)
    except ValueError as e:
        return 0, [f"{PROGRAMS.as_posix()}: invalid JSON ({e})"]
    if not manifests:
        return 0, [f"{PROGRAMS.as_posix()}: no program manifests"]
    read = lambda rel: json.loads((root / rel).read_text(encoding="utf-8"))  # noqa: E731
    problems = read("research/open-problems/backlog.json")
    projects = read("research/active/projects.json")
    entries = Registry(root).entries()
    run_ids = {e["path"]: e["id"] for e in entries}
    publications: dict[str, list[str]] = {}
    for meta_path in sorted((root / "publications").glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        publications[meta_path.parent.name] = [run_ids[a["path"]] for a in meta.get("artifacts", [])
                                                if a.get("path") in run_ids]
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "experiments/summaries").glob("*.json"))]
    return len(manifests), validate(manifests, problems=problems, projects=projects,
                                    experiment_ids=run_ids.values(), publications=publications,
                                    summaries=summaries, root=root)
