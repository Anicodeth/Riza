"""The research lifecycle: the discovery loop as a state machine over existing records.

Each open problem (``research/open-problems/backlog.json``) moves through

    question -> hypothesis -> preregistered -> running -> result -> in-review -> published -> retracted
                                                             ^          |
                                                             +----------+  (revise or discard)

The state is never stored. It is derived from the records the lab already keeps, so a state
cannot disagree with the evidence (docs/adr/0004-research-lifecycle-state-machine.md):

=================  ===================================================  =====================
Record             How it links to a problem                            States it evidences
=================  ===================================================  =====================
PREREGISTRATION    ``Q-nnn`` in the first 15 lines; date from            hypothesis, preregistered
*.md               ``Registered: YYYY-MM-DD`` (undated otherwise)
exchange           ``refs`` contains ``Q-nnn``                          hypothesis
Hypothesis
exchange           ``refs`` or ``hypothesis_id`` is ``Q-nnn``           hypothesis, preregistered
ExperimentProposal
registry run       run record ``open_problems``                         running (+ result unless failed)
summary            ``experiments/summaries/*.json`` ``problems``        result
publication        an artifact is a run or summary linked to the        in-review (first review date)
                   problem                                              published (``meta.published``)
discard decision   ``decision.json`` with ``discard``                   result (back from in-review)
correction         ``research/corrections.json`` kind ``retraction``,   retracted
                   ``record`` is the problem or a linked publication
=================  ===================================================  =====================

The derived history is checked against ``TRANSITIONS``: a subject may only advance one edge at a
time. Dates have day granularity; records on the same day are ordered by stage, which gives the
benefit of the doubt (documented in docs/feature-status.md). Known violations can be listed with
a reason in ``research/lifecycle-waivers.json``; a waiver that no longer matches a violation is
itself a failure, so the list can only shrink. Standard library only.
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from .io import ROOT

STATES: tuple[str, ...] = ("question", "hypothesis", "preregistered", "running", "result",
                           "in-review", "published", "retracted")
RANK = {s: i for i, s in enumerate(STATES)}
TRANSITIONS: dict[str, frozenset[str]] = {
    "question": frozenset({"hypothesis"}),
    "hypothesis": frozenset({"preregistered"}),
    "preregistered": frozenset({"running"}),
    "running": frozenset({"result"}),
    "result": frozenset({"in-review"}),
    "in-review": frozenset({"published", "result"}),  # result: the manuscript was discarded
    "published": frozenset({"retracted"}),
    "retracted": frozenset(),
}
# Record kinds that may move a subject backwards along TRANSITIONS (in-review -> result).
# Ordinary result evidence, such as another run finishing during review, never does.
DECISION_KINDS = frozenset({"decision"})
WAIVERS = Path("research") / "lifecycle-waivers.json"
RULES = {
    "LC-SKIP": "a subject advanced past a state without a record evidencing it",
    "LC-UNKNOWN": "a record links to a problem id that is not in the backlog",
}
_Q = re.compile(r"\bQ-\d{3}\b")
_REGISTERED = re.compile(r"Registered:\W*(\d{4}-\d{2}-\d{2})")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}")
PREREG_GLOBS = ("research/**/PREREGISTRATION*.md", "mathematical-proofs/**/PREREGISTRATION*.md")
_HEADER_LINES = 15


@dataclasses.dataclass(frozen=True)
class Evidence:
    """One record, read as evidence that ``subject`` reached each of ``states``."""
    subject: str
    states: tuple[str, ...]
    day: str | None  # YYYY-MM-DD; None when the record carries no date
    source: str      # repository path of the record
    kind: str


@dataclasses.dataclass(frozen=True)
class Transition:
    frm: str
    to: str
    day: str | None
    source: str


@dataclasses.dataclass(frozen=True)
class Violation:
    subject: str
    rule: str
    message: str


@dataclasses.dataclass
class Subject:
    id: str
    title: str
    state: str
    history: list[Transition]
    evidence: list[Evidence]

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "state": self.state,
                "history": [dataclasses.asdict(t) for t in self.history],
                "evidence": sorted({e.source for e in self.evidence})}


@dataclasses.dataclass
class Report:
    subjects: list[Subject]
    violations: list[Violation]    # not waived: these fail the integrity check
    waived: list[tuple[Violation, str]]
    stale_waivers: list[dict[str, Any]]
    warnings: list[str]


def _day(value: Any) -> str | None:
    return value[:10] if isinstance(value, str) and _DAY.match(value) else None


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def collect(root: Path = ROOT) -> tuple[list[dict[str, Any]], list[Evidence], list[str]]:
    """Read the backlog and every record that evidences a lifecycle state.

    Unreadable records are skipped with a warning: the registry, exchange and review checks
    report them as failures in their own right.
    """
    from . import artifacts  # local import: lifecycle must stay importable without side effects
    from .registry import Registry

    root = Path(root).resolve()
    problems = _read(root / "research/open-problems/backlog.json")
    evidence: list[Evidence] = []
    warnings: list[str] = []
    linked: dict[str, set[str]] = {}  # artifact path -> problems it is evidence for

    # Registry runs.
    try:
        entries = Registry(root).entries()
    except ValueError as e:
        entries = []
        warnings.append(f"registry unreadable: {e}")
    for entry in entries:
        path = root / str(entry.get("path", ""))
        try:
            record = _read(path)
        except (OSError, ValueError):
            warnings.append(f"{entry.get('path')}: run record unreadable; skipped")
            continue
        ops = record.get("open_problems") or []
        states = ("running",) if entry.get("status") == "failed" else ("running", "result")
        for q in ops:
            evidence.append(Evidence(q, states, _day(entry.get("created_at")), str(entry["path"]), "run"))
        linked.setdefault(str(entry["path"]), set()).update(ops)

    # Reviewed public summaries.
    for path in sorted((root / "experiments/summaries").glob("*.json")):
        try:
            summary = _read(path)
        except ValueError:
            warnings.append(f"{_rel(path, root)}: unreadable; skipped")
            continue
        qs = summary.get("problems") or []
        for q in qs:
            evidence.append(Evidence(q, ("result",), _day(summary.get("date")), _rel(path, root), "summary"))
        art = (summary.get("artifact") or {}).get("path")
        if art:
            linked.setdefault(art, set()).update(qs)

    # Preregistrations.
    seen: set[Path] = set()
    for pattern in PREREG_GLOBS:
        for path in sorted(root.glob(pattern)):
            if path in seen:
                continue
            seen.add(path)
            header = "\n".join(path.read_text(encoding="utf-8").splitlines()[:_HEADER_LINES])
            m = _REGISTERED.search(header)
            day = m.group(1) if m else None
            rel = _rel(path, root)
            qs = sorted(set(_Q.findall(header)))
            if not qs:
                warnings.append(f"{rel}: names no open problem in its first {_HEADER_LINES} lines")
            for q in qs:
                evidence.append(Evidence(q, ("hypothesis", "preregistered"), day, rel, "preregistration"))
            if qs and day is None:
                warnings.append(f"{rel}: no 'Registered: YYYY-MM-DD' line, so its order relative to "
                                f"runs for {', '.join(qs)} is unverified")

    # Exchange records.
    for path in artifacts.iter_paths(root):
        try:
            rec = artifacts.load(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue  # `python -m lab exchange validate` reports it
        rel = _rel(path, root)
        if rec.kind == "hypothesis":
            for q in sorted({r for r in rec.refs if _Q.fullmatch(r)}):
                evidence.append(Evidence(q, ("hypothesis",), _day(rec.created_at), rel, "hypothesis"))
        elif rec.kind == "experiment-proposal":
            refs = set(rec.refs) | {getattr(rec, "hypothesis_id", "")}
            for q in sorted({r for r in refs if _Q.fullmatch(r)}):
                evidence.append(Evidence(q, ("hypothesis", "preregistered"), _day(rec.created_at), rel,
                                         "experiment-proposal"))

    # Publications.
    pub_subjects: dict[str, set[str]] = {}
    for meta_path in sorted((root / "publications").glob("*/meta.json")):
        folder = meta_path.parent
        try:
            meta = _read(meta_path)
        except ValueError:
            warnings.append(f"{_rel(meta_path, root)}: unreadable; skipped")
            continue
        qs: set[str] = set()
        for art in meta.get("artifacts", []):
            qs |= linked.get(art.get("path", ""), set())
        pub_subjects[folder.name] = qs
        if not qs:
            warnings.append(f"publications/{folder.name}: no artifact links it to an open problem")
        review_days = []
        for review in sorted(folder.glob("reviews/round-*/*.json")):
            try:
                review_days.append(_day(_read(review).get("date")))
            except ValueError:
                pass
        submitted = min((d for d in review_days if d), default=None)
        decision_path = folder / "decision.json"
        decision = _read(decision_path) if decision_path.exists() else {}
        for q in sorted(qs):
            evidence.append(Evidence(q, ("in-review",), submitted, _rel(meta_path, root), "publication"))
            if meta.get("status") == "published":
                day = _day(meta.get("published")) or _day(decision.get("date"))
                evidence.append(Evidence(q, ("published",), day, _rel(meta_path, root), "publication"))
            elif meta.get("status") == "discarded" and decision.get("decision") == "discard":
                evidence.append(Evidence(q, ("result",), _day(decision.get("date")),
                                         _rel(decision_path, root), "decision"))

    # Corrections and retractions.
    corrections_path = root / "research/corrections.json"
    corrections = _read(corrections_path) if corrections_path.exists() else []
    for c in corrections:
        if str(c.get("kind", "")).lower() != "retraction":
            continue
        record = str(c.get("record", ""))
        targets = {record} if _Q.fullmatch(record) else pub_subjects.get(record, set())
        for q in sorted(targets):
            evidence.append(Evidence(q, ("retracted",), _day(c.get("date")), "research/corrections.json",
                                     "correction"))
    return problems, evidence, warnings


def _ordered(entries: list[tuple[str | None, str, Evidence]]) -> list[tuple[str | None, str, Evidence]]:
    """Dated entries by (day, stage), with review decisions after every other record of their
    day: a decision responds to the reviews, so a same-day discard must follow the in-review
    evidence. Each undated non-decision entry goes just before the first dated entry of a later
    stage (the earliest position its stage allows); undated decisions go last."""
    def is_decision(e: tuple[str | None, str, Evidence]) -> bool:
        return e[2].kind in DECISION_KINDS
    dated = sorted((e for e in entries if e[0]), key=lambda e: (e[0], is_decision(e), RANK[e[1]], e[2].source))
    undated = [e for e in entries if not e[0]]
    for entry in sorted((e for e in undated if not is_decision(e)), key=lambda e: (RANK[e[1]], e[2].source)):
        i = next((k for k, d in enumerate(dated) if RANK[d[1]] > RANK[entry[1]]), len(dated))
        dated.insert(i, entry)
    dated += sorted((e for e in undated if is_decision(e)), key=lambda e: e[2].source)
    return dated


def derive(problems: Sequence[dict[str, Any]], evidence: Iterable[Evidence]) -> tuple[list[Subject], list[Violation]]:
    """Walk each problem's evidence in time order and check every advance against TRANSITIONS."""
    evidence = list(evidence)
    known = {p["id"] for p in problems}
    violations = [Violation(e.subject, "LC-UNKNOWN", f"{e.source} links to {e.subject}, which is not in the backlog")
                  for e in evidence if e.subject not in known]
    subjects = []
    for p in problems:
        own = [e for e in evidence if e.subject == p["id"]]
        entries = [(e.day, s, e) for e in own for s in e.states]
        state, history = "question", []
        for day, target, ev in _ordered(entries):
            if target == state:
                continue
            backward = RANK[target] < RANK[state]
            if target in TRANSITIONS[state] and (not backward or ev.kind in DECISION_KINDS):
                history.append(Transition(state, target, day, ev.source))
                state = target
            elif RANK[target] > RANK[state]:
                missing = [s for s in STATES[RANK[state] + 1:RANK[target]] if s != "retracted"]
                violations.append(Violation(p["id"], "LC-SKIP",
                                            f"{p['id']}: {state} -> {target} skips {', '.join(missing)} "
                                            f"(first {target} evidence: {ev.source})"))
                history.append(Transition(state, target, day, ev.source))
                state = target
            # else: an earlier-stage record after the subject moved on (e.g. another run during
            # review or after publication) supports the history but does not move the state
            # backwards; only a review decision can.
        subjects.append(Subject(p["id"], p.get("title", ""), state, history, own))
    return subjects, violations


def load_waivers(root: Path = ROOT) -> list[dict[str, Any]]:
    path = Path(root) / WAIVERS
    if not path.exists():
        return []
    data = _read(path)
    waivers = data.get("waivers") if isinstance(data, dict) else None
    if not isinstance(waivers, list):
        raise ValueError(f"{WAIVERS.as_posix()}: expected an object with a 'waivers' list")
    for i, w in enumerate(waivers):
        for key in ("subject", "rule", "reason", "recorded"):
            if not isinstance(w.get(key), str) or not w[key].strip():
                raise ValueError(f"{WAIVERS.as_posix()}: waiver {i} needs a non-empty {key}")
        if w["rule"] not in RULES:
            raise ValueError(f"{WAIVERS.as_posix()}: waiver {i} names unknown rule {w['rule']!r}")
    return waivers


def check(root: Path = ROOT) -> Report:
    problems, evidence, warnings = collect(root)
    subjects, violations = derive(problems, evidence)
    waivers = load_waivers(root)
    by_key = {(w["subject"], w["rule"]): w for w in waivers}
    open_, waived, used = [], [], set()
    for v in violations:
        w = by_key.get((v.subject, v.rule))
        if w:
            waived.append((v, w["reason"]))
            used.add((v.subject, v.rule))
        else:
            open_.append(v)
    stale = [w for w in waivers if (w["subject"], w["rule"]) not in used]
    return Report(subjects, open_, waived, stale, warnings)
