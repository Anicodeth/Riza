"""Typed research-exchange records that agents pass through the repository instead of chat.

Records live at ``research/exchange/<YYYY-MM-DD>/<kind>-<id>.json``, are validated on write
and on ``python -m lab exchange validate``, and are never overwritten: a revision is a new
record whose ``supersedes`` names the old one. Standard library only.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, ClassVar, Iterator

from .io import ROOT
from .registry import canonical_bytes

SCHEMA = "riza.exchange/1"
EXCHANGE = Path("research") / "exchange"
EVIDENCE_STATUSES = ("Speculative", "Hypothesis", "Preliminary", "Experimentally supported",
                     "Replicated", "Formally verified", "Peer-reviewed")
VERDICTS = ("CONFIRMED", "REFUTED", "UNCLEAR")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
# Agents are named "claude", "chatgpt", "ci", or "human:<github-login>"; optional "/<role>" suffix.
_AGENT = re.compile(r"^(claude|chatgpt|ci|human:[A-Za-z0-9-]{1,39})(/[a-z0-9_-]{1,40})?$")


def _text(value: Any, field: str, *, max_len: int = 20_000) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > max_len:
        raise ValueError(f"{field}: non-empty text up to {max_len} characters required")


def _str_list(value: Any, field: str, *, nonempty: bool = False) -> None:
    if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError(f"{field}: list of non-empty strings required")
    if nonempty and not value:
        raise ValueError(f"{field}: at least one entry required")


@dataclasses.dataclass
class Artifact:
    """Fields shared by every record kind."""
    kind: ClassVar[str] = ""
    id: str
    author: str
    title: str
    created_at: str = ""
    refs: list[str] = dataclasses.field(default_factory=list)  # issues, PRs, run paths, paper ids
    supersedes: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    def validate(self) -> None:
        if not _ID.match(self.id):
            raise ValueError("id must match " + _ID.pattern)
        if not _AGENT.match(self.author):
            raise ValueError("author must be claude, chatgpt, ci or human:<login> (optional /role)")
        _text(self.title, "title", max_len=200)
        dt.datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        _str_list(self.refs, "refs")
        if self.supersedes and not _ID.match(self.supersedes):
            raise ValueError("supersedes must be a record id")
        self._validate_kind()

    def _validate_kind(self) -> None:  # pragma: no cover - overridden
        pass

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {"schema": SCHEMA, "kind": self.kind, **dataclasses.asdict(self)}

    @property
    def day(self) -> str:
        return self.created_at[:10]


@dataclasses.dataclass
class ResearchNote(Artifact):
    kind: ClassVar[str] = "research-note"
    body: str = ""
    source_ids: list[str] = dataclasses.field(default_factory=list)
    tags: list[str] = dataclasses.field(default_factory=list)

    def _validate_kind(self) -> None:
        _text(self.body, "body")
        _str_list(self.source_ids, "source_ids")
        _str_list(self.tags, "tags")


@dataclasses.dataclass
class Hypothesis(Artifact):
    kind: ClassVar[str] = "hypothesis"
    statement: str = ""
    falsification: str = ""
    predictions: list[str] = dataclasses.field(default_factory=list)
    evidence_status: str = "Hypothesis"
    evidence: list[str] = dataclasses.field(default_factory=list)
    source_ids: list[str] = dataclasses.field(default_factory=list)
    open_problems: list[str] = dataclasses.field(default_factory=list)

    def _validate_kind(self) -> None:
        _text(self.statement, "statement")
        _text(self.falsification, "falsification")
        _str_list(self.predictions, "predictions", nonempty=True)
        if self.evidence_status not in EVIDENCE_STATUSES:
            raise ValueError(f"evidence_status must be one of {EVIDENCE_STATUSES}")
        _str_list(self.evidence, "evidence")
        if self.evidence_status not in ("Speculative", "Hypothesis") and not self.evidence:
            raise ValueError("evidence_status above Hypothesis requires evidence references")
        _str_list(self.source_ids, "source_ids")
        _str_list(self.open_problems, "open_problems")


@dataclasses.dataclass
class ExperimentProposal(Artifact):
    kind: ClassVar[str] = "experiment-proposal"
    hypothesis_id: str = ""
    question: str = ""
    method: str = ""
    baselines: list[str] = dataclasses.field(default_factory=list)
    datasets: list[str] = dataclasses.field(default_factory=list)
    metrics: list[str] = dataclasses.field(default_factory=list)
    seeds: int = 0
    splits: str = ""
    falsification: str = ""
    compute_estimate: str = ""
    deliverables: list[str] = dataclasses.field(default_factory=list)

    def _validate_kind(self) -> None:
        if not _ID.match(self.hypothesis_id):
            raise ValueError("hypothesis_id must reference a Hypothesis record or project id")
        for name in ("question", "method", "splits", "falsification", "compute_estimate"):
            _text(getattr(self, name), name)
        for name in ("baselines", "metrics", "deliverables"):
            _str_list(getattr(self, name), name, nonempty=True)
        _str_list(self.datasets, "datasets")
        if isinstance(self.seeds, bool) or not isinstance(self.seeds, int) or self.seeds < 1:
            raise ValueError("seeds: positive integer count required")


@dataclasses.dataclass
class ReviewFinding(Artifact):
    kind: ClassVar[str] = "review-finding"
    claim_id: str = ""
    verdict: str = "UNCLEAR"
    evidence: list[str] = dataclasses.field(default_factory=list)
    rationale: str = ""
    independent: bool = False  # True only if the reviewer did not see other reviews first

    def _validate_kind(self) -> None:
        _text(self.claim_id, "claim_id", max_len=200)
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        _str_list(self.evidence, "evidence")
        if self.verdict != "UNCLEAR" and not self.evidence:
            raise ValueError("CONFIRMED/REFUTED verdicts require evidence references")
        _text(self.rationale, "rationale")
        if not isinstance(self.independent, bool):
            raise ValueError("independent must be a boolean")


@dataclasses.dataclass
class Handoff(Artifact):
    kind: ClassVar[str] = "handoff"
    from_agent: str = ""
    to_agent: str = ""
    summary: str = ""
    artifact_refs: list[str] = dataclasses.field(default_factory=list)
    open_questions: list[str] = dataclasses.field(default_factory=list)
    issue: str = ""   # e.g. "#12" or a full issue URL
    branch: str = ""

    def _validate_kind(self) -> None:
        for name in ("from_agent", "to_agent"):
            if not _AGENT.match(getattr(self, name)):
                raise ValueError(f"{name} must be claude, chatgpt, ci or human:<login>")
        if self.from_agent == self.to_agent:
            raise ValueError("handoff must change agents")
        _text(self.summary, "summary")
        _str_list(self.artifact_refs, "artifact_refs", nonempty=True)
        _str_list(self.open_questions, "open_questions")


KINDS: dict[str, type[Artifact]] = {c.kind: c for c in
                                    (ResearchNote, Hypothesis, ExperimentProposal, ReviewFinding, Handoff)}


def from_dict(data: Any) -> Artifact:
    if not isinstance(data, dict):
        raise ValueError("record must be a JSON object")
    if data.get("schema") != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    cls = KINDS.get(data.get("kind", ""))
    if cls is None:
        raise ValueError(f"unknown kind {data.get('kind')!r}; expected one of {sorted(KINDS)}")
    fields = {f.name for f in dataclasses.fields(cls)}
    extra = set(data) - fields - {"schema", "kind"}
    if extra:
        raise ValueError(f"unknown fields {sorted(extra)}")
    try:
        record = cls(**{k: v for k, v in data.items() if k in fields})
    except TypeError as e:
        raise ValueError(str(e)) from e
    record.validate()
    return record


def path_for(record: Artifact, root: Path = ROOT) -> Path:
    return Path(root) / EXCHANGE / record.day / f"{record.kind}-{record.id}.json"


def write(record: Artifact, root: Path = ROOT) -> Path:
    """Validate and write a record; refuses to overwrite an existing file."""
    data = canonical_bytes(record.to_dict())
    path = path_for(record, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    return path


def load(path: Path) -> Artifact:
    path = Path(path)
    record = from_dict(json.loads(path.read_text(encoding="utf-8")))
    expected = f"{record.kind}-{record.id}.json"
    if path.name != expected or path.parent.name != record.day:
        raise ValueError(f"file must be named <created_at date>/{expected}")
    return record


def iter_paths(root: Path = ROOT) -> Iterator[Path]:
    base = Path(root) / EXCHANGE
    if base.exists():
        yield from sorted(base.rglob("*.json"))


def validate_all(paths: list[Path] | None = None, root: Path = ROOT) -> list[str]:
    """Return problems for every record (and duplicate ids per kind); empty means valid."""
    problems: list[str] = []
    seen: dict[tuple[str, str], Path] = {}
    for p in paths if paths is not None else list(iter_paths(root)):
        try:
            r = load(p)
        except (ValueError, json.JSONDecodeError, OSError) as e:
            problems.append(f"{p}: {e}")
            continue
        key = (r.kind, r.id)
        if key in seen:
            problems.append(f"{p}: duplicate {r.kind} id {r.id!r} (also {seen[key]})")
        seen[key] = p
    return problems
