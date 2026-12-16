"""Internal multi-agent review of research publications.

A publication lives in publications/<slug>/:
  meta.json                 title, abstract, type, authors (with AI involvement disclosed), artifacts, status
  manuscript.md             the manuscript (Markdown, with $math$)
  reviews/round-<n>/<reviewer>.json   one structured review per reviewer per round
  responses/round-<n>.json  the authors' point-by-point response to round n
  decision.json             the editor's decision: publish, revise or discard

The rules below are what "reviewed" means at Riza. Internal AI review is never reported as peer
review: a published record keeps its own evidence status, and "Peer-reviewed" stays reserved for
external academic review.
"""
from __future__ import annotations
import json
from pathlib import Path
from .io import sha256

RECOMMENDATIONS = ("accept", "minor-revision", "major-revision", "reject")
DECISIONS = ("publish", "revise", "discard")
STATUSES = ("in-review", "published", "discarded")
TYPES = ("reproduction", "original-research", "technical-report", "negative-result")
MIN_REVIEWERS = 3
MAX_ROUNDS = 3


EVIDENCE = ("Speculative", "Hypothesis", "Preliminary", "Experimentally supported", "Replicated",
            "Formally verified", "Peer-reviewed")


class ReviewError(ValueError):
    pass


def _record_exists(root: Path, record: dict | None) -> bool:
    """A supporting record must point at a file in the repository and match its sha256."""
    if not record or not record.get("path") or not record.get("sha256"):
        return False
    path = root / record["path"]
    return path.is_file() and sha256(path) == record["sha256"]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_review(r: dict, where: str) -> None:
    for key in ("reviewer", "round", "recommendation", "confidence", "summary", "strengths", "concerns",
                "checks_performed", "date"):
        if key not in r:
            raise ReviewError(f"{where}: missing {key}")
    if r["recommendation"] not in RECOMMENDATIONS:
        raise ReviewError(f"{where}: recommendation must be one of {RECOMMENDATIONS}")
    if not (isinstance(r["confidence"], int) and 1 <= r["confidence"] <= 5):
        raise ReviewError(f"{where}: confidence must be an integer 1-5")
    rev = r["reviewer"]
    if not rev.get("id") or not rev.get("expertise") or rev.get("kind") not in ("ai-agent", "human"):
        raise ReviewError(f"{where}: reviewer needs id, expertise and kind (ai-agent|human)")
    for i, c in enumerate(r["concerns"]):
        if c.get("severity") not in ("major", "minor") or not c.get("text"):
            raise ReviewError(f"{where}: concern {i} needs severity (major|minor) and text")
    if not r["checks_performed"]:
        raise ReviewError(f"{where}: a review must state what the reviewer actually checked")


def load_publication(folder: Path, root: Path) -> dict:
    """Load and validate one publication. Raises ReviewError if its record breaks the rules."""
    meta = _load(folder / "meta.json")
    slug = folder.name
    if meta.get("slug") != slug:
        raise ReviewError(f"{slug}: meta.slug must equal the folder name")
    if meta.get("status") not in STATUSES or meta.get("type") not in TYPES:
        raise ReviewError(f"{slug}: invalid status or type")
    if not meta.get("disclosure"):
        raise ReviewError(f"{slug}: AI involvement must be disclosed")
    status = meta.get("evidence_status")
    if status not in EVIDENCE:
        raise ReviewError(f"{slug}: unknown evidence status {status!r}")
    if status == "Peer-reviewed":
        raise ReviewError(f"{slug}: internal review cannot confer Peer-reviewed status")
    for art in meta.get("artifacts", []):
        if sha256(root / art["path"]) != art["sha256"]:
            raise ReviewError(f"{slug}: artifact {art['path']} does not match its sha256")

    rounds: list[dict] = []
    review_dir = folder / "reviews"
    for n in range(1, MAX_ROUNDS + 2):
        d = review_dir / f"round-{n}"
        if not d.exists():
            break
        if n > MAX_ROUNDS:
            raise ReviewError(f"{slug}: more than {MAX_ROUNDS} review rounds")
        reviews = []
        for f in sorted(d.glob("*.json")):
            r = _load(f)
            _check_review(r, f"{slug}/round-{n}/{f.name}")
            if r["round"] != n:
                raise ReviewError(f"{slug}/round-{n}/{f.name}: round field is {r['round']}")
            reviews.append(r)
        resp = folder / "responses" / f"round-{n}.json"
        rounds.append({"round": n, "reviews": reviews, "response": _load(resp) if resp.exists() else None})

    decision_path = folder / "decision.json"
    decision = _load(decision_path) if decision_path.exists() else None
    if decision and decision.get("decision") not in DECISIONS:
        raise ReviewError(f"{slug}: decision must be one of {DECISIONS}")
    if decision and not decision.get("rationale"):
        raise ReviewError(f"{slug}: a decision needs a rationale")

    if meta["status"] == "published":
        _check_publishable(slug, rounds, decision)
        # A published status needs the same independent evidence lab.models.Claim demands.
        if status == "Replicated" and not _record_exists(root, meta.get("replication")):
            raise ReviewError(f"{slug}: Replicated needs an independent replication record (meta.replication)")
        if status == "Formally verified" and not _record_exists(root, meta.get("formal_certificate")):
            raise ReviewError(f"{slug}: Formally verified needs a checked proof certificate (meta.formal_certificate)")
        if status not in ("Speculative", "Hypothesis") and not meta.get("artifacts"):
            raise ReviewError(f"{slug}: {status} needs at least one registered artifact")
    if meta["status"] == "discarded" and (not decision or decision["decision"] != "discard"):
        raise ReviewError(f"{slug}: a discarded publication needs a discard decision")

    manuscript = (folder / "manuscript.md").read_text(encoding="utf-8")
    return {**meta, "manuscript": manuscript, "rounds": rounds, "decision": decision}


def _check_publishable(slug: str, rounds: list[dict], decision: dict | None) -> None:
    if not rounds:
        raise ReviewError(f"{slug}: published without any review round")
    if not decision or decision["decision"] != "publish":
        raise ReviewError(f"{slug}: published without a publish decision")
    final = rounds[-1]["reviews"]
    experts = {r["reviewer"]["expertise"] for r in final}
    ids = {r["reviewer"]["id"] for r in final}
    if len(ids) < MIN_REVIEWERS or len(experts) < MIN_REVIEWERS:
        raise ReviewError(f"{slug}: final round needs >= {MIN_REVIEWERS} reviewers with distinct expertise")
    if any(r["recommendation"] in ("reject", "major-revision") for r in final):
        raise ReviewError(f"{slug}: cannot publish while a final-round reviewer recommends reject or major revision")
    # Every major concern raised before the final round must have an answer in that round's response.
    for rnd in rounds[:-1]:
        majors = [(r["reviewer"]["id"], i) for r in rnd["reviews"] for i, c in enumerate(r["concerns"])
                  if c["severity"] == "major"]
        answered = {(a["reviewer"], a["concern"]) for a in (rnd["response"] or {}).get("answers", [])
                    if a.get("action") in ("fixed", "rebutted") and a.get("text")}
        missing = [m for m in majors if m not in answered]
        if missing:
            raise ReviewError(f"{slug}: round {rnd['round']} major concerns without a fix or rebuttal: {missing}")


def load_publications(root: Path) -> list[dict]:
    base = root / "publications"
    if not base.exists():
        return []
    return [load_publication(d, root) for d in sorted(base.iterdir()) if (d / "meta.json").exists()]


def public_publications(root: Path) -> list[dict]:
    """Only published records reach the website; discarded and in-review work stays in the repo."""
    return [p for p in load_publications(root) if p["status"] == "published"]
