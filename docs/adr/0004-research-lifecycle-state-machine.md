# ADR 0004: The discovery loop as a derived lifecycle state machine

Status: proposed (2026-12-17)

## Context
Riza's direction is automating discovery: systems that pick a question, form a hypothesis,
design and run an experiment, get it reviewed and refine their understanding, with each
investigation opening the next. Until now that loop existed only as prose (CLAUDE.md,
RESEARCH_CHARTER.md, skills/). Nothing could say mechanically where a problem stands, or
detect that a step was skipped, for example a result with no preregistration behind it.

Business systems handle this with document state machines: explicit states, an allowed
transition table and a history of every transition. Copying that design literally would mean
a new `state` field on each problem that agents update by hand. That field would be one more
place where the record can disagree with the evidence, and the agents are the writers we trust
least.

## Decision
The lifecycle of an open problem has eight states, in order:

`question -> hypothesis -> preregistered -> running -> result -> in-review -> published -> retracted`

Allowed transitions (`lab/lifecycle.py`, `TRANSITIONS`) are the single forward step between
neighbours, plus `in-review -> result` (a manuscript sent back or discarded). `retracted` is
reachable only from `published`. A result that opens a new question does not loop the old
subject back; the new question is a new subject in the backlog.

**State is derived, never stored.** `lab/lifecycle.py` reads the records the lab already keeps
and treats each one as evidence for one or more states:

| Record | Evidence for |
|---|---|
| `**/PREREGISTRATION*.md` naming `Q-nnn` in its first 15 lines | hypothesis, preregistered (dated by `Registered: YYYY-MM-DD`) |
| exchange `Hypothesis` / `ExperimentProposal` with `Q-nnn` in `refs` | hypothesis / hypothesis + preregistered |
| registry run with `Q-nnn` in `open_problems` | running, plus result unless the run failed |
| `experiments/summaries/*.json` listing `Q-nnn` | result |
| publication whose artifact is a run or summary linked to `Q-nnn` | in-review (first review date), published (`meta.published`) |
| `decision.json` with `discard` | result (in-review -> result) |
| `research/corrections.json` entry with `kind: retraction` | retracted |

Records are ordered by date (day granularity; same-day records by stage; undated records at the
earliest position their stage allows). Walking them gives the current state and an explicit
transition history, each step citing the record that caused it. An advance that skips a state
is a violation (`LC-SKIP`); a record naming an unknown problem is `LC-UNKNOWN`.

`python -m lab lifecycle [--history]` prints states and histories; the `lifecycle` check of
`python -m lab integrity` fails on any violation. Violations in historical records that cannot
be fixed without editing immutable records are listed with a reason in
`research/lifecycle-waivers.json`. The suite prints them as WAIVED on every run and fails on a
waiver that no longer matches a violation, so the list can only shrink. Adding a waiver is a
reviewed change.

## Consequences
- A state cannot disagree with its evidence, and no agent has a state field to set.
- The history is as good as the dates in the records. Day granularity means a run and a
  preregistration on the same day are assumed to be in the right order. EXP-001 for Q-001 is
  such a case: the preregistration names EXP-001 as its predecessor, but both are dated
  2026-12-16, so the check passes. Undated preregistrations produce a warning.
- Linking relies on explicit problem ids in records. A run that lists problems it did not
  address (EXP-001 lists Q-001..Q-004 because `lab/pipeline.py` links every problem sharing the
  source paper) shows up as a skip. That is the intended behaviour, and the two resulting
  violations (Q-003, Q-004) are waived for review rather than hidden.
- `running` is visible only through failed runs: the registry writes a record when a run ends,
  so a run in progress leaves nothing in the repository. Live status belongs to issues and branches.
- Projects (`R-nnn`) and hypotheses inside a study (H1..H5) are not lifecycle subjects yet.
  docs/feature-status.md lists them as planned.
