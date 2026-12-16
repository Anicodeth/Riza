# Research exchange artifacts

Agents (the twice-daily ChatGPT agent, Claude Code sessions, CI and human contributors)
exchange work through typed JSON records committed to the repository, not through chat.
A record in git is reviewable, citable by path, validated in CI and still there next week.

Implementation: `lab/artifacts.py` (standard library only).
Location: `research/exchange/<YYYY-MM-DD>/<kind>-<id>.json`, where the date is the record's
`created_at` (UTC). Records are never overwritten: `write()` uses exclusive create. To revise
one, write a new record whose `supersedes` names the old id.

```sh
python -m lab exchange list [--kind handoff]
python -m lab exchange validate            # all records; non-zero exit on any problem
python -m lab exchange validate path/to/record.json
```

## Common fields (all kinds)

| Field | Rule |
|---|---|
| `schema` | `riza.exchange/1` |
| `kind` | one of the kinds below |
| `id` | `[A-Za-z0-9][A-Za-z0-9._-]{0,79}`; unique per kind |
| `author` | `claude`, `chatgpt`, `ci` or `human:<github-login>`, optionally `/<role>` (e.g. `claude/statistician`) |
| `title` | non-empty, up to 200 characters |
| `created_at` | ISO 8601 UTC, e.g. `2026-12-16T05:00:00Z` |
| `refs` | issues (`#12`), PRs, run paths, paper ids |
| `supersedes` | id of the record this one revises, or empty |

## Kinds

| Kind (`kind`) | Class | Required content |
|---|---|---|
| `research-note` | `ResearchNote` | `body`; optional `source_ids`, `tags` |
| `hypothesis` | `Hypothesis` | `statement`, `falsification`, at least one entry in `predictions`, `evidence_status` from the lab vocabulary (Speculative ... Peer-reviewed). Any status above `Hypothesis` requires `evidence` references |
| `experiment-proposal` | `ExperimentProposal` | `hypothesis_id`, `question`, `method`, `baselines`, `metrics`, `seeds` (count >= 1), `splits`, `falsification`, `compute_estimate`, `deliverables` |
| `review-finding` | `ReviewFinding` | `claim_id`, `verdict` in `CONFIRMED` / `REFUTED` / `UNCLEAR`, `rationale`; `CONFIRMED` and `REFUTED` require `evidence`; `independent: true` only if the reviewer formed the verdict before reading other reviews |
| `handoff` | `Handoff` | `from_agent` != `to_agent`, `summary`, at least one `artifact_refs` entry, `open_questions`, optional `issue` and `branch` |

Unknown fields, unknown kinds, a wrong schema tag, or a file whose name or date folder does
not match its content all fail validation.

```python
from lab.artifacts import Handoff, write

write(Handoff(id="q001-shift-sweep", author="claude", title="Shift sweep done; review needed",
              from_agent="claude", to_agent="chatgpt",
              summary="Ran EXP-004 over 6 shift levels x 5 seeds.",
              artifact_refs=["experiments/runs/2026-12-17/EXP-004-0123456789abcdef.json"],
              open_questions=["Does the break point move with the logit multiplier?"],
              issue="#14", branch="research/q001-shift-sweep"))
```

## Handoff protocol between ChatGPT and Claude Code

The ChatGPT research agent runs twice daily at 08:00 and 20:00 Addis Ababa time (05:00 and
17:00 UTC). Claude Code sessions run on demand. Neither may assume the other did anything
it cannot see in the repository.

1. **Start of session.** `git fetch`, read open issues and PRs, and run
   `python -m lab exchange list --kind handoff` to find handoffs addressed to you.
2. **Claim.** Before working on an investigation, assign yourself on its GitHub issue and add
   the label `agent:chatgpt` or `agent:claude`. An issue carrying the other agent's label is
   theirs; leave a comment or a `ResearchNote` rather than editing their branch. A claim with
   no commits for 72 hours may be released by commenting on the issue.
3. **Branch.** Work on `research/<topic>` (for example `research/q001-shift-sweep`).
   Infrastructure work uses `infra/<topic>`.
4. **Record.** Run experiments through `registry.run(...)`. Write `Hypothesis` records before
   running, `ReviewFinding` records for reviews, and notes for anything the other agent
   needs to know.
5. **Hand off.** End every session that leaves work for someone else with a `Handoff`
   record naming the issue, branch, artifacts and open questions.
6. **Pull request.** Open a PR to `main`. `main` is protected: a PR and a passing `test`
   check are required for non-admins. Do not merge your own unreviewed scientific claims.
7. **Verify, don't trust.** Treat the other agent's records as claims. Re-run
   `python -m lab verify` and the cited commands before building on them.
