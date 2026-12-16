# Evaluating skill changes

A skill change is adopted only if it measurably improves research output on a fixed task
set, judged blind, and the decision is logged so it can be reverted. Preference, length or
"reads better" is not evidence.

## 1. Fixed task set

Each skill has a frozen task set under `skills/<name>/eval/` (created with the first change
that is evaluated; not yet populated for most skills):

- 5 to 10 tasks drawn from real lab work, e.g. "verify the guo2017 and oono2020
  records in knowledge-base/papers.json", "design the protocol for Q-005",
  "review the EXP-002 claim", each with its inputs pinned by path and commit;
- for each task, a grading rubric written **before** any candidate output is seen, with
  objective checks where possible (citation fields that match the publisher page,
  preregistration fields present, planted errors detected);
- at least two tasks with planted defects (a fabricated DOI, a leaking split, a
  non-independent seed analysis), because a procedure that improves average output but
  misses defects is worse.

Task sets change only through their own reviewed PR, never in the PR that changes the skill.

## 2. Before/after runs

For a proposed change from version `A` to `B`:

1. Run every task with `A` and with `B`, same model, same settings, same inputs. Use at least
   3 independent runs per task and version, since agent output varies between runs.
2. Store outputs as exchange `ResearchNote` records or files under
   `skills/<name>/eval/runs/<date>/`, labelled only by an opaque id. Keep the id-to-version
   mapping in a separate file the graders do not open.

## 3. Blinded comparison

- At least one grader (a human, or a different model or session than the one that wrote
  `B`) scores outputs against the rubric without knowing which version produced them.
  Present pairs in randomised order.
- Score each rubric item pass/fail; report per-task pass rates and planted-defect
  detection rates for `A` and `B`.
- Decision rule, fixed before grading: adopt `B` if its mean rubric pass rate is higher by at
  least 10 percentage points **and** it detects at least as many planted defects, **or** it
  is equal on quality and at least 25% cheaper in tokens or wall time. With only 5 to 10
  tasks, treat smaller differences as no difference.

## 4. Kept-or-reverted log

Append one row per evaluated change to the table below, in the same PR as the skill change.
A reverted change keeps its row. If later evidence shows an adopted change hurt quality,
revert the SKILL.md to the previous version (bump the patch version, note it in its
Version history) and add a new row.

| Date | Skill | From -> To | Tasks x runs | Pass rate A / B | Planted defects A / B | Grader | Decision | PR |
|---|---|---|---|---|---|---|---|---|
| 2026-12-16 | all 20 skills | 0.1.0 -> 1.0.0 | not evaluated | n/a | n/a | n/a | adopted as structural baseline; restructure to the lab standard, not a quality claim | infra/registry-skills-exchange |

The 1.0.0 baseline was not evaluated against 0.1.0: the 0.1.0 files were one-line stubs
and no task sets existed. The first content change to any skill after 1.0.0 must follow
this procedure.
