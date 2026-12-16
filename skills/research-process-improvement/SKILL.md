---
name: research-process-improvement
description: Improve the lab's methods and skills through controlled before/after comparisons on a fixed task set with blinded scoring, keeping or reverting each change and logging the decision.
version: 1.0.0
---
# Research Process Improvement

## Objective
Improve institutional methods with evidence. A change to a skill, protocol or tool is adopted only if it measurably improves research quality against the previous version, and every change can be rolled back.

## Inputs
- Research journal entries (`research-journal/`), registry records with status failed or partial, ReviewFinding artifacts and PR review decisions.
- The current version of the skill or protocol under revision.
- The fixed evaluation task set and rubric defined in `skills/EVALUATION.md`.

## Outputs
- A versioned protocol or skill proposal (semver bump in the SKILL.md frontmatter and a Version history entry).
- A before/after evaluation report with blinded scores.
- A kept-or-reverted log entry as specified in `skills/EVALUATION.md`.

## Method
1. Identify the failure mode from evidence: recurring ReviewFinding objections, repeated failure categories (see failure-analysis), retrospective items in the journal. State it as a measurable deficit (e.g. "3 of the last 5 proposals lacked a falsification criterion").
2. Draft the change as a minimal diff to the skill or protocol. One change per evaluation, so the effect is attributable.
3. Design a controlled comparison against the prior protocol:
   - use the fixed task set (frozen task descriptions and inputs) so before and after are evaluated on identical inputs;
   - produce outputs with the old and new versions under the same model, budget and tools;
   - run each version on each task at least 3 times when outputs are stochastic.
4. Blind the comparison. Strip version identifiers, randomize order, and have a scorer (human or an independent agent instance without access to the diff) score both outputs against the rubric. Record scores before unblinding.
5. Decide with a rule fixed in advance, e.g. "keep if the mean rubric score improves by at least 0.5 points on a 5-point scale with no task regressing by more than 1 point". Ties revert (status quo wins).
6. Document rollback: the previous version stays in git history; the log entry names the commit to revert to.
7. Require evidence before changing the standard. Anecdotes motivate an evaluation; they do not justify adoption.

## Tools and references
- `skills/EVALUATION.md` (task set, rubric, blinding procedure, kept-or-reverted log).
- `tests/test_skills.py` (structural gate: required skills, frontmatter, sections).
- `lab/artifacts.py` ResearchNote for retrospectives; `research-journal/` retrospectives.
- Kohavi, Tang and Xu, "Trustworthy Online Controlled Experiments" (pre-registered decision rules, guarding against peeking).

## Example
Failure mode: reviews of EXP-001 and EXP-002 found mechanism probes described too close to replications. Change: add reproduction tiers and a deviation table to paper-reproduction (v0.1.0 to v1.0.0). Evaluation: 5 fixed tasks (e.g. "write a reproduction plan for guo2017 Table 1", "for oono2020 Theorem 1 experiments"), old and new skill each used 3 times per task, outputs shuffled and scored blind on "tier stated", "bands declared before running", "deviations complete". Decision rule applied; result recorded in the kept-or-reverted log.

## Evaluation criteria
- 100% of skill version bumps have a kept-or-reverted log entry with before/after scores.
- Every evaluation uses at least 5 tasks from the fixed task set and records whether scoring was blinded (target 100% blinded).
- Decision rule committed before scoring for 100% of evaluations; 0 rules edited after unblinding.
- Rollback commit identified in 100% of kept changes.

## Known failure modes
- Adopting a change because it reads better, without a comparison.
- Evaluating the new version on tasks it was written for (overfitting the task set); rotate a held-out subset.
- Unblinded scoring by the author of the change.
- Bundling several changes, making the effect unattributable.
- Unrecorded methodological changes; every protocol change goes through version history.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added fixed-task-set before/after evaluation, blinded scoring, pre-registered decision rule and kept-or-reverted log.
