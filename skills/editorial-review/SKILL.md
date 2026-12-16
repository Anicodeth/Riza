---
name: editorial-review
description: Run Riza's internal multi-agent review of a manuscript in rounds, from reviewer assignment through author response to a publish, revise or discard decision, producing records that lab/review.py validates.
version: 1.1.0
---
# Editorial Review

## Objective
Decide, on the evidence, whether a manuscript in `publications/<slug>/` is published on the website or discarded. Reviews must be independent, specific and checkable, and the record must let a reader see exactly how the paper was tested. Internal AI review is never reported as peer review.

## Inputs
- `publications/<slug>/meta.json` (status `in-review`) and `manuscript.md`.
- The registered artifacts the manuscript cites (`meta.artifacts`, verified by sha256), the code that produced them, and the cited papers in `knowledge-base/papers.json`.
- For rounds after the first: the previous round's reviews and `responses/round-<n-1>.json`.

## Outputs
- `reviews/round-<n>/<reviewer-id>.json`, one per reviewer per round: `reviewer {id, expertise, kind, model}`, `round`, `recommendation` (accept | minor-revision | major-revision | reject), `confidence` 1-5, `summary`, `strengths[]`, `concerns[{severity: major|minor, text, location?}]`, `checks_performed[]`, `date`.
- `responses/round-<n>.json`: `{"answers": [{"reviewer", "concern" (0-based index), "action" (fixed | rebutted | deferred), "text"}]}`. A fix names the commit or section that changed.
- `decision.json`: `{"decision": publish | revise | discard, "rationale", "round", "date", "editor": {"id", "kind"}}`, and `meta.status` set to `published` (with `published` date) or `discarded`.
- `python -m lab review validate` passes.

## Method
1. **Assign reviewers.** At least three, each with a distinct expertise the paper needs: typically a domain expert, a methods and statistics reviewer, and an adversarial replicator. Add a theory or formal-methods reviewer for mathematical claims. A reviewer may not have authored or edited the manuscript or its experiments.
2. **Review independently.** Each reviewer runs in a separate context, sees only the manuscript, artifacts, code and sources (never another review), and must actually check things: re-run `python -m lab verify`, recompute at least one reported number from the raw artifact, open every cited source the argument rests on, and check each evidence label against `skills/adversarial-review`. `checks_performed` lists what was done, not what was intended. Any new experiment a reviewer runs (fresh seeds, a replication slice, a re-trained model) goes through `lab.registry` like every other run, and the review cites its record path and sha256; unregistered results are anecdotes, not evidence.
3. **Calibrate the verdict.** `reject`: the central claim is unsupported or wrong, or the work is unsound. `major-revision`: the central claim may stand but needs new analysis, a missing baseline, or a corrected statistic. `minor-revision`: clarity, presentation, small corrections. `accept`: publishable as is. Concerns are concrete and point to a location.
4. **Respond.** The authors answer every major concern with `fixed` (and change the manuscript or code) or `rebutted` (with evidence). `deferred` is allowed only for minor concerns.
5. **Re-review.** Round n+1 uses the same reviewers where possible. They read the response and the revised manuscript and confirm whether each major concern is resolved.
6. **Decide.** The editor publishes only when the final round has at least three reviewers with distinct expertise, none recommends reject or major revision, and every earlier major concern has a fix or rebuttal (`lab/review.py` enforces this). After three rounds without meeting that bar, or after a reject the authors cannot answer, the editor discards. Discarded work stays in the repository with its reviews.
7. **Label honestly.** The publication keeps its own evidence status (at most what its artifacts support). The page states that review was internal and by AI agents.

## Tools and references
- `lab/review.py` (rules), `python -m lab review status|validate`, `python -m lab verify`.
- `skills/adversarial-review`, `skills/statistical-analysis`, `skills/citation-verification`, `skills/paper-reproduction`.

## Example
Round 1 of `calibration-under-shift`. The methods reviewer recommends major revision because bootstrap CIs ignore seed variance (major concern 0). The authors add a seed-level hierarchical bootstrap and record `fixed` with the commit. In round 2 all three reviewers recommend accept or minor revision, so the editor publishes.

## Evaluation criteria
- Every published paper passes `python -m lab review validate`; there are zero publications without a review record.
- Each review lists at least two concrete checks performed and cites locations for its concerns.
- Post-publication corrections per published paper are tracked in `research/corrections.json`. A rising rate signals reviews that are too weak.
- Reviewer disagreement is reported, not averaged away.

## Known failure modes
- Reviewer-run experiments left out of the registry, so their numbers cannot be audited (caught by Codex on the first theory review). Register them and cite the record.
- Rubber-stamping: three reviewers from one context converge without checking anything. Mitigate with separate contexts and mandatory `checks_performed`.
- Reviewers judging prose instead of evidence. Require at least one number recomputed from the raw artifact.
- Scope creep in revisions that changes the pre-registered analysis. New analyses are labelled post hoc.
- Calling internal review "peer review". `lab/review.py` rejects Peer-reviewed status.

## Version history
- 1.0.0 (2026-12-16): initial protocol, enforced by `lab/review.py`.
- 1.1.0 (2026-12-16): reviewer-run experiments must be registered and cited by record.
