---
name: hypothesis-generation
description: Turn a verified gap or contradiction into a specific, falsifiable hypothesis with a proposed mechanism, testable predictions, competing explanations and a pre-stated falsification criterion.
version: 1.0.0
---
# Hypothesis Generation

## Objective
Convert an opportunity into a claim precise enough that an experiment or proof can refute it.
A hypothesis that no feasible observation could contradict is rejected, however interesting.

## Inputs
- A limitation or contradiction with source IDs (from `research-opportunity-discovery`).
- Selected full-text papers and their stated assumptions.
- The relevant project or open problem ID (R-*, Q-*).

## Outputs
- A `Hypothesis` exchange artifact (`lab/artifacts.py`) with: statement, mechanism, predictions,
  falsification criterion, scope conditions, competing explanations, source IDs, and evidence
  status (normally Hypothesis; Speculative if no discriminating test is yet known).
- At least one `ExperimentProposal` or proof plan that operationalizes the predictions.

## Method
1. Identify the causal assumption behind the gap: which variable is claimed to drive which outcome,
   through what mechanism.
2. State the hypothesis with explicit scope: population or data distribution, model class,
   intervention, outcome metric and direction.
3. Derive at least two predictions, including one that is risky (would be surprising if the
   hypothesis were false) and one quantitative threshold.
4. Enumerate competing explanations (confounders, alternative mechanisms, measurement artifacts)
   and design a discriminating test whose outcome differs between them.
5. Write the falsification criterion before any data are seen: metric, comparison, threshold,
   number of seeds and the decision rule (see `experimental-design`).
6. Check novelty against the recorded search; reject unfalsifiable novelty claims.
7. Assign evidence status honestly; generation never produces more than Hypothesis status.

## Tools and references
- `lab/artifacts.py` (`Hypothesis`, `ExperimentProposal`), `python -m lab exchange validate`.
- `research/open-problems/` briefs and `research/active/projects.json` falsification fields.
- Platt, Strong Inference, Science 146 (1964), for multiple competing hypotheses.

## Example
Q-001 / R-001: "For binary classifiers whose logits are overconfident by a constant factor, a
temperature fitted on i.i.d. validation NLL reduces held-out NLL under label shift that weakens the
logit-label relation by up to 55%, but the improvement shrinks monotonically with shift severity."
Predictions: (a) scaled NLL < baseline NLL on i.i.d. test for 5 of 5 seeds; (b) the paired NLL
improvement at shift factor 0.45 is smaller than at 1.0. Competing explanation: improvement comes
from accuracy change rather than calibration; discriminated because temperature scaling cannot
change binary accuracy. Falsification: scaling increases mean held-out NLL under shift. This is the
criterion recorded in EXP-001.

## Evaluation criteria
- 100% of hypotheses include a falsification criterion stated with a metric, direction and threshold.
- Each hypothesis lists at least 2 predictions and at least 1 competing explanation with a
  discriminating test.
- 0 hypotheses carry an evidence status above Hypothesis at creation time.
- `python -m lab exchange validate` passes for every produced artifact (exit code 0).
- In retrospective review, at least 1 in 5 tested hypotheses is refuted or narrowed (a rate of 0
  over 10 or more tests indicates predictions are too safe).

## Known failure modes
- Unfalsifiable framing ("X can help in some settings").
- Post-hoc hypotheses fitted to already observed results and presented as predictions.
- Omitting the strongest alternative explanation.
- Scope creep: a claim tested on synthetic data stated as general.
- Missing or unverifiable evidence, unrecorded methodological changes and overclaiming. Mark
  blockers instead of filling gaps.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added mechanism, risky predictions,
  competing explanations and Hypothesis exchange artifact output.
