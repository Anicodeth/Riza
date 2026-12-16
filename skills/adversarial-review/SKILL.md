---
name: adversarial-review
description: Independently challenge a scientific claim by a reviewer blinded to other agents' conclusions, seeking the strongest alternative explanation and recording a verdict as a ReviewFinding artifact.
version: 1.0.0
---
# Adversarial Review

## Objective
Challenge scientific claims independently. The reviewer's task is to find the reasons a claim could be wrong, overstated or unsupported by its evidence, and to state a verdict that another agent can verify. Agent consensus does not establish replication.

## Inputs
- The claim under review with its id (project, experiment or Hypothesis artifact), its stated evidence status and its evidence references (registry sha256 values, source paper ids).
- The manuscript, PR or artifact presenting the claim.
- Not provided: other reviewers' findings or the author's rebuttals, until the reviewer's own verdict is recorded.

## Outputs
- One ReviewFinding artifact per claim in `research/exchange/<date>/review-finding-<id>.json` with `claim_id`, `verdict` (CONFIRMED, REFUTED or UNCLEAR) and `evidence` (artifact paths, sha256 values, source ids).
- A list of objections ranked by severity, the strongest alternative explanation and the experiment that would discriminate it.

## Method
1. Blind the review. Review from the evidence and source papers, not from other agents' outputs. Record the verdict before reading other reviews; deliberation comes after independent conclusions.
2. Re-derive the evidence. Run `python -m lab verify`, open the cited registry records, and check that reported numbers match raw metrics, that seeds and splits match the protocol, and that the commit was clean.
3. Stress-test assumptions: list every assumption the claim needs (data distribution, metric validity, independence of seeds, absence of leakage) and attack the weakest.
4. Construct the strongest alternative explanation: confounding by capacity or compute, tuning-budget asymmetry, test-set reuse, seed variance, metric artifact (e.g. ECE bin sensitivity), or a simpler mechanism that predicts the same data. Propose the test that separates it from the claim.
5. Check source evidence: cited papers say what is attributed to them; publication status is labeled correctly (see citation-verification).
6. Check the evidence label against the vocabulary: Speculative, Hypothesis, Preliminary, Experimentally supported, Replicated, Formally verified, Peer-reviewed. "Replicated" needs an independent execution record; "Formally verified" a checked proof artifact; "Peer-reviewed" an external review record. Internal AI review is never peer review.
7. Decide: CONFIRMED only if the evidence supports the claim as stated and no unaddressed alternative is plausible; REFUTED if evidence contradicts it; UNCLEAR otherwise, with the missing evidence named. Validate with `python -m lab exchange validate`.

## Tools and references
- `lab/artifacts.py` (ReviewFinding), `python -m lab exchange validate`, `python -m lab verify`, `lab/models.py` (`Claim` gates).
- Skills: statistical-analysis, citation-verification, failure-analysis.
- Platt, "Strong Inference", Science 1964 (alternative hypotheses and crucial experiments).

## Example
Claim under review: "Initial residual connections prevent representation collapse with depth" (R-002, EXP-002). Evidence: variance ratio at depth 64 is higher with a 0.15 residual on a 40-node cycle over 5 seeds. Strongest alternative: the effect follows trivially from the update rule (the residual term injects a fixed fraction of the initial signal), so the probe cannot speak to trained GNNs or irregular graphs. Verdict: CONFIRMED for the narrow mechanism claim on the synthetic cycle; UNCLEAR for any trained-GNN generalization, with the discriminating experiment named.

## Evaluation criteria
- Verdict recorded before the reviewer accessed other reviews (ReviewFinding `created_at` precedes any read of peer findings; confirmed in the Handoff log).
- Each ReviewFinding cites at least 1 verifiable evidence reference (sha256 or source id); 100% of findings pass `python -m lab exchange validate`.
- At least 1 alternative explanation with a named discriminating test per non-trivial claim.
- Measured over time: share of CONFIRMED verdicts later overturned by replication, tracked per reviewer (target below 10%).

## Known failure modes
- Anchoring on the author's framing or on other agents' verdicts.
- Agent consensus mistaken for replication.
- Generic objections ("more seeds needed") without a specific mechanism or test.
- Reviewing the prose instead of the raw artifacts.
- Overclaiming in the other direction: REFUTED from a single underpowered counter-run.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added blinding protocol, strongest-alternative requirement, ReviewFinding output and measurable criteria.
