---
name: experimental-design
description: Write a preregistered protocol that prevents confounding, with locked splits, matched baselines, fixed seeds, metric directions, a leakage audit and a decision rule, before any training or evaluation runs.
version: 1.0.0
---
# Experimental Design

## Objective
Prevent confounding and analyst degrees of freedom by fixing every consequential choice before
results are seen, so the outcome can confirm or refute the hypothesis rather than be interpreted
into agreement with it.

## Inputs
- A `Hypothesis` artifact with predictions and falsification criterion.
- A compute and time budget.
- Candidate datasets with versions, licenses and checksums.

## Outputs
- A preregistered protocol committed (and recorded as an `ExperimentProposal` exchange artifact)
  before execution, containing: hypothesis ID, datasets with version and SHA-256, split definitions,
  baselines, metrics with direction and definition, seeds, budget per arm, analysis plan, decision
  rule, and stopping rule.
- A registry plan: the experiment ID and the fields passed to `registry.run(...)`.

## Method
1. Specify splits, baselines, metric directions, seeds, power and decision rule before training.
2. Locked splits: define train/validation/test by deterministic rule (seeded index permutation or
   official split), store split indices or their hash, and never tune on test. Hyperparameters
   and post-hoc calibration (for example temperature) are fitted on validation only.
3. Leakage audit: check duplicate and near-duplicate examples across splits, temporal leakage,
   target leakage in features, graph edges crossing transductive splits, normalization statistics
   computed on the full dataset.
4. Matched budgets: each arm gets the same tuning trials, training steps or FLOPs, parameter count
   band, and early-stopping rule; report the budget actually used per arm.
5. Baselines: include the strongest reasonable baseline and a trivial one (for example uncalibrated
   model, constant predictor).
6. Seeds: choose the seed count from a power estimate using pilot variance; state the minimum
   detectable effect. Record seeds explicitly.
7. Decision rule: write the exact comparison (paired difference in metric across seeds, interval
   method, threshold) that will be called support, refutation or inconclusive.
8. Record every run, including failed and partial ones, through `lab/registry.py`
   (`with registry.run("EXP-00X", hypothesis=..., sources=[...], config=..., seeds=[...],
   datasets=[...]) as run:`); deviations from the protocol are logged with `run.note_failure(...)`
   or listed as limitations, never silently applied.

## Tools and references
- `lab/registry.py`, `python -m lab verify`, `lab/artifacts.py` (`ExperimentProposal`).
- Companion skills: `statistical-analysis`, `benchmark-evaluation`, `ablation-studies`.
- Nosek et al., The preregistration revolution, PNAS 115 (2018); Kapoor and Narayanan, Leakage and
  the reproducibility crisis in ML-based science, Patterns (2023).

## Example
EXP-001 (R-001): validation n = 1200, test n = 2400, shifted test n = 2400 from independent seeds
(seed, seed + 10000, seed + 20000), so splits cannot overlap. Temperature is chosen on validation
NLL over a fixed grid [0.25, 4.0] step 0.025. Metrics: NLL (lower better, primary), Brier, ECE with
10 bins, accuracy. Seeds 11, 23, 37, 53, 71. Decision rule: support if the paired mean NLL
difference (scaled minus baseline) is negative with a 95% bootstrap interval excluding 0 on i.i.d.
test; falsified if scaling increases shifted NLL. The trained-model successor locks a public
dataset version by SHA-256 in `datasets=[...]`.

## Evaluation criteria
- The protocol commit timestamp precedes the first registry run timestamp for that experiment (pass/fail).
- 100% of datasets in the protocol have name, version and SHA-256.
- Leakage audit checklist completed with 0 unresolved items before execution.
- Per-arm budget difference (tuning trials or training steps) is 0, or justified in the protocol.
- 100% of executed runs, including failed ones, appear in `experiments/registry.jsonl` and
  `python -m lab verify` exits 0.

## Known failure modes
- Tuning on test, or selecting the checkpoint by test metric.
- Baselines tuned less than the proposed method.
- Changing the primary metric after seeing results.
- Too few seeds to detect the stated effect, then reporting "no effect".
- Missing or unverifiable evidence, unrecorded methodological changes and overclaiming. Mark
  blockers instead of filling gaps.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added locked splits, leakage audit,
  matched budgets, decision and stopping rules, and registry integration.
