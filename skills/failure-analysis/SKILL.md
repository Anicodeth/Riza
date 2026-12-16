---
name: failure-analysis
description: Explain observed failures (crashed runs, wrong predictions, refuted hypotheses) by categorizing them, searching for counterexamples and testing candidate causes with new controlled runs instead of post-hoc stories.
version: 1.0.0
---
# Failure Analysis

## Objective
Explain observed failures in a way that produces testable next steps. Failures include crashed or diverged runs, systematic prediction errors, results outside predicted ranges and refuted hypotheses. A good analysis turns "it did not work" into a categorized set of causes, each with a discriminating experiment.

## Inputs
- Registry records with status `failed` or `partial`, and their `failures` entries.
- Raw per-example or per-seed outputs and experiment logs.
- The original hypothesis and falsification criterion.

## Outputs
- A categorized failure table (category, count or rate, example ids, candidate cause).
- Counterexamples found, each reproducible from a registered run.
- Proposed next tests as ExperimentProposal artifacts, and a ResearchNote summarizing the analysis; negative results go to `research/negative-results/`.

## Method
1. Make failures visible. Every failed run is recorded: an exception inside `registry.run` is stored with status `failed` and re-raised; non-fatal problems use `run.note_failure(...)` and yield status `partial`. Never delete or rerun-and-forget a failed run.
2. Classify with an explicit taxonomy before explaining:
   - infrastructure: OOM, timeout, dependency or hardware fault;
   - numerical: NaN/inf, overflow, divergence, ill-conditioning;
   - data: leakage, label noise, split or version mismatch, preprocessing bug;
   - implementation: deviation from the specified method, metric bug;
   - statistical: effect within noise, underpowered design;
   - scientific: the hypothesis is wrong in this regime.
3. Group errors. For prediction failures, slice by input properties (class, confidence bin, shift severity, graph degree, sequence length) and report per-slice error rates with counts.
4. Search for counterexamples deliberately: limiting cases (temperature to 0 or infinity, depth 0 or very deep, degenerate graphs), adversarial or minimal inputs, and boundaries of the claimed regime. One reproducible counterexample bounds a general claim.
5. Compare conditions. Contrast failing and succeeding runs that differ in one factor (see ablation-studies). A cause is supported only if changing it changes the failure rate in a new run.
6. Avoid post-hoc causal claims without new tests. Explanations generated after seeing the data are hypotheses; register them as such.
7. Close the loop: each confirmed cause yields a regression test (for implementation or data bugs) or a revised hypothesis (for scientific failures).

## Tools and references
- `experiments/registry.jsonl` (filter by status), registry records (`failures`, `limitations`), `lab/artifacts.py`.
- Wu et al., "Errudite: Scalable, Reproducible, and Testable Error Analysis", ACL 2019.
- Ribeiro et al., "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList", ACL 2020.

## Example
In EXP-001 (R-001, guo2017) the falsification criterion includes "improves IID while harming shifted NLL". If shifted NLL worsens for some seeds, slice the shifted test set by confidence bin: under the 0.45 shift factor, true logits are less informative, so a temperature fitted on IID validation can still be too small. Counterexample search sweeps shift_factor in [0.1, 1.0] to locate where scaling stops helping, registers each sweep point, and proposes Q-001-style shift-aware calibration as the next experiment.

## Evaluation criteria
- 100% of failed or partial runs in the analyzed period appear in the failure table with a category; 0 failed runs missing from the registry.
- Each candidate cause labeled "supported" cites at least 1 new registered run that changed only that factor.
- At least 1 regression test or revised hypothesis per confirmed cause.
- Per-slice error rates reported with counts (n) for every slice.

## Known failure modes
- Narrative explanations with no discriminating test.
- Survivorship: analyzing only completed runs because failed ones were not recorded.
- Slicing until something looks significant (forking paths) without multiple-comparison control.
- Misclassifying a scientific failure as an implementation bug, or the reverse.
- Missing or unverifiable evidence; mark blockers instead of filling gaps.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added failure taxonomy, registry-recorded failed runs, counterexample search and measurable criteria.
