---
name: paper-reproduction
description: Reproduce a published quantitative result at an explicitly declared tier, with tolerance bands fixed before running and every deviation from the original recorded in a deviation table.
version: 1.0.0
---
# Paper Reproduction

## Objective
Determine whether a published result can be reproduced and, if not, why. A reproduction measures the paper; it is not a vehicle for our own improvements. Match versions, settings, splits and metrics before adapting anything, and keep every deviation explicit.

## Inputs
- The original report, identity checked with citation-verification and recorded in `knowledge-base/papers.json`.
- Original code, data and their licenses when available; otherwise the method section and appendices.
- The specific claims to reproduce: table or figure number, metric, dataset and split, reported value and reported uncertainty.

## Outputs
- Registry runs for each reproduced configuration (`registry.run("EXP-0XX", sources=[paper_id], ...)`).
- A discrepancy report: reproduction tier, pre-declared tolerance bands, deviation table and a verdict per claim.
- One ReviewFinding artifact per claim (CONFIRMED, REFUTED or UNCLEAR) whose evidence references run sha256 values.

## Method
1. Declare the tier before any code runs:
   - Tier 0, mechanism probe: a simplified setting testing whether the proposed mechanism behaves as described. EXP-001 and EXP-002 are Tier 0. Never reported as replication.
   - Tier 1, re-implementation: independent code following the paper, on the original datasets and splits.
   - Tier 2, exact-code rerun: the authors' released code and configs in a pinned environment on the original data.
   A Tier 2 success combined with a Tier 1 failure points to an undocumented implementation detail, which is itself a finding.
2. Fix tolerance bands in the ExperimentProposal before running, e.g. "test accuracy within 0.5 percentage points of the reported mean, or within 2 reported sd if larger; ECE within 1.0 pp". Bands must account for the paper's own seed variance where reported.
3. Extract the full configuration: architecture, initialization, optimizer, schedule, batch size, epochs, augmentation, preprocessing, data version, split definition, metric definition (for ECE: bin count and binning scheme), number of seeds.
4. Match first, adapt second. Adapt only when matching is impossible, and log the adaptation.
5. Run at least max(3, paper's seed count) seeds and record seed-level raw metrics.
6. Fill in the deviation table for every difference, however small:

   | Item | Paper | Ours | Reason | Expected impact |
   |------|-------|------|--------|-----------------|
   | ECE bins | 15 equal-width | 10 equal-width | lab default | ECE not directly comparable; rerun with 15 |
   | Seeds | not stated | 5 (11, 23, 37, 53, 71) | unspecified in paper | none on mean; enables sd |
   | Framework | original release | torch 2.x | availability | small numeric drift |

7. Compare against the bands and assign a verdict per claim: inside the band (CONFIRMED); outside the band with adequate power (REFUTED for this setting); underpowered or blocked by deviations (UNCLEAR).
8. Publish the discrepancy, including negative results (`research/negative-results/`). A lab claim moves to "Replicated" only with an independent replication record (`Claim(..., independent_review=True)`).

## Tools and references
- `lab/registry.py`, `python -m lab verify`, ReviewFinding records in `lab/artifacts.py`.
- Author repositories pinned by commit hash; OpenReview and proceedings pages for the camera-ready version.
- Pineau et al., "Improving Reproducibility in Machine Learning Research", JMLR 2021.
- Gundersen and Kjensmo, "State of the Art: Reproducibility in Artificial Intelligence", AAAI 2018.

## Example
R-001 targets guo2017 (Guo et al., "On Calibration of Modern Neural Networks", ICML 2017). EXP-001 is a Tier 0 probe on synthetic logits and must be labeled that way. A Tier 1 reproduction retrains a ResNet on CIFAR-100 with the paper's 45k/5k train/validation split, fits temperature by validation NLL, and compares test ECE (15 bins) with the paper's table inside declared bands. The deviation table records framework version, augmentation, any reduction in epochs and the binning scheme.

## Evaluation criteria
- Tier and tolerance bands are committed (proposal or issue timestamp) before the first registry run; 0 bands edited after results are seen.
- The deviation table has a row for every configuration difference; a reviewer auditing code against the paper finds 0 unlisted deviations.
- Seed count is at least max(3, paper's count), with seed-level values present in the registry record.
- Every reproduced claim has exactly 1 verdict referencing a run sha256; `python -m lab verify` passes.

## Known failure modes
- Calling a mechanism demo a paper-level replication.
- Moving goalposts by widening tolerance bands after seeing results.
- Silent metric mismatch (ECE binning, top-1 vs top-5, macro vs micro averaging).
- Undocumented preprocessing or dataset-version drift (re-released or deduplicated test sets).
- Treating a single-seed miss as refutation when the paper's own seed variance covers it.
- Missing or unverifiable evidence; mark blockers instead of filling gaps.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added reproduction tiers, pre-declared tolerance bands, deviation table template and ReviewFinding output.
