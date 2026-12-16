---
name: deep-literature-review
description: Synthesize primary literature on a research question into a structured, source-linked comparison of methods, assumptions, evidence and open conflicts; use before forming any hypothesis or experiment.
version: 1.0.0
---
# Deep Literature Review

## Objective
Build a verified, structured understanding of what is known, assumed, contested and missing on a
question, grounded in full-text primary sources rather than abstracts or secondary summaries. The
review feeds opportunity discovery and hypothesis generation, so its job is to expose assumptions,
evaluation protocols and contradictions, not to accumulate titles.

## Inputs
- A research question, project ID (for example R-001, R-002) or open problem ID (Q-001..Q-020).
- Seed source IDs from `knowledge-base/papers.json`, each with its recorded publication status.
- Full-text access status for every source: full text, abstract only, or metadata only.
- Scope budget: maximum papers read in full and citation depth (backward and forward).

## Outputs
- A comparison table with one row per source: claim, method, datasets and splits, baselines,
  metrics (with definitions), key assumptions, reported uncertainty, stated limitations, access level.
- A conflict list: pairs of sources whose findings disagree, with the protocol difference that
  plausibly explains the disagreement.
- A list of candidate gaps handed to `research-opportunity-discovery`.
- A `ResearchNote` exchange artifact (`lab/artifacts.py`) under `research/exchange/<date>/`
  referencing every source ID used.
- Proposed additions to `knowledge-base/papers.json`, each first passed through `citation-verification`.

## Method
1. Fix the question and inclusion criteria before searching (venue types, years, task family).
2. Start from seed sources; trace backward to foundational work and forward to refinements,
   replications and critiques (one hop each direction minimum, two for central papers).
3. Separate abstract-only and metadata-only records from full-text reads. Never extract methods
   or numbers from an abstract-only record.
4. For each full-text paper extract: problem formulation, explicit and implicit assumptions,
   datasets with versions and splits, baselines and whether they had a matched tuning budget,
   metric definitions, number of seeds or runs, reported variance, ablations and limitations.
5. Compare methods, datasets, limitations and conflicts in a single table. Normalize metric
   definitions before comparing numbers (for example ECE bin count, top-label vs classwise
   calibration, transductive vs inductive graph splits).
6. Record each contradiction with its most likely protocol cause; do not resolve it by preference.
7. Check each consequential claim against the original paper text and record the section, table
   or figure number.
8. Flag what could not be read and why. Mark blockers instead of filling gaps.

## Tools and references
- Publisher pages, arXiv, OpenReview, ACL Anthology, PMLR, DBLP; Semantic Scholar for citation graphs.
- `knowledge-base/papers.json` and `lab/models.py` (`Paper` validation and status vocabulary).
- Companion skills: `citation-verification`, `research-opportunity-discovery`, `hypothesis-generation`.
- Kitchenham and Charters, Guidelines for performing systematic literature reviews in software
  engineering (2007), for inclusion and exclusion discipline.

## Example
R-001 (calibration under shift): start from guo2017 (temperature scaling). Trace backward to Platt
scaling and proper scoring rules; forward to studies of calibration under dataset shift. Table rows
record that guo2017 evaluates in-distribution test sets with binned ECE, while shift studies vary
corruption severity. The conflict entry notes that "temperature scaling is well calibrated" and
"calibration degrades under shift" differ in test distribution, not in method. The resulting gap
(does a validation-fitted temperature transfer when label-conditional probabilities change?) maps
to Q-001 and to the successor of EXP-001, and is recorded as a `ResearchNote`.

## Evaluation criteria
- 100% of consequential claims in the output cite a source ID plus a section, table or figure number.
- 0 methods or numeric results extracted from abstract-only or metadata-only records.
- At least 1 backward and 1 forward citation hop recorded for every seed source.
- Every comparison-table cell is filled or explicitly marked "not reported".
- At least 1 conflict listed, or an explicit "no conflict found among N sources" statement.
- An independent spot check of 5 randomly chosen extracted claims finds 0 misattributions.

## Known failure modes
- Abstract inflation: treating an abstract's framing as the paper's evidence.
- Survivorship bias toward highly cited positive results; negative results and replications omitted.
- Metric aliasing: comparing numbers computed under different definitions or splits.
- Recency bias that skips the foundational work which set the assumptions.
- Missing or unverifiable evidence, unrecorded methodological changes and overclaiming. Mark
  blockers instead of filling gaps.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; renamed from literature-review; added
  citation tracing depth, extraction schema, conflict list and ResearchNote output.
