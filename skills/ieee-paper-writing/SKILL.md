---
name: ieee-paper-writing
description: Prepare an IEEE-style LaTeX manuscript (IEEEtran) from actual registered results, verified citations and stated limitations, including a reproducibility appendix and clean BibTeX.
version: 1.0.0
---
# IEEE Paper Writing

## Objective
Prepare a publication-quality draft that reports only what the lab actually did and found, distinguishes reviewed sources from lab evidence, and lets a reader reproduce every number from the repository.

## Inputs
- Actual results: registry records (sha256 values) and their raw metrics.
- Verified citations from `knowledge-base/papers.json` (status labels: Peer-reviewed, Preprint, Technical report, Publisher correction, Unverified metadata).
- Methods, limitations, negative results and the evidence status of each claim.

## Outputs
- A LaTeX manuscript using `\documentclass[conference]{IEEEtran}` (or `journal`), plus a `.bib` file.
- A reproducibility appendix mapping each table and figure to commands and registry sha256 values.
- A disclosure of AI involvement and of the evidence status of every claim.

## Method
1. Structure the manuscript in IEEE order: Abstract; Index Terms; I. Introduction (problem, contribution list stated as testable claims); II. Related Work; III. Problem Formulation; IV. Theoretical Foundation (if any; label conjectures as such); V. Method; VI. Experimental Protocol (data versions, splits, baselines, seeds, metrics with definitions, budgets); VII. Results (with uncertainty); VIII. Ablations; IX. Discussion; X. Limitations; XI. Future Work; References; Appendix A: Reproducibility.
2. Every number in the text, tables and figures traces to a registry record. Keep a table in the appendix: claim or table id, command, registry sha256, commit.
3. Distinguish source evidence from lab evidence. Cite the original paper for prior results; label our mechanism probes as such (EXP-001 and EXP-002 are mechanism probes, not benchmark replications).
4. Report uncertainty in every quantitative comparison (mean plus or minus sd or 95% CI with n seeds); state what the uncertainty covers (seed variance, test-set sampling).
5. BibTeX hygiene:
   - one key per work, matching the lab source id where one exists (e.g. `guo2017`);
   - correct entry types (`@inproceedings` for conference papers with `booktitle`, `@article` with `journal`, `@misc` or `@article` with `eprint` and `archivePrefix = {arXiv}` for preprints);
   - DOIs only when verified on the publisher page; never invent DOIs, pages or volumes;
   - protect capitalization with braces (`{GNN}`, `{T}ransformers`);
   - cite the published version when one exists, and note corrections.
6. Write the reproducibility appendix: environment (Python, platform, package versions from the registry record), dataset names, versions and sha256, exact commands (`python -m lab run`, `python -m lab verify`), hardware and wall time.
7. Limitations section states what the evidence cannot establish. Negative results are reported, not dropped.
8. Disclose AI involvement. Internal AI review is not peer review; do not claim acceptance, submission or external review without records.

## Tools and references
- IEEEtran class and `IEEEtran.bst` (IEEE Author Center templates); `bibtex` or `biber` builds in a clean environment.
- `papers/` for manuscript templates, `knowledge-base/papers.json` for verified metadata, `lab/registry.py` records for numbers.
- Skills: citation-verification, research-visualization, statistical-analysis.

## Example
A short paper on R-001 (temperature scaling under shift, guo2017): Section VI states that validation (n=1200) and test (n=2400) sets are synthetic with logit multiplier 2.5 and shift factor 0.45, 5 seeds; Section VII reports IID NLL before and after scaling as mean plus or minus sd from the EXP-001 registry record; Section X states that no trained network or real dataset was used; Appendix A lists `python -m lab run` and the record's sha256.

## Evaluation criteria
- 100% of numbers in tables and figures map to a registry sha256 listed in the appendix.
- 0 BibTeX entries with unverified DOIs; every entry's publication status matches `knowledge-base/papers.json`.
- Every quantitative comparison reports uncertainty and n; 0 bare point estimates for comparative claims.
- The LaTeX builds without errors or undefined references in a clean environment (`latexmk -pdf` exit code 0).
- Limitations section present and non-empty; AI involvement disclosed.

## Known failure modes
- Fabricated authors, results, DOIs, venues or acceptance status.
- Mechanism probes described as reproductions of the original benchmark.
- Numbers copied from an earlier draft instead of the current registry record.
- Preprints cited as peer-reviewed; superseded versions cited when a correction exists.
- Overclaiming novelty without a related-work search.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added IEEEtran section structure, reproducibility appendix tied to registry sha256, BibTeX hygiene rules and measurable criteria.
