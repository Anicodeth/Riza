---
name: benchmark-evaluation
description: Compare methods on a locked benchmark with equal tuning and compute budgets, contamination checks and correctly measured cost, and report a full metric and cost table.
version: 1.0.0
---
# Benchmark Evaluation

## Objective
Produce a fair, reproducible comparison of methods: same data, same locked test set, same tuning effort, honestly measured cost. Flag contamination, weak controls and cherry-picking before they reach a claim.

## Inputs
- Benchmark specification: dataset name, version, sha256 of split files, metric definitions with direction (higher or lower is better).
- Candidate and baseline configurations, including the strongest published baselines at matched scale.
- Budget per method: tuning trials, accelerator or CPU hours, parameter-count bound.

## Outputs
- A metric table (mean, sd or CI over seeds, n) and a cost table (parameters, training time, inference latency p50/p95, peak memory).
- Registry records for every run, including failed and discarded configurations.
- A contamination and fairness audit in the PR description or as a ResearchNote artifact.

## Method
1. Lock the test set. Record its sha256 in `datasets=[...]` of every registry run. Evaluate the test split once per final configuration; all selection uses validation only.
2. Check contamination:
   - exact and near-duplicate overlap between train and test (hashes of normalized examples; n-gram overlap for text; feature or WL-hash comparison for graphs);
   - for pretrained models, compare benchmark release date with the training cutoff and search known corpora for test items where feasible;
   - report the overlap rate and results on the decontaminated subset.
3. Equalize budgets. Every method, baselines included, receives the same number of hyperparameter trials under the same search procedure. Report the budget; untuned baselines against tuned methods are a classic source of spurious gains.
4. Run at least 3 seeds per configuration (lab default 5: 11, 23, 37, 53, 71). Report seed variance separately from test-set sampling variance (see statistical-analysis).
5. Measure cost correctly:
   - latency: fixed batch size and input shape, at least 10 warmup iterations discarded, at least 100 timed iterations with `time.perf_counter`, device synchronized before each clock read on GPU; report p50 and p95;
   - memory: peak allocated (framework counter on GPU; `resource` or `tracemalloc` as captured by the registry on CPU), stated with its source;
   - hardware, driver and library versions (captured by the registry environment block).
6. Record every evaluated configuration in the registry, not only the best; tables state how many configurations were tried.
7. State the comparison claim with its uncertainty and the matched-budget conditions under which it holds.

## Tools and references
- `lab/registry.py` (dataset sha256, environment and resource capture), `python -m lab verify`.
- Dodge et al., "Show Your Work: Improved Reporting of Experimental Results", EMNLP 2019 (expected validation performance vs budget).
- Melis et al., "On the State of the Art of Evaluation in Neural Language Models", ICLR 2018 (tuned baselines).
- Shchur et al., "Pitfalls of Graph Neural Network Evaluation", arXiv 2018 (split sensitivity).

## Example
For R-002 (oono2020, depth and oversmoothing), a trained-GNN benchmark compares GCN, GAT and an initial-residual GCN at depths {2, 4, 8, 16, 32, 64} on a citation dataset. Each method gets 20 random-search trials on validation accuracy, parameter counts matched within 10%, 5 seeds and 10 random splits (following Shchur et al.). The table reports accuracy and Dirichlet energy per depth with sd, plus per-epoch training time and peak memory measured after warmup.

## Evaluation criteria
- Test split sha256 recorded in 100% of runs; number of test evaluations equals number of reported final configurations.
- Tuning trials per method are identical, or the difference is reported in the table.
- The contamination audit reports a numeric overlap rate (including 0) for every benchmark used.
- Latency figures state warmup count (at least 10), timed iterations (at least 100), batch size and hardware.
- The number of configurations tried is reported for every method.

## Known failure modes
- Test-set reuse for model selection (adaptive overfitting).
- Weak or untuned baselines; comparisons at mismatched parameter or compute scale.
- Cherry-picked seeds, splits or checkpoints.
- Contamination of pretrained models with benchmark items.
- Timing without warmup or synchronization; comparing latency across different hardware.
- Reporting a single split where results are known to be split-sensitive.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added contamination checks, equal tuning budgets, warmup-aware latency and memory measurement and measurable criteria.
