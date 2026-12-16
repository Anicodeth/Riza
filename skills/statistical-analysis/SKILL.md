---
name: statistical-analysis
description: Quantify effects and uncertainty from raw per-seed results using paired comparisons, bootstrap confidence intervals, multiple-comparison correction and an explicit separation of seed variance from test-set sampling variance.
version: 1.0.0
---
# Statistical Analysis

## Objective
Report effect sizes with honest intervals computed on the correct independent units, so that
claims about improvements survive re-running with new seeds and new test samples.

## Inputs
- Raw per-seed (and where available per-example) observations from registry records
  (`experiments/runs/<date>/*.json`, metrics logged via `run.log_metric(name, value, seed=..., split=...)`).
- The preregistered analysis plan and decision rule from `experimental-design`.

## Outputs
- Per-seed values, the paired effect per seed, its mean, a confidence interval with the method
  named, an effect size, and the multiplicity-adjusted decision for every tested comparison.
- A variance decomposition (seed vs test-set sampling) when per-example data exist.
- Uncertainty fields stored in the registry record and the stated limitations.

## Method
1. Choose independent units. The seed (one full training or simulation run) is the unit for
   between-method comparisons; examples within one test set are not independent replicates of the
   training process. Report seed-level values, not only means.
2. Pair where the design pairs: when both arms share the seed and the test set, analyze the per-seed
   difference d_i = metric(B, seed i) - metric(A, seed i). Paired analysis removes shared
   seed and data variance.
3. Bootstrap confidence intervals: resample units with replacement B >= 10000 times (state B and the
   RNG seed). Percentile interval: the 2.5 and 97.5 percentiles of the bootstrap means. BCa interval:
   corrects percentile endpoints for bias (z0 from the share of bootstrap means below the observed
   mean) and acceleration (a from jackknife skewness); prefer BCa when the statistic is skewed.
   With n = 5 seeds the bootstrap distribution has at most 126 distinct means and intervals are
   too narrow; report a t-interval as well and state the small-n caveat.
4. Seed variance vs test-set variance: seed variance reflects training or initialization randomness;
   test-set variance reflects finite evaluation sample size. Decompose with a two-level design:
   for each seed, bootstrap examples within its test set to estimate within-seed sampling variance
   s_w^2; the variance of seed means s_b^2 then estimates sigma_seed^2 + sigma_test^2 / m (m test
   examples), so sigma_seed^2 is approximately s_b^2 - mean(s_w^2). A nested bootstrap (resample
   seeds, then examples within seed) gives an interval covering both sources.
5. Effect sizes: report the raw paired difference in metric units first; add a standardized effect
   (mean(d) / sd(d), paired Cohen's d_z) only as a secondary summary.
6. Multiple comparisons: when testing m hypotheses (metrics x datasets x shift levels), control
   family-wise error with Holm-Bonferroni (sort p-values ascending, reject while p_(k) <=
   alpha / (m - k + 1)) for confirmatory claims, or the false discovery rate with Benjamini-Hochberg
   (largest k with p_(k) <= k alpha / m) for exploratory screens. State the family.
7. Power: with n = 5 seeds a paired t-test at alpha = 0.05 has roughly 80% power only for
   standardized effects d_z of about 2 or larger (two-sided, df = 4, critical t = 2.776); a null result at n = 5 is inconclusive, not evidence
   of no effect. Use pilot sd(d) to choose n for the next experiment.
8. No significance claims from underspecified or dependent samples. Report all comparisons run,
   not only significant ones.

## Tools and references
- Python `statistics` and `random` (stdlib) for bootstrap; SciPy `stats.bootstrap` (supports BCa) in
  research environments.
- Efron and Tibshirani, An Introduction to the Bootstrap (1993); Holm, Scand. J. Statist. 6 (1979);
  Benjamini and Hochberg, JRSS-B 57 (1995); Bouthillier et al., Accounting for variance in machine
  learning benchmarks, MLSys (2021).

## Example
EXP-001: for each of seeds 11, 23, 37, 53, 71 compute d_i = NLL_scaled - NLL_baseline on the i.i.d.
test set (shared seed and data, so paired). Report the 5 values, mean(d), a 95% BCa interval with
B = 10000 resamples and a t-interval, and note the n = 5 caveat. Repeat for the shifted test set.
The two tests (i.i.d. and shift) form a family of 2 under Holm. Because each test set has 2400
examples per seed, bootstrap examples within each seed to estimate how much of the spread of seed
means is evaluation noise rather than seed-to-seed variation.

## Evaluation criteria
- 100% of reported comparisons include per-seed values, the interval method and the resample count.
- 100% of comparisons in a family of size m > 1 report the correction method and adjusted decision.
- 0 claims of "no effect" from analyses whose minimum detectable effect is not stated.
- Intervals recomputed by an independent script from registry records match reported values to
  within 1e-6 (deterministic RNG seed) or within Monte Carlo error.
- Variance decomposition reported whenever per-example predictions are stored.

## Known failure modes
- Treating test examples as independent replicates of the training process (pseudo-replication).
- Unpaired tests on paired designs, losing power and misstating uncertainty.
- Reporting only the best seed or the mean without spread.
- Testing many metrics and reporting only those with small p-values.
- Percentile bootstrap at n = 5 presented as a reliable 95% interval.
- Missing or unverifiable evidence, unrecorded methodological changes and overclaiming. Mark
  blockers instead of filling gaps.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added paired bootstrap (percentile and
  BCa), Holm-Bonferroni and Benjamini-Hochberg, seed vs test-set variance decomposition, effect
  sizes and small-n power caveats.
