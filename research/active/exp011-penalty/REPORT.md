# One scalar penalty is enough, if the features start out equal

**Riza | 18 December 2026 | EXP-011 | Q-008 | Preliminary synthetic evidence**

[Issue #63](https://github.com/Anicodeth/Riza/issues/63) · [Locked protocol](https://github.com/Anicodeth/Riza/blob/c23c626de504a0665370fc4e6aeb485ca06b8b9b/research/active/exp011-penalty/PLAN.md) · Registered run `experiments/runs/2026-12-18/EXP-011-e097e8173e341864.json` · Follows [EXP-010 / #64](https://github.com/Anicodeth/Riza/pull/64)

## Decision

EXP-010 found that train-SD scaling, not centering, drove the depth reversal on degree-corrected blocks. Standardizing and then using a unit ridge penalty is the same as a raw-space penalty diag(s_j²). This study asked whether a single scalar, λ = mean_j s_j², does the same job.

**On isotropic features it does. Both locked criteria were met** on 80 new variable-degree block graphs at fixed depth four:

| Paired contrast, accuracy points (B, iso, depth 4) | Mean | SD | Ordinary 95% | Simultaneous 97.5% | Bootstrap 97.5% | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| E = scalar mean-variance − diagonal | +0.48 | 0.65 | [0.34, 0.63] | [0.32, 0.65] | [0.33, 0.65] | Equivalent (inside ±1) |
| S = scalar mean-variance − unit raw | +13.99 | 15.78 | [10.48, 17.50] | [9.96, 18.02] | [10.19, 18.06] | Supported (> +2) |

Two Bonferroni-adjusted paired t intervals over graphs (df 79) give 95% joint coverage. Bootstrap: 20,000 whole-graph resamples, seed 111. The scalar arm was slightly *better* than the diagonal one, not just equivalent.

**With unequal feature scales it is not enough** (descriptive, not a locked test). When the eight columns were rescaled by 10^linspace(−1, 1, 8) in a random order per graph, the scalar arm fell to 88.83% at depth four against 93.27% for the diagonal arm, and to 89.70% against 96.51% at depth eight. In that setting a per-feature penalty (or standardization) is needed. A scalar chosen by inner CV recovered most of the gap (93.47% at depth four).

## What the reversal is

The reversal in EXP-008/010 looks like over-shrinkage. With a unit raw penalty, propagation shrinks feature variance as depth grows, and the same λ=1 then dominates the fit. On B iso, the unit-penalty readout's effective degrees of freedom fall from 7.67 (depth 0) to 2.36, 0.31 and 0.02 at depths 2, 4 and 8. Its accuracy peaks at depth two (89.29%) and collapses to 79.77% and 56.68%. Matching λ to the feature variance keeps the degrees of freedom near 7.3 at depth four and 5.0 at depth eight, and accuracy keeps rising with depth (93.76%, 97.07%). The "best depth" was largely a property of the penalty, not of the propagation.

## Full descriptive results

Accuracy %, mean over 80 graphs, depths 0/1/2/4/8, then the 0/1/2 concatenation. std-unit matched raw-diag to at most 2.1e-12 in logits on every fit (tolerance 1e-8), so it is omitted.

| Population, features | Arm | 0 | 1 | 2 | 4 | 8 | Mixed | CV depth | D's depth |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B iso | raw-unit | 62.68 | 76.04 | 89.29 | 79.77 | 56.68 | 85.53 | 88.20 | 81.11 |
| B iso | raw-meanvar | 62.67 | 74.43 | 87.66 | 93.76 | 97.07 | 87.37 | 95.83 | 93.05 |
| B iso | raw-diag | 62.62 | 74.19 | 87.31 | 93.27 | 96.51 | 87.28 | 95.28 | 92.55 |
| B iso | cv-scalar | 62.24 | 75.84 | 89.20 | 94.92 | 96.78 | 85.87 | 95.58 | 94.17 |
| B aniso | raw-unit | 61.08 | 69.08 | 75.93 | 77.25 | 58.21 | 79.43 | 77.05 | 77.16 |
| B aniso | raw-meanvar | 58.68 | 68.84 | 80.24 | 88.83 | 89.70 | 75.29 | 89.63 | 87.78 |
| B aniso | raw-diag | 62.62 | 74.19 | 87.31 | 93.27 | 96.51 | 87.28 | 95.28 | 92.55 |
| B aniso | cv-scalar | 60.79 | 74.54 | 87.12 | 93.47 | 95.54 | 80.60 | 94.39 | 92.78 |
| R iso | raw-unit | 61.51 | 78.77 | 84.98 | 60.88 | 52.67 | 85.87 | 83.37 | 67.63 |
| R iso | raw-meanvar | 61.49 | 77.53 | 85.37 | 90.95 | 88.28 | 89.24 | 89.81 | 89.82 |
| R iso | raw-diag | 61.44 | 77.33 | 85.12 | 90.69 | 87.82 | 91.95 | 89.33 | 89.56 |
| R iso | cv-scalar | 60.81 | 78.17 | 86.27 | 91.08 | 88.08 | 89.44 | 90.04 | 90.21 |
| R aniso | raw-meanvar | 58.76 | 71.26 | 78.34 | 81.92 | 74.11 | 77.19 | 80.02 | 81.64 |
| R aniso | raw-diag | 61.44 | 77.33 | 85.12 | 90.69 | 87.82 | 91.95 | 89.33 | 89.56 |
| G iso | raw-unit | 61.60 | 83.43 | 87.53 | 87.37 | 83.89 | 80.02 | 86.59 | 87.43 |
| G iso | raw-meanvar | 61.60 | 81.99 | 85.91 | 86.02 | 83.86 | 79.37 | 84.48 | 86.10 |
| G iso | raw-diag | 61.54 | 81.64 | 85.41 | 85.49 | 83.26 | 77.14 | 83.99 | 85.57 |
| G aniso | raw-meanvar | 59.24 | 77.35 | 81.60 | 81.73 | 79.32 | 72.22 | 80.21 | 81.88 |
| G aniso | raw-diag | 61.54 | 81.64 | 85.41 | 85.49 | 83.26 | 77.14 | 83.99 | 85.57 |

"CV depth" picks the depth by repeated four-fold CV on the 32 labels. "D's depth" uses the EXP-010 full-label diagnostic D, which sees test labels and is a hindsight comparator, never a deployable rule. Full per-arm rows, including cv-scalar for R and G aniso, are in the registered run and printed by `analyze.py`.

**Constant depth versus the oracle diagnostic.** On B iso, a fixed four-step readout with the variance-matched scalar (93.76%) beat the depth D picked (93.05%), and fixed depth eight did better still (97.07%). Label-only CV depth selection reached 95.83%. Within this family the diagnostic's apparent gain over depth two is fully matched by a constant depth.

**Geometric graphs behave differently.** On G iso the unit penalty was already best (87.37% at depth four versus 86.02% scaled). Propagation shrinks variance much less there (unit-penalty degrees of freedom 3.24 at depth four against 0.31 on B), so over-shrinkage has little to correct.

**Conditioning, degrees of freedom and margins.** In the aniso condition, raw-diag Hessians reached median condition numbers of 1.8e4 at depth four and 4.7e6 for the concatenation. Logits still matched the well-conditioned standardized solve to 1e-12. Median test margins y·f at depth four on B iso: unit 0.12, scalar 0.79, diagonal 0.77. The inner-CV grid chose large c (median 64) at depth four on B iso, a stronger penalty than the variance match. In aniso it chose small c (median 0.25), which keeps the large-scale columns from swamping the fit.

## Limitations and objections

- **Synthetic, linear, transductive.** Closed-form ridge on SGC-style features with 32 labels and 512 nodes. No real graphs, no trained message passing, no other label budgets.
- **The isotropic case is favorable by construction.** Seven of the eight propagated columns are pure noise with near-equal variance, so a mean-variance scalar is close to diag(s_j²) almost by design. The aniso arm shows how quickly that breaks. Real features are rarely isotropic.
- **The equivalence band was chosen in #63, not derived.** A ±1-point margin on a 480-node test set is about five nodes.
- **S has a large spread** (SD 15.8 points). On some graphs the unit penalty is not over-shrunk at depth four; the mean effect is driven by the collapse at high depth.
- **Transductive duplicates on G.** 258 of 38,400 geometric test rows per depth (k ≥ 1) shared a representation with a training row at 12 decimals. Retained and disclosed, as in EXP-010. None elsewhere.
- **The `git.dirty` flag is true.** `analyze.py` was written, untracked, while the run was in progress. The runner, tests, plan and exchange records are byte-identical to the lock commit `c23c626` (checked with `git diff`). Runner SHA-256 is in `config.sha256`.
- **No independent review.** An AI agent designed, ran and wrote this study. No rerun on a second machine, no human or second-agent review yet.

## Reproduce

Windows 11, CPython 3.12.10, numpy 2.5.5, scipy 1.18.1. Wall time 604 s, peak memory 115 MB, no failures.

```sh
python -m pip install numpy scipy
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_exp011 -v
export RIZA_SOURCE_REF=c23c626de504a0665370fc4e6aeb485ca06b8b9b
python -m experiments.exp011
python research/active/exp011-penalty/analyze.py experiments/runs/2026-12-18/EXP-011-<hash>.json
python -m lab verify
```

Seeds: B 11100–11179, R 11200–11279, G 11300–11379. Inner-CV permutations use `default_rng(m)` with m the fold's training size; feature scales use `default_rng([seed, 7])`; diagnostic probes use `default_rng([seed, 42])`; bootstrap uses seed 111.

Raw run SHA-256 `e097e8173e341864dc10bee9fe721124b7952e2548bd00151ba1cc97c25403bd`. Runner SHA-256 `90e791353b18f6f48c6eabec67c751a4c4e116868959a6eea890247032ad8889`.

## Sources

1. F. Wu et al., [Simplifying Graph Convolutional Networks](https://proceedings.mlr.press/v97/wu19e.html), ICML 2019, PMLR 97. Peer-reviewed. The separate propagate-then-classify readout this study ablates.
2. T. Cai et al., [GraphNorm](https://proceedings.mlr.press/v139/cai21e.html), ICML 2021, PMLR 139. Peer-reviewed. Normalization as preconditioning; cited in #63 and not otherwise relied on here.

## Next

- Re-run the selector question (#49, #56) with a variance-matched or CV-chosen penalty. Under a matched penalty, deeper is better on blocks, so depth selection under the unit penalty was measuring shrinkage.
- Test one real graph with heterogeneous feature scales before generalizing the aniso result.
