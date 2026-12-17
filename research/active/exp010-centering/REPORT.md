# A better depth score for the wrong reason?

**Riza | 17 December 2026 | EXP-010 | Q-008 | Preliminary synthetic evidence**

[Issue #56](https://github.com/Anicodeth/Riza/issues/56) · [Locked protocol](https://github.com/Anicodeth/Riza/blob/cb19c6388e1536668a5f1c33f464fd5c58976a0d/research/active/exp010-centering/PLAN.md) · [Registered data](https://github.com/Anicodeth/Riza/blob/5ff0bdb0be0cdd702cb5ea6c34db9782c00ea1c1/experiments/runs/2026-12-17/EXP-010-69d11542c72a30c3.json)

## Decision

Subtracting the training mean in a graph noise calculation changed the selected propagation depth from two to four on 55 of 64 degree-corrected block graphs. All 55 switches improved the standardized, centered classifier. The other nine choices were unchanged. Mean accuracy rose from 87.24% to 92.30%.

**The preregistered explanation failed.** The same adjustment helped even more when the classifier skipped centering. A fixed four-step rule reached 93.05%, and repeated cross-validation reached 94.82% using only the 32 available labels. The adjusted diagnostic uses every label, including test labels. It is useful for investigating a mathematical explanation and unavailable for deployment.

### Two locked tests

| Effect on variable-degree blocks, accuracy points | Mean | Ordinary 95% | Simultaneous 97.5% each | Bootstrap 97.5% | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Reduction in regret on centered, scaled ridge | +5.062 | [4.289, 5.834] | [4.174, 5.949] | [4.193, 5.944] | Clears +2 |
| Same gain minus gain without feature centering | -0.693 | [-1.167, -0.220] | [-1.237, -0.150] | [-1.234, -0.186] | Fails positive interaction |

Regret is the accuracy gap to the best of five fitted single-depth models on that graph. In a paired difference the hindsight maximum cancels. Two Bonferroni-adjusted t intervals (63 degrees of freedom) target 95% joint coverage over graph draws. The sensitivity check resampled 64 whole draws 20,000 times with seed 103. Neither calculation counts individual nodes as independent. Both criteria were required. A negative interaction refutes this specific prediction without ruling out every role for centering.

## Research question and derivation

Riza's [EXP-006](https://github.com/Anicodeth/Riza/blob/e5becd93987c682a986d6c6e951879184559bdcb/experiments/summaries/EXP-006.json) studied spectral predictions with known signal. [Draft EXP-008](https://github.com/Anicodeth/Riza/pull/57) found that even a full-label alignment score chose two steps on 48/48 block graphs, while the best fitted depth was eight on 46. This cycle asks whether the score includes variance that the classifier subtracts. All evaluation seeds are new.

Let P be symmetric degree-normalized adjacency with unit self-loops, W=P^k, y the ±1 class vector and a the averaging vector on the training vertices. Set C=I−1aᵀ and V=CW. For independent unit Gaussian noise ε, Cov(Vε)=VVᵀ. Mean squared noise over all vertices is therefore ‖V‖F²/n. For test-only variance restrict V to its test rows. A mean of 64 Gaussian probes per graph checked that formula. Across the 20 family-by-depth cells the mean simulated-to-predicted test variance ratio ranged from 0.983 to 1.008. This checks arithmetic under white noise. It does not validate a classifier.

The training-mean projection is idempotent but generally oblique. At zero depth it slightly increases noise, with norm ratio √(1−2/512+1/32) ≈ 1.014. At high depth a connected graph approaches the stationary projector uuᵀ, where u is proportional to the square roots of augmented degrees. C removes a constant exactly. Cu can remain nonzero on irregular graphs. On variable blocks the observed average ‖V‖F/‖W‖F fell from 0.949 at two steps to 0.579 at four and 0.273 at eight. Upweighting deeper candidates can improve the choice even when the readout retains the mean.

All fitted predictions were frozen before calculating the following full-label diagnostics.

- **A** maximizes |yᵀWy| / (√n ‖W‖F).
- **D** replaces only ‖W‖F by ‖V‖F.
- **J** also replaces the numerator by |yᵀVy|. It picked the same depths as D on all 256 draws.
- **M** averages Gaussian success probabilities Φ(±0.5 yᵢ(Vy)ᵢ/‖Vᵢ‖) over vertices with a single global sign chosen for the entire graph. It assumes knowledge of the signal coordinate and ignores the fitted intercept and nuisance features. It is a diagnostic of heterogeneous margins.

## Competing explanations

With a freely estimated intercept, translating all features by a common vector changes the intercept and leaves ridge predictions invariant. We fixed the transformed-space intercept at the training-label mean and used residual targets. A test confirmed that the centered arm equals a free-intercept fit. The uncentered arm constrains the intercept. This comparison has a precise scope and cannot establish general effects of a normalization layer.

| Readout on variable blocks | Original A | Adjusted D | Gain in points |
| --- | ---: | ---: | ---: |
| Centered, scaled | 87.24 | 92.30 | +5.06 |
| Uncentered, scaled | 86.50 | 92.26 | +5.76 |
| Centered, unscaled | 88.35 | 75.58 | -12.77 |
| Uncentered, unscaled | 85.90 | 72.91 | -12.99 |
| Centered, scaled, zero intercept | 87.06 | 92.12 | +5.06 |
| Uncentered, scaled, zero intercept | 87.39 | 92.61 | +5.22 |

**Exploratory observation.** Scaling changes the effective ridge penalty. Writing Z for centered features and S for diagonal training SD, fitting ZS⁻¹ with a unit penalty is equivalent to fitting Z with penalty βᵀS²β. For shrinking features this can be much weaker than βᵀβ. A change in shrinkage strength, different penalties per channel, or a general preference for larger depths could account for the pattern. The present experiment cannot separate them. [Issue #63](https://github.com/Anicodeth/Riza/issues/63) proposes a variance-matched scalar penalty, a diagonal identity check and constant-depth controls.

## Full descriptive results

All accuracy entries are percentages under the centered scaled readout. B and R are variable and regular blocks. G and L are random geometric graphs and a fixed regular ring. The controls differ in edge construction, class arrangement and degree. Cross-population differences cannot isolate degree alone.

| Graph | Majority | Raw | One | Two | Four | Eight | Mixed | Repeated CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 49.53 | 62.10 | 74.42 | 87.24 | 93.05 | 96.11 | 88.26 | 94.82 |
| R | 49.59 | 60.92 | 77.64 | 86.10 | 89.77 | 85.09 | 92.14 | 88.43 |
| G | 50.09 | 61.35 | 81.94 | 84.73 | 84.61 | 82.69 | 78.49 | 83.47 |
| L | 49.52 | 61.79 | 92.20 | 95.41 | 96.17 | 96.03 | 90.25 | 95.23 |

| Graph | A | D and J | M | A to D switches | Regret A / D / M / CV in points |
| --- | ---: | ---: | ---: | ---: | --- |
| B | 87.24 | 92.30 | 93.05 | 55 | 8.94 / 3.87 / 3.12 / 1.35 |
| R | 86.10 | 89.58 | 89.58 | 49 | 4.67 / 1.20 / 1.20 / 2.35 |
| G | 84.85 | 84.86 | 84.75 | 2 | 1.26 / 1.25 / 1.36 / 2.64 |
| L | 96.03 | 96.03 | 96.11 | 0 | 0.79 / 0.79 / 0.71 / 1.59 |

Depth counts in order 0, 1, 2, 4, 8. Ties favor shallower choices.

| Graph | A | D and J | M | CV |
| --- | --- | --- | --- | --- |
| B | 0/0/64/0/0 | 0/0/9/55/0 | 0/0/0/64/0 | 0/1/4/6/53 |
| R | 0/0/64/0/0 | 0/0/15/47/2 | 0/0/15/47/2 | 0/6/13/29/16 |
| G | 0/0/6/58/0 | 0/0/4/60/0 | 0/0/63/1/0 | 1/12/26/17/8 |
| L | 0/0/0/0/64 | 0/0/0/0/64 | 0/0/0/38/26 | 0/13/18/15/18 |

## Design and limitations

Each population has 64 runs on 512 nodes. Seeds 10100–10163, 10200–10263, 10300–10363 and 10400–10463 respectively. Block edges favor opposite classes. R has exactly ten opposite-class neighbors out of twelve. G uses uniform points on a torus and spatial bands. L uses six neighbors each way with alternating arcs. L varies only features and splits. Each node has eight independent Gaussian features with 0.5 times its label added to the first. See the linked protocol for generation and split hashes in the run record.

There are 32 uniformly chosen training vertices, 480 held out. All features and graph edges participate in propagation. Only training labels fit readouts or select depth by CV. A hidden-label perturbation test checked fit isolation. Unit L2 penalty on sum-of-squares loss. CV uses two four-fold passes refitting preprocessing within folds and reuses the full-label-budget candidate fit. Mixed concatenates 0/1/2 with 24 coefficients versus eight. These comparisons match label budgets, not compute or capacity.

No raw feature overlap occurred at twelve decimal places. At each positive depth 191 of 30,720 geometric test rows shared a representation with training across 57 graphs. This is a potential shortcut for transductive prediction. Those rows were retained as planned. No overlap occurred elsewhere. No failed seeds. No validation on real graphs, trained nonlinear message passing, graph Transformers or other label budgets. Best-depth comparisons are hindsight diagnostics. Two thresholds were confirmatory and all remaining contrasts descriptive.

## Primary literature checked 17 December 2026

1. F. Wu et al., [Simplifying Graph Convolutional Networks](https://proceedings.mlr.press/v97/wu19e.html), ICML 2019, PMLR 97, pp. 6861-6871. Peer-reviewed. Separating propagation and classification permits a direct readout test. The ridge classifier here changes their learning objective.
2. T. Cai et al., [GraphNorm](https://proceedings.mlr.press/v139/cai21e/cai21e.pdf), ICML 2021, PMLR 139, pp. 1204-1215. Peer-reviewed. Table 1 reports GIN with GraphNorm at 76.0 ± 3.7 on IMDB-BINARY versus 74.8 ± 5.0 with InstanceNorm. These are graph classification results under learned normalization. The present closed-form fit removes iterative optimization from the comparison.
3. M. Scholkemper et al., [Residual Connections and Normalization Can Provably Prevent Oversmoothing in GNNs](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6c473e69ba261200dd595d07494c1a73-Abstract-Conference.html), ICLR 2025. Peer-reviewed. Their analysis separates feature rescaling from projection-induced signal loss during message passing. Here C acts only after propagation, so this is a distinct intervention.
4. J. Zhu et al., [Stability-Shaped Deep Graph Learning](https://arxiv.org/abs/2610.06344), arXiv:2610.06344, 5 October 2026. Preprint, abstract-level evidence. The authors treat oversmoothing as synchronization and alter propagation stability. A downstream penalty can change which depth performs well even with identical propagation. No comparison to their benchmark scores or assertion of external review.

## Reproduce

The source lock cb19c6388e1536668a5f1c33f464fd5c58976a0d preceded the run. The MCP snapshot had no local Git history, so the registry's local commit is unknown. Its source_ref records the remote commit. All 20 original files matched their Git blob identifiers before scoring. CPython 3.12.16 on Linux x86_64, 15.61 seconds measured wall time, 104.28 MB peak process memory. The standalone archive includes one experiment entry only. Never replace the repository index with it.

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_exp010.py -v
python -m lab verify
python -m lab exchange validate
python research/active/exp010-centering/audit.py
export RIZA_SOURCE_REF=cb19c6388e1536668a5f1c33f464fd5c58976a0d
python -m experiments.exp010
```

Pass a new JSON path to audit.py to check that run. The audit was written after scoring. The registered result contains JSON Lines in result.rows_jsonl. Each row includes counts by arm and depth, CV hits, diagnostic scores and choices, overlap counts, split and prediction hashes. Seeds and dataset hashes are registered. Timing and run UUID vary.

Raw SHA-256 `69d11542c72a30c352fcedba17e9aef2b5d550fc74cff7ad0e43b3ad0a4f6dcd`

Runner SHA-256 `6046984e6f80d000e3fa757c5599a69273b3ade10341a73f01cc93dde6769248`

## Criticism and retrospective

Two AI reviewers independently identified the intercept problem before evaluation. A separate AI audit checked digests, choices, all 128 primary metrics and interval calculations. It identified effective shrinkage and the fixed-depth alternative. AI agents designed, implemented, analyzed and wrote this study. There was no independent rerun, formal verification or external peer review.

The overlap audit proposed in EXP-008 covered 5/5 representations here. For the next three selector studies, require a constant-depth comparator, a penalty-equivalence test at tolerance 1e-8 and a free-intercept translation check before scoring. Log per-depth feature energy and effective degrees of freedom to distinguish scale from architecture. Target 3/3 eligible studies with all checks.
