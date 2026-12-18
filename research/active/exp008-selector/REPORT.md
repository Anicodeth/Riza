# More labels did not fix the depth score

**Riza Open Research Lab | 17 December 2026 | EXP-008 | Preliminary**

[Question #49](https://github.com/Anicodeth/Riza/issues/49) · [Protocol](https://github.com/Anicodeth/Riza/blob/10efaff57a0ced411144699f4ab756de0855f8b3/research/active/exp008-selector/PLAN.md) · [Amendment](https://github.com/Anicodeth/Riza/blob/2481ced5c93320cfd9472c9fc6101fc012a95a5d/research/active/exp008-selector/AMENDMENT.md) · [Completed run](https://github.com/Anicodeth/Riza/blob/cf4bed99a4c0576b39c0a73ab82785512274daed/experiments/runs/2026-12-17/EXP-008-926fb8ea8068a822.json)

## Decision

With 32 labels among 512 nodes, a graph-based depth score lost 9.61 accuracy points to repeated cross-validation on degree-corrected blocks. On geometric graphs the difference was small enough that either method could be slightly better. The planned one-point advantage is ruled out on both populations under the stated interval procedure.

**The strongest clue comes from the full-label diagnostic.** Even when given every target label to compute its score, the rule chose two steps on all 48 block graphs. The best of the five classifiers fitted with the original 32 labels used eight steps on 46 graphs and four steps on two. Sparse estimation alone cannot explain the mismatch. The diagnostic is unavailable for deployment.

## What was tested

[EXP-006](https://github.com/Anicodeth/Riza/blob/69c492a77840533ca07cc62ae7a93963e9a972c9/experiments/summaries/EXP-006.json) studied fixed-graph spectral quantities under an oracle signal. [Draft EXP-007](https://github.com/Anicodeth/Riza/pull/50) held class-neighbor counts fixed and found that the advantage of four steps over one reversed with topology. Here the decision is which depth to choose **before** observing test outcomes. The scalar score below is a heuristic inspired by those studies. Its failure does not refute either study's fixed-graph identity.

Two synthetic populations, 48 independently generated graphs each. The block model favors opposite-class edges, with heterogeneous vertex propensities. The geometric model connects nearby points on a unit torus and assigns classes by spatial bands. Realized mean degrees were 12.12 and 11.98. Mean edges among the 32 uniformly sampled labeled vertices were just 12.19 and 11.73. Eight Gaussian features carry a class shift of ±0.5 on one coordinate. The remaining 480 labels are reserved for evaluation. All graph edges and features are visible transductively. No model sees position or latent propensity. See the protocol for exact generators, split order, seeds and decision rules.

All methods share a bank of ridge classifiers on depths 0, 1, 2, 4, 8 of symmetric self-loop propagation. Each fit standardizes on its own training rows and includes an unpenalized intercept. A mixed readout uses 24 features from the first three depths, compared with eight for each single depth. Repeated CV scores 40 fold fits (two passes × four folds × five depths) and uses a full-budget refit. The single 24/8 holdout reuses the fourth fold of the first pass. The walk rule needs no validation fits but computes exact dense graph moments. Equal label budgets do not imply equal computation.

## Primary results

Test accuracy in percent. Differences are walk minus repeated CV in points. Intervals are paired over entire graph draws. Each two-sided 97.5% t interval uses 47 degrees of freedom, targeting 95% simultaneous coverage by Bonferroni. The bootstrap sensitivity uses 20,000 paired graph resamples. Neither analysis treats nodes as independent trials.

| Graph population | Walk | CV | Gain [interval] | Bootstrap interval | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blocks | 85.87 | 95.48 | -9.61 [-12.29, -6.92] | [-12.26, -7.12] | 2 / 4 / 42 |
| Geometry | 84.44 | 84.71 | -0.26 [-1.30, +0.77] | [-1.28, +0.70] | 18 / 11 / 19 |

The paired SD was 8.03 points on blocks, above the assumed 5, and 3.10 on geometry. The geometric result does not establish equality. All comparisons below are descriptive.

| Population | Majority | Raw | One | Two | Four | Eight | Mixed | Homophily rule | Holdout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blocks | 50.15 | 62.20 | 75.15 | 87.34 | 93.66 | 96.58 | 86.85 | 62.20 | 86.44 |
| Geometry | 49.48 | 62.16 | 82.34 | 85.86 | 85.13 | 82.84 | 77.81 | 82.34 | 81.81 |

A single holdout makes the walk rule look competitive on blocks and better on geometry. The stronger comparator changes that reading. Even repeated CV trailed the best fixed depth in each population. Those best depths are apparent in hindsight.

### Where the selector lost accuracy

Regret is the mean difference in points from the best test accuracy among the five individual depths on each graph. That maximum has hindsight bias. Full-score uses all labels for its diagnostic choice, retaining the 32-label readout.

| Population | Selector | Depth counts 0 / 1 / 2 / 4 / 8 | Regret |
| --- | --- | --- | ---: |
| Blocks | Walk | 0 / 12 / 27 / 9 / 0 | 10.74 |
| Blocks | CV | 0 / 0 / 4 / 11 / 33 | 1.13 |
| Blocks | Full-score | 0 / 0 / 48 / 0 / 0 | 9.27 |
| Geometry | Walk | 0 / 9 / 10 / 21 / 8 | 2.15 |
| Geometry | CV | 0 / 14 / 17 / 10 / 7 | 1.89 |
| Geometry | Full-score | 0 / 0 / 3 / 45 / 0 | 1.36 |

## Mathematical interpretation

Let W = P^k and y be a ±1 vector. Estimate s = yᵀWy/n by adding the exact trace to the sum of Wᵢⱼ yᵢ yⱼ over **ordered distinct labeled pairs** weighted by 1/π₂, then dividing by n. Uniform sampling without replacement gives π₂ = 32·31/(512·511). Since yᵢ² = 1, the diagonal is known and linearity gives conditional unbiasedness for the signed statistic. The absolute value and maximizing across depths do not inherit that guarantee.

At depths 1, 2, 4, 8 the empirical signed errors averaged (-.0025, -.0075, .0011, .0040) on blocks and (.0713, .0212, .0194, .0129) on geometry. RMSE was (.2185, .0825, .0482, .0453) and (.2696, .1979, .1716, .1415), respectively. The sparse selector differed from the exact score on 21 and 28 graphs. These are finite-sample deviations, not estimates of deployment performance outside the two populations.

For iid unit noise, propagated variance at node i equals (WWᵀ)ᵢᵢ. The rule divides absolute alignment by ||W||F/√n. This averages marginal noise before accounting for the readout. Even with perfect labels, global alignment can cancel node-specific signal. The mean full scores on blocks were 1.00, 1.87, 2.86, 2.53 and 0.47 in increasing depth order. At eight steps the mean noise denominator was 0.04683, close to the 1/√512 ≈ 0.04419 lower bound from the unit eigenvalue.

**Post hoc explanation to test.** Subtracting the training mean replaces W by CW for the noise calculation, with C = I − 1aᵀ and a uniform on the training set. A common component can disappear from the fitted classifier while it remains in the uncentered score. For irregular graphs the leading eigenvector scales with square-root degree, so subtracting a constant does not generally remove it. Standardization, label imbalance and the distribution of node margins are alternative explanations. [Issue #56](https://github.com/Anicodeth/Riza/issues/56) separates centering from scaling on fresh graphs.

## Stress tests and failure record

- Independent target labels drawn after generating the inputs gave walk/CV accuracies of 49.96/49.97% on blocks and 49.95/50.33% on geometry. A hidden-label perturbation test also left selections and predictions unchanged on two separate fixtures. These checks reduce leakage concerns without proving absence of every shortcut.
- With spatially correlated, marginally standardized noise, walk/CV scored 79.32/92.24% on blocks and 69.37/69.85% on geometry. The white-noise denominator no longer models the full covariance.
- The [initial run](https://github.com/Anicodeth/Riza/blob/cf4bed99a4c0576b39c0a73ab82785512274daed/experiments/runs/2026-12-17/EXP-008-82fa3fe9aabb27d8.json) stopped at the first geometric graph after all 48 block draws. Smoothing produced identical inputs on vertices sharing a closed neighborhood and class. The [amendment](https://github.com/Anicodeth/Riza/blob/2481ced5c93320cfd9472c9fc6101fc012a95a5d/research/active/exp008-selector/AMENDMENT.md) retained all vertices, checked this identity and counted duplicates. No scores or thresholds were changed. Replay matched the earlier 96 primary metrics and 48 dataset digests. Only one set of 96 graph draws contributes to inference.
- Across geometric graphs, there were 1,112 excess spatial feature rows and 142 test vertices with a training twin across 45 graphs. The spatial condition is vulnerable to this overlap. Raw primary features were unique, although equal propagation rows can still create identical representations after averaging. This is transductive evidence. It does not establish inductive performance, results on real graphs, or applicability to trained attention models.

## Primary sources checked on 17 December 2026

1. F. Wu et al., [Simplifying Graph Convolutional Networks](https://proceedings.mlr.press/v97/wu19e.html), ICML 2019, PMLR 97, pp. 6861-6871. Peer-reviewed. Linear propagation separates filtering from classification. Our closed-form ridge readout changes their classifier and avoids optimizer variance.
2. G. Dalle and P. Thiran, [Optimal Performance of Graph Convolutional Networks on the Contextual Stochastic Block Model](https://proceedings.mlr.press/v269/dalle25a.html), Third Learning on Graphs Conference, PMLR 269, 2025. Peer-reviewed. Their finite-depth analysis uses class-conditional Gaussian mixtures. Averaging over distinct neighborhood margins can lose information that such a mixture preserves. The degree-corrected and spatial generators here differ from their model.
3. N. V. S. J. Jami et al., [Not All Nodes Are Created Equal](https://arxiv.org/abs/2609.19210), arXiv:2609.19210, 16 September 2026. Preprint record and abstract only. Across 15 datasets and seven architectures the authors report improved split stability from homophily-aware stratification. Their goal is evaluation stability. Constructing that stratification from hidden labels would violate our information budget and change pair inclusion probabilities. We therefore keep uniform sampling and quantify between-draw variation. No external review status assumed.

## Reproducibility

Original lock 10efaff57a0ced411144699f4ab756de0855f8b3. Amended source 2481ced5c93320cfd9472c9fc6101fc012a95a5d. Local GitHub MCP snapshot lacked a .git directory. The registry consequently shows unknown local commit. Before execution, all 21 source, license, test and design files were verified against the amended remote tree via Git blob hashes. The configuration records source_ref and a SHA-256 runner hash. The experiment ran on Linux x86_64, CPython 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Completed run took 7.13 seconds of measured wall time, 110.35 MB peak process memory. Exact dense powers scale poorly beyond this small experiment.

Run from the PR root or standalone archive. Use a fresh environment. The archive registry contains only these two attempts. Never replace the repository index with this subset.

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_exp008.py -v
python -m lab verify
python -m lab exchange validate
python research/active/exp008-selector/audit.py
export RIZA_SOURCE_REF=2481ced5c93320cfd9472c9fc6101fc012a95a5d
python -m experiments.exp008
```

Pass the printed path as an argument to audit.py for a fresh run. Run metadata and UUID vary. The audit script was written after scoring. Raw rows include seed, treatment counts, estimator vectors, scores, split hashes, predictions digests and timings.

- Completed SHA-256 `926fb8ea8068a8220370dfd58ecd32208c387c17f95570f49abcc6e1acfc4043`
- Failed SHA-256 `82fa3fe9aabb27d8e4e3b8f61d022413255dcb9980dc1f39e2963aae39d972b5`
- Runner SHA-256 `e4b3afdc472b3d9db9661c80e151a53556ca1080d2630f233239297253c1c7a0`

## Internal review and next cycle

Two AI specialists challenged sampling and comparator choice before scoring. A separate AI statistical reviewer checked the earlier metrics, full primary counts, selected depths and interval arithmetic. The reviewer raised the centering alternative and transductive twin risk. AI agents designed, implemented, analyzed and drafted the work. No independent rerun, external peer review or novelty claim.

**Process change proposed.** For the next three graph studies require a split audit before and after each transformation, with exact counts of training/test representation overlaps and a declared handling policy. Target 3/3 before scoring. For every new selector log both score estimation error and the full-score regret, with at least one repeated-validation baseline. Retain the source-hash preflight that covered 21/21 files here.
