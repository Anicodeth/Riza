# EXP-013 | Does initial reinjection preserve useful signal?

- **Open problems:** Q-006
- **Registered:** 2026-12-26
- Issue #7, R-002. Preliminary mechanism test. Follow EXP-006, #64, #65. No benchmark or publication claim.

## Decision before evaluation

Require aligned8 to beat both plain8 and shuffled8 on mean held-out accuracy by more than 2 percentage points in each family. Across 40 independent seed blocks form four two-sided paired t intervals at 98.75% each (Bonferroni family coverage at least nominal 95% under t assumptions). Support if every lower bound exceeds 2. Reject this uniform threshold if any upper bound is at most 2. Otherwise report inconclusive. A two-point margin corresponds to about four additional correct nodes per test graph. At an assumed 8 pp SD, 40 draws detect roughly 4.4 pp above the margin for one comparison at 80% power (normal approximation with t critical value). No matching pilot SD or joint power guarantee. Report observed SD and paired percentile intervals using the same 10,000 whole-block resamples across all arms and regimes, NumPy default_rng(132641).

Secondary diagnostics only. For centered test embeddings C and centered labels b report V = ||C||²_F/n, F = ||bᵀC||²/(||b||² ||C||²_F), zero F at zero energy. Count exact collapses and instances where aligned increases V over plain but strictly lowers both F and accuracy. Report within-family Spearman correlation of paired changes in V and accuracy. A reversal falsifies the deterministic proxy on that draw. A nonpositive observed correlation fails the positive association prediction descriptively. Report mean accuracy, F, median V, mean test log loss and selected epochs. Compare aligned to detached and to cheaper models descriptively. No causal mediation claim.

## Data and leakage

Paired-block-256 v1, locally generated, no imported data. Seeds 132600 through 132639. Balanced random binary node labels ±1. Independent unit Gaussian channels (16) shifted by 0.25 times label each. Independent unordered edges with within and across probabilities 12/127 and 2/128 (same) or 2/127 and 12/128 (cross). Add one self-loop and symmetrically normalize. Share uniforms, features, splits, shuffle and initialization within seed. Dataset digest in the registry covers X, y, looped adjacency, train/validation/test indices, permutation and initial weights as consecutive little-endian float64 arrays in C order. Check split disjointness and feature uniqueness. No temporal dimension or preprocessing. Near neighbors arise naturally from continuous features. This is transductive. All edges and features are visible, only 16 labels per class feed gradients, 16 select checkpoints, 96 score once. No tuning or re-selection on test.

## Models and budget

H0 = ReLU(X W0). At each layer compute ReLU(((1-a) P Hprev + a R) Wl). Binary linear logit, no biases. Eight untied layers of width 16, 2320 scalar parameters including encoder and readout. Plain a=0, aligned a=.1 with R=H0, shuffled a=.1 with R a fixed label-blind row permutation of H0, detached identical to aligned except only the direct skip contribution to encoder gradients is removed. Two plain layers and zero layers (MLP) are cheaper reference points. Balanced constant accuracy is 50%. No identity mapping, dropout or additional normalization. Compare with Chen et al. (ICML 2020) only conceptually.

All arms share He normal matrices and N(0,1/16) readout entries, full-batch Adam 80 steps (0.01, betas .9/.999, epsilon 1e-8), mean binary logistic loss plus .00025 times squared weight norm including readout. Every five steps minimize validation log loss, earliest tie. One CPU process, 900 seconds. Fail on nonfinite validation or incomplete blocks and retain the registry failure. No seed substitution.

Run with Python, NumPy and SciPy as recorded by lab.registry. Set OPENBLAS_NUM_THREADS=1, RIZA_SOURCE_REF to protocol commit and run python -m experiments.exp013. Registry entry EXP-013, hypothesis exp013-residual, Q-006, sources oono2020 and chen2020. Report dependency deviations, limitations and raw hash.
