# EXP-004 pre-registration: post-hoc calibration of trained CIFAR-10 networks under corruption shift

- **Open problems:** Q-001 (shift-aware calibration), Q-002 (calibration without target labels)
- **Predecessor:** EXP-001 (synthetic binary logits; mechanism probe only)
- **Branch:** `research/calibration-shift`
- **Registered:** 2026-12-16, committed before any model was trained on CIFAR-10 for this study.
  The only thing run beforehand was a CPU throughput benchmark of the ResNet on random tensors
  (no data, no calibration metrics), used to choose width/epochs to fit the compute budget.
- **Evidence status on completion:** at most *Preliminary* (single lab, internal checks only).

## Question

Do post-hoc calibration maps fitted on in-distribution validation data stay calibrated when the
test distribution shifts, which methods fail under which shift, and can a label-free target
adaptation recover part of the gap?

## Prior work (verified 2026-12-16 against the publisher/arXiv pages)

- Guo, Pleiss, Sun, Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017, PMLR 70:1321-1330.
  https://proceedings.mlr.press/v70/guo17a.html. Introduces temperature scaling; compares histogram
  binning, isotonic regression, BBQ, temperature/vector/matrix scaling; reports ECE with M = 15 bins.
- Ovadia, Fertig, Ren, Nado, Sculley, Nowozin, Dillon, Lakshminarayanan, Snoek. *Can You Trust Your
  Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift.* NeurIPS 2019,
  arXiv:1906.02530. On CIFAR-10-C with ResNet-20 they report that "while temperature scaling achieves
  low ECE for low values of shift, the ECE increases significantly as the shift increases", and that
  temperature scaling still "helps significantly over the vanilla method" while ensembles/dropout
  are better under shift. (Note: their text does not claim TS's advantage over vanilla vanishes on
  CIFAR-10-C; on Criteo they report TS Brier worse than vanilla under shift.)
- Hendrycks & Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and
  Perturbations.* ICLR 2019, arXiv:1903.12261. Corruption code: github.com/hendrycks/robustness,
  `ImageNet-C/create_c/make_cifar_c.py` (commit ca360085d578…; severity constants copied verbatim).
- Garg, Balakrishnan, Lipton, Neyshabur, Sedghi. *Leveraging Unlabeled Data to Predict
  Out-of-Distribution Performance.* ICLR 2022, arXiv:2201.04234. Source of the ATC accuracy
  estimator used by the label-free baseline below (our confidence-matching use of it is our own
  construction, not a method from that paper).

## Design (fixed before running)

| Item | Choice |
|---|---|
| Data | CIFAR-10 python tarball (official URL), MD5 must equal `c58f30108f718f92721af3b95e74349a`; sha256 recorded |
| Split | 50k train -> 45k train / 5k calibration-validation, permutation seed 2026; official 10k test set |
| Shift | 6 corruptions re-implemented from `make_cifar_c.py`: gaussian_noise, shot_noise, gaussian_blur, contrast, brightness, pixelate; severities 1-5; corruption RNG seed 1903; applied to the 10k test set |
| Model | ResNet-20 topology (3x3 basic blocks), stage widths 8/16/32 (half width; CPU budget), BN, 1x1 projection shortcuts |
| Training | SGD Nesterov momentum 0.9, wd 5e-4 (not on BN/bias), batch 128, one-cycle LR peak 0.1 (15% linear warm-up, cosine to 0), 10 epochs, random crop (pad 4) + horizontal flip |
| Seeds | 11, 23, 37, 53, 71 (5 independently trained networks); if the 80-min training budget runs out, stop after >= 3 seeds and report the cut |
| Calibrators fitted on the 5k validation logits (ID-fitted) | uncalibrated; temperature scaling (TS, LBFGS on NLL); vector scaling (VS, LBFGS on NLL); histogram binning (one-vs-rest, 15 equal-width bins, renormalised); isotonic regression (one-vs-rest, renormalised) |
| Label-free target method (Q-002) | **ATC-TS**: estimate target accuracy with Average Thresholded Confidence (max-softmax score, threshold fitted on TS-calibrated validation) using the unlabeled shifted test inputs, then choose the temperature whose mean max-softmax confidence on the target equals that estimate. Transductive: uses unlabeled target inputs only |
| Oracle (uses target labels, upper reference only) | **Oracle-TS**: temperature fitted by NLL on the labeled target set itself (in-sample) |
| Metrics | accuracy, NLL, Brier (multiclass, sum over classes), ECE (top-label, 15 equal-width bins), adaptive ECE (top-label, 15 equal-mass bins) |
| Uncertainty | (a) mean +- sd across trained seeds; (b) 95% percentile bootstrap CIs over test examples (B = 1000, seed 0); the same resampled example indices are used for every seed, method and set, so differences are paired. Primary statistic = seed-mean of the metric. Equal-mass bin edges are taken from the full sample and held fixed within the bootstrap |

## Hypotheses and falsification criteria

All tests use the seed-mean metric and the paired bootstrap above; "significant" means the 95%
percentile CI of the paired difference excludes 0. Clean = uncorrupted test set.

- **H1 (ID calibration works).** TS reduces clean ECE by more than 50% relative to uncalibrated.
  *Supported* if the seed-mean relative reduction (ECE_uncal - ECE_TS) / ECE_uncal > 0.5 **and** the
  bootstrap CI of ECE_uncal - ECE_TS excludes 0 **and** the reduction exceeds 50% in every seed.
  *Falsified* if the seed-mean relative reduction is <= 0.5. (Mixed: reduction > 50% on average but
  not in every seed or not significant.) Prior risk recorded up front: a short 10-epoch schedule may
  yield a network that is not overconfident, in which case H1 can fail for an uninteresting reason;
  the uncalibrated clean ECE and the fitted temperature will be reported to diagnose this.
- **H2 (Ovadia direction: TS benefit disappears under heavy shift).** At severity 5, the ECE benefit
  of TS over uncalibrated is not significant (CI of ECE_uncal - ECE_TS includes 0, or TS is
  significantly worse) for at least 3 of the 6 corruptions. *Falsified* if TS is significantly better
  than uncalibrated for 4 or more of the 6 corruptions. (No multiplicity correction: this makes
  "significantly better" easier and therefore H2 harder to support.)
- **H3 (method ranking is shift-dependent).** Among the non-oracle methods (uncal, TS, VS, hist-bin,
  isotonic, ATC-TS) ranked by seed-mean ECE at severity 5, the top-ranked method is not the same for
  all 6 corruptions. *Falsified* if one method is top-ranked for all 6. Kendall's W across the 6
  corruptions is reported as a descriptive concordance measure (W >= 0.7 would be read as "largely
  stable ranking" even if the winner changes).
- **H4 (ID-fitted TS degrades with shift).** For each corruption, ECE_TS at severity 5 exceeds ECE_TS
  on clean data with a CI excluding 0. *Supported* if true for >= 5 of 6 corruptions; *falsified* if
  true for <= 3.
- **H5 (Q-002: label-free adaptation helps).** At severity 5, ATC-TS has significantly lower ECE than
  ID-fitted TS for >= 4 of 6 corruptions (Bonferroni: 99.17% CIs, alpha = 0.05/6), **and** closes
  >= 50% of the TS-to-Oracle-TS ECE gap averaged over the 6 corruptions. *Falsified* if either part fails.
  ATC-TS must also not significantly worsen clean ECE relative to TS (reported; a large clean
  degradation would be listed as a cost).

Secondary (descriptive, no verdict): the same comparisons on NLL, Brier and adaptive ECE; accuracy
by severity; per-seed temperatures; reliability diagrams for clean vs severity 5.

## Analysis rules fixed in advance

- No calibrator hyperparameter is tuned on test or shifted data (bin counts fixed at 15).
- Probabilities from binning/isotonic methods are clipped at 1e-12 and renormalised before NLL.
- If a seed fails to train (test accuracy < 50%), it is reported and excluded; no seed is dropped
  for any other reason.
- All failures, cuts and deviations go into the artifact's `failures` / `deviations` fields and the report.
- The artifact `experiments/runs/<date>/EXP-004-<sha16>.json` is write-once; reruns create a new file.
