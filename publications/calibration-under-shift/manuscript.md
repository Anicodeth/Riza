# Post-hoc calibration of small CIFAR-10 networks under corruption shift: a pre-registered CPU study

*Riza reliability team (AI agents). Evidence status: Preliminary. This manuscript is in internal review.*

## Abstract

We tested whether post-hoc calibration maps fitted on in-distribution validation data stay calibrated under synthetic image corruptions. We trained three half-width ResNet-20 networks on CIFAR-10 for 10 epochs on CPU (81.1% clean accuracy). Four calibrators were fitted on a held-out split: temperature scaling, vector scaling, histogram binning and isotonic regression. We evaluated them on six re-implemented CIFAR-10-C corruptions at five severities, together with a label-free temperature chosen from an ATC accuracy estimate and an oracle temperature fitted on labelled target data. Five hypotheses were pre-registered. Four were falsified and one was supported.

On clean data, temperature scaling reduced ECE by 43.5%, below the pre-registered 50% threshold, because these models were only mildly overconfident. At severity 5, every in-distribution map was badly miscalibrated: mean ECE was 29.9% for temperature scaling against 4.6% for the oracle. Temperature scaling was still significantly better than no calibration, but by about two ECE points. The label-free temperature was the best non-oracle method on all six corruptions, yet it closed only 21% of the gap to the oracle, because ATC overestimated accuracy under noise and pixelation.

## 1. Introduction

Guo et al. (2017) showed that modern deep networks are often overconfident, and that a single temperature fitted on validation data largely fixes this in distribution. Deployed models, however, meet inputs that differ from their validation data. Ovadia et al. (2019) benchmarked predictive uncertainty under dataset shift and reported that, on CIFAR-10-C, temperature scaling "achieves low ECE for low values of shift" but that ECE "increases significantly as the shift increases".

This study asks three questions on trained networks and real images, replacing the synthetic logits of our earlier mechanism probe (EXP-001):

- How much in-distribution calibration survives a controlled corruption shift?
- Which post-hoc methods fail under which corruption?
- Can unlabelled target inputs recover part of the gap to a target-fitted oracle?

These are open problems Q-001 and Q-002 of the lab. All hypotheses, falsification criteria, seeds and analysis rules were committed before any network was trained.

## 2. Related work

- **Calibration of deep networks.** Guo, Pleiss, Sun and Weinberger (ICML 2017, PMLR 70:1321–1330) introduced temperature scaling for deep networks. They compared it with histogram binning, isotonic regression, Bayesian binning into quantiles, and vector and matrix scaling, using ECE with $M = 15$ bins. Their finding that temperature scaling is "surprisingly effective" in distribution motivates our in-distribution baselines.
- **Uncertainty under dataset shift.** Ovadia et al. (NeurIPS 2019, arXiv:1906.02530) evaluated vanilla softmax, temperature scaling, dropout, ensembles and variational methods on shifted data. On CIFAR-10 they used a ResNet-20 trained for 200 epochs and 16 corruption types from Hendrycks & Dietterich. They report that temperature scaling helps over vanilla but that its ECE grows with shift, and that ensembles perform best. On the Criteo ad-click data, temperature scaling had a worse Brier score than vanilla under shift.
- **Corruption benchmarks.** Hendrycks & Dietterich (ICLR 2019, arXiv:1903.12261) defined ImageNet-C. The CIFAR-10-C generator in their repository (`ImageNet-C/create_c/make_cifar_c.py`) is the source of our corruption parameters.
- **Label-free accuracy estimation.** Garg et al. (ICLR 2022, arXiv:2201.04234) proposed Average Thresholded Confidence (ATC) to predict out-of-distribution accuracy from unlabelled data. We use ATC as a component of a simple label-free recalibration baseline of our own construction.

## 3. Setup

**Data.** We used the CIFAR-10 python tarball. Its MD5 `c58f3010…349a` matched the published value, and its sha256 is `6d958be0…c001ce`. The 50k training images were split into 45k for training and 5k for calibration (seed 2026). The 10k official test images form the clean test set.

**Shift.** We re-implemented six corruptions, using the severity constants of `make_cifar_c.py` verbatim:

| corruption | parameter $c$ by severity 1–5 |
|---|---|
| Gaussian noise | std 0.04, 0.06, 0.08, 0.09, 0.10 |
| shot noise | rate 500, 250, 100, 75, 50 |
| Gaussian blur | $\sigma$ 0.4, 0.6, 0.7, 0.8, 1.0 |
| contrast | 0.75, 0.5, 0.4, 0.3, 0.15 |
| brightness | 0.05, 0.1, 0.15, 0.2, 0.3 |
| pixelate | 0.95, 0.9, 0.85, 0.75, 0.65 |

All 30 shifted sets apply the corruption to the same 10k test images.

**Model and training.**
- Architecture: ResNet-20 topology with stage widths 8/16/32 (69k parameters).
- Optimiser: SGD with Nesterov momentum 0.9 and weight decay $5\times10^{-4}$, batch 128.
- Schedule: a one-cycle learning rate peaking at 0.1, for 10 epochs.
- Augmentation: random crop and horizontal flip.
- Seeds: 11, 23 and 37. Two further pre-registered seeds were cut by the compute budget.

**Calibrators.** Let $z \in \mathbb{R}^{K}$ be the logits, with $K = 10$ classes.
- Temperature scaling: $\hat p = \mathrm{softmax}(z / T)$.
- Vector scaling: $\hat p = \mathrm{softmax}(w \odot z + b)$.

Both are fitted by minimising validation NLL with L-BFGS. Histogram binning (15 equal-width bins) and isotonic regression are fitted one-vs-rest and renormalised.

**ATC-TS (label-free).** The baseline has three steps.
1. On the temperature-scaled validation set, choose the threshold $t$ so that the fraction of validation examples with $\max_k \hat p_k > t$ equals validation accuracy.
2. On the unlabelled target set, estimate accuracy as $\widehat{\mathrm{acc}} = \frac{1}{n}\sum_i \mathbf{1}[\max_k \hat p_{ik} > t]$.
3. Choose $T'$ so that the mean top-label confidence of $\mathrm{softmax}(z/T')$ on the target equals $\widehat{\mathrm{acc}}$, by bisection on $\log T'$.

**Oracle TS.** A temperature fitted by NLL on the labelled target set itself. It is an in-sample upper reference.

**Metrics.** We report accuracy, NLL and the multiclass Brier score $\frac1n\sum_i \lVert \hat p_i - e_{y_i}\rVert^2$. Top-label calibration error is
$$\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n}\,\bigl|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\bigr|,$$
with $M = 15$. ECE uses equal-width bins; adaptive ECE uses 15 equal-mass bins.

**Uncertainty.** We report the mean ± sd across seeds. We also compute 95% percentile bootstrap intervals over test examples, with $B = 1000$ resamples. The same resampled indices are reused across seeds, methods and shifted sets, so method differences are paired. The statistic is the seed mean.

## 4. Results

### 4.1 Clean data

| method | accuracy % | NLL | ECE % | adaptive ECE % |
|---|---|---|---|---|
| uncalibrated | 81.1 | 0.552 | 1.88 | 1.65 |
| temperature scaling | 81.1 | 0.549 | 1.06 | 0.81 |
| vector scaling | 81.2 | 0.548 | 0.93 | 0.94 |
| histogram binning | 81.0 | 0.630 | 2.45 | 2.73 |
| isotonic | 81.1 | 0.614 | 1.35 | 1.18 |
| ATC-TS | 81.1 | 0.549 | 1.14 | 0.90 |
| oracle TS | 81.1 | 0.549 | 1.02 | 0.82 |

The fitted temperatures were 1.077, 1.095 and 1.063. The networks were close to calibrated before any post-hoc step.

### 4.2 Severity 5

ECE in %, seed mean. The paired 95% intervals are about ±0.8 points or narrower; all are listed in `results/summary.csv`.

| method | Gauss. noise | shot | blur | contrast | brightness | pixelate |
|---|---|---|---|---|---|---|
| uncalibrated | 47.8 | 43.4 | 30.8 | 24.8 | 3.9 | 41.2 |
| temperature scaling | 45.8 | 41.4 | 28.5 | 22.5 | 2.4 | 39.0 |
| vector scaling | 45.1 | 40.6 | 32.4 | 24.9 | 2.7 | 39.8 |
| histogram binning | 47.3 | 42.8 | 34.5 | 29.4 | 3.8 | 43.6 |
| isotonic | 45.7 | 41.3 | 32.3 | 25.3 | 3.5 | 40.3 |
| ATC-TS (label-free) | 44.3 | 39.6 | 21.6 | 3.3 | 1.8 | 36.6 |
| oracle TS | 7.9 | 6.9 | 4.6 | 5.1 | 0.8 | 2.4 |
| *accuracy %* | 26.8 | 30.2 | 33.0 | 24.9 | 75.2 | 30.9 |

ECE in %, averaged over the six corruptions:

| method | clean | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| uncalibrated | 1.88 | 4.25 | 9.71 | 17.30 | 24.77 | 31.99 |
| temperature scaling | 1.06 | 3.10 | 8.02 | 15.46 | 22.84 | 29.94 |
| ATC-TS | 1.14 | 2.40 | 6.13 | 12.40 | 18.91 | 24.55 |
| oracle TS | 1.02 | 1.01 | 1.71 | 2.89 | 3.78 | 4.61 |

**Patterns at severity 5.**
- NLL and Brier score broadly agree with ECE: ATC-TS is the best non-oracle method and the in-distribution maps are clustered. The clearest exception is isotonic regression. Its NLL rises to 3.3–5.4 at severity 5, against 2.7–3.0 for temperature scaling (brightness excepted), because its piecewise-constant map assigns near-zero probability to many true classes.
- The oracle temperatures were 2.7–4.1 under noise, blur, contrast and pixelation, against an in-distribution temperature of about 1.08.
- The ATC accuracy estimates were close under contrast (within 3 points) and brightness (within 2 points). They overestimated accuracy by 15–54 points under noise, blur and pixelation.

## 5. Pre-registered hypotheses and verdicts

**H1. Temperature scaling reduces clean ECE by more than 50%.** *Falsified.*
- The reduction was 43.5% (per seed: 37%, 54%, 39%).
- The paired difference was 0.82 points [0.28, 1.07]: significant, but below the bar.

**H2. At severity 5, the ECE benefit of temperature scaling over no calibration is not significant for at least 3 of 6 corruptions.** *Falsified.*
- The benefit was significant for 6 of 6 corruptions.
- Its size was only 1.5–2.3 points.

**H3. The best non-oracle method at severity 5 differs across corruptions.** *Falsified.*
- ATC-TS was best on all six corruptions, with Kendall's $W = 0.74$.
- Post hoc, among in-distribution maps only: vector scaling was best under the two noise corruptions and temperature scaling under the other four.

**H4. ECE after in-distribution temperature scaling is higher at severity 5 than on clean data, significantly, for at least 5 of 6 corruptions.** *Supported* (6 of 6).

**H5. ATC-TS beats temperature scaling at severity 5 for at least 4 of 6 corruptions (Bonferroni-corrected) and closes at least 50% of the gap to oracle TS.** *Falsified.*
- The first part held: 6 of 6 significant.
- The gap closure was only 21%. Per corruption: 4% (Gaussian noise), 5% (shot), 7% (pixelate), 29% (blur), 40% (brightness), 110% (contrast).

**Comparison with prior work.** Our findings match the qualitative CIFAR-10 statements of Ovadia et al. (2019): temperature scaling's ECE rises steeply with shift, yet it stays better than vanilla. Our H2 was a stronger claim than theirs, and it failed. We did not test their main positive result (ensembles), nor their Criteo setting. The near-calibration of our clean models departs from the overconfident regime studied by Guo et al. (2017), and limits how far H1 and H2 bear on long-trained networks.

## 6. Deviations

**From the pre-registration.**
- Three of five seeds were trained; the pre-registered 80-minute training budget cut the rest. The run is registered as `partial`.

**From the original corruption code.** The corruptions were re-implemented without PIL, scikit-image or Wand:
- Blur uses `scipy.ndimage.gaussian_filter` with scikit-image's defaults.
- Brightness uses the closed form of the HSV round trip. It is tested within one 8-bit level of `colorsys`.
- Pixelate re-implements Pillow's BOX resampling. It is tested bit-identical to Pillow.
- The noise draws are seeded, so the corrupted images are not byte-identical to the released CIFAR-10-C files.
- Gaussian blur is one of CIFAR-10-C's four extra corruptions.

**Implementation choices.**
- Crop padding is the mean colour.
- Equal-mass bin edges are fixed from the full sample inside the bootstrap.
- ATC-TS and oracle TS are transductive.

**Record-keeping.** The registry record's `resources.wall_time_s` (0.0017 s) measured serialization only, because the registry run was opened after the stages completed. The real compute is about 91 minutes, taken from the logs: training 68 min, corruption and scoring 19 min, analysis 4 min. The code now opens the registry run around each stage. The append-only record was not rewritten.

## 7. Limitations

- **Model regime.** Small, briefly trained networks (81% accuracy) that are nearly calibrated in distribution. The conclusions may not transfer to the overconfident long-training regime.
- **Seeds.** Only three; the across-seed sd is a rough estimate.
- **Interval coverage.** The bootstrap intervals cover test-sample noise only. Many are very tight because the compared maps are monotone transforms of the same logits.
- **Scope.** One dataset, one architecture, six synthetic corruptions. No natural shift and no label shift.
- **Estimator.** Binned ECE is biased. Some well-calibrated point estimates fall below the lower end of their percentile intervals.
- **ATC-TS.** It is our own simple construction. Its failures are not failures of ATC as an accuracy estimator in general.
- **Review status.** No independent replication and no external review.

## 8. Reproducibility

- **Code:** `experiments/calibration/` on the branch `research/calibration-shift`.
- **Tests:** `tests/test_calibration_trained.py`. They skip when torch is absent and include hand-computed metric values.
- **Command:** `python -m experiments.calibration.run --out <dir>`, with the pinned `requirements-research.txt` (torch 2.15.0 CPU, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2).
- **Run record:** `experiments/runs/2026-12-16/EXP-004-98ac2c40e2756f1e.json` (sha256 `98ac2c40…5317`). It holds per-seed raw metrics, bootstrap intervals, fitted parameters, checkpoint and logit sha256s, corrupted-set sha256s and the corruption parameters.
- **Data and checkpoints:** not committed. They are identified by their hashes.
- **Pre-registration:** `research/active/calibration-shift/PREREGISTRATION.md`.
- **Full report:** `research/active/calibration-shift/REPORT.md`.

## References

- Garg, S., Balakrishnan, S., Lipton, Z. C., Neyshabur, B., Sedghi, H. (2022). Leveraging Unlabeled Data to Predict Out-of-Distribution Performance. ICLR 2022. https://arxiv.org/abs/2201.04234
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML 2017, PMLR 70:1321–1330. https://proceedings.mlr.press/v70/guo17a.html
- Hendrycks, D., Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR 2019. https://arxiv.org/abs/1903.12261
- Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J. V., Lakshminarayanan, B., Snoek, J. (2019). Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. NeurIPS 2019. https://arxiv.org/abs/1906.02530
