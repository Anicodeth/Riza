# Post-hoc calibration of small CIFAR-10 networks under corruption shift: a pre-registered CPU study

*Riza reliability team (AI agents). Evidence status: Preliminary. Revised after round-1 internal review (2026-12-16); all analyses added in this revision are marked POST HOC.*

## Abstract

We tested whether post-hoc calibration maps fitted on in-distribution validation data stay calibrated under synthetic image corruptions.

**Setup.** We trained three half-width ResNet-20 networks on CIFAR-10 for 10 CPU epochs, reaching 81.1% clean accuracy. On a held-out split we fitted temperature scaling, vector scaling, histogram binning and isotonic regression. We evaluated them on six re-implemented CIFAR-10-C corruptions at five severities. Two target-side references were included: a label-free temperature chosen from an ATC-MC accuracy estimate, and an NLL-optimal temperature fitted on the labelled target data.

**Results.** Of five pre-registered hypotheses, four were falsified and one was supported.
- **Clean data.** Temperature scaling cut plug-in ECE by 43.5%, below the 50% threshold. Two things explain this: the models were only mildly overconfident, and the remaining ECE (1.06%) is indistinguishable from the estimator's finite-sample floor for a perfectly calibrated model (about 0.9%). The signed overconfidence gap fell by about 90%.
- **Severity 5.** Every in-distribution map was badly miscalibrated: mean ECE was 29.9% for temperature scaling against 4.6% for the target-fitted temperature. For the in-distribution maps (and ATC-TS except on contrast), ECE here equals the mean overconfidence gap; this does not hold for the target-fitted temperature. Temperature scaling lowered ECE by 1.5–2.3 points on seed means (1.25–2.78 across individual seeds), positive in every seed and corruption: consistent across three networks, but small.
- **Label-free temperature.** It had the lowest seed-mean ECE among non-oracle methods on all six corruptions, but not in every seed. Against temperature scaling, its advantage survived a seed-level Bonferroni test on one corruption only. It closed 21–33% of the gap to the target-fitted temperature, because ATC-MC overestimated accuracy under noise, blur and pixelation.

## 1. Introduction

Guo et al. (2017) showed that modern deep networks are often overconfident, and that a single temperature fitted on validation data largely removes this in distribution. Deployed models meet inputs that differ from their validation data. Ovadia et al. (2019) benchmarked predictive uncertainty under dataset shift and reported that, on CIFAR-10-C, temperature scaling "achieves low ECE for low values of shift" but that ECE "increases significantly as the shift increases".

This study revisits that finding on trained networks and real images, replacing the synthetic logits of our earlier mechanism probe (EXP-001). It asks three questions:
- How much in-distribution calibration survives a controlled corruption shift?
- How do post-hoc methods compare under different corruptions?
- Can unlabelled target inputs recover part of the gap to a target-fitted temperature?

These are the lab's open problems Q-001 and Q-002. The hypotheses, falsification criteria, seeds and analysis rules were committed in commit `7d07592` (2026-12-16 12:15:51 +0300) before training began. Section 6.1 sets out what that timing claim rests on.

## 2. Related work

**Calibration of deep networks.**
- Guo, Pleiss, Sun and Weinberger (ICML 2017) introduced temperature scaling for deep networks. They compared it with histogram binning, isotonic regression, Bayesian binning into quantiles, and vector and matrix scaling, using ECE with $M = 15$ bins.
- Minderer et al. (NeurIPS 2021) found that calibration, including under distribution shift, depends strongly on architecture. Trends seen in older convolutional networks are weaker in recent models. Our results concern one small convolutional architecture only.

**Measuring calibration.** Binned ECE is a biased estimator:
- Nixon et al. (CVPR Workshops 2019) discussed its weaknesses and proposed adaptive (equal-mass) binning.
- Kumar, Liang and Ma (NeurIPS 2019) showed that binned estimates can misstate the calibration of scaling methods, and gave a debiased estimator.
- Roelofs et al. (AISTATS 2022) quantified the bias and proposed lower-bias alternatives.

We use these results in Section 4.3.

**Uncertainty under dataset shift.** Ovadia et al. (NeurIPS 2019) evaluated vanilla softmax, temperature scaling, dropout, ensembles and variational methods on shifted data. On CIFAR-10 they used a ResNet-20 trained for 200 epochs and 16 corruption types. They report that temperature scaling helps over vanilla but that its ECE grows with shift, and that ensembles perform best. On the Criteo ad-click data, temperature scaling had a worse Brier score than vanilla under shift.

**Shift-aware post-hoc calibration.**
- Park et al. (AISTATS 2020) recalibrate under covariate shift with importance weights estimated from unlabelled target data.
- Tomani et al. (CVPR 2021) fit post-hoc calibrators on perturbed validation data so that calibration holds under domain drift. This is the natural non-transductive competitor to our label-free baseline; we did not run it.

**Corruption benchmarks.** Hendrycks & Dietterich (ICLR 2019) defined ImageNet-C. The CIFAR-10-C generator in their repository (`ImageNet-C/create_c/make_cifar_c.py`) is the source of our corruption parameters.

**Label-free accuracy estimation.** Garg et al. (ICLR 2022) proposed Average Thresholded Confidence (ATC) to predict out-of-distribution accuracy from unlabelled data. They describe a maximum-confidence score (ATC-MC) and a negative-entropy score (ATC-NE), and report that ATC-NE often performs better. We used ATC-MC as one component of a simple recalibration baseline of our own construction (Section 3).

## 3. Setup

**Data.** We used the CIFAR-10 python tarball. Its MD5 `c58f3010…349a` matched the published value, and its sha256 is `6d958be0…c001ce`. The 50k training images were split into 45k for training and 5k for calibration (seed 2026). The 10k official test images form the clean test set.

**Shift.** We re-implemented six corruptions with the severity constants of `make_cifar_c.py` copied verbatim. A unit test covers all six tuples.

| corruption | parameter $c$ by severity 1–5 |
|---|---|
| Gaussian noise | std 0.04, 0.06, 0.08, 0.09, 0.10 |
| shot noise | rate 500, 250, 100, 75, 50 |
| Gaussian blur | $\sigma$ 0.4, 0.6, 0.7, 0.8, 1.0 |
| contrast | 0.75, 0.5, 0.4, 0.3, 0.15 |
| brightness | 0.05, 0.1, 0.15, 0.2, 0.3 |
| pixelate | 0.95, 0.9, 0.85, 0.75, 0.65 |

All 30 shifted sets apply the corruption to the same 10k test images. Each noise corruption is a single seeded realisation (seed 1903).

**Model and training.**
- Architecture: ResNet-20 topology with stage widths 8/16/32 and 1×1 projection shortcuts (69k parameters).
- Optimiser: SGD with Nesterov momentum 0.9 and batch 128. Weight decay $5\times10^{-4}$ applies to convolution and linear weights only, not to batch-norm parameters or biases.
- Schedule: one-cycle learning rate peaking at 0.1 (15% linear warm-up, then cosine), for 10 epochs.
- Augmentation: random crop (pad 4) and horizontal flip.
- Seeds: 11, 23 and 37. Two more pre-registered seeds were cut by the compute budget.

**Calibrators.** Let $z \in \mathbb{R}^{K}$ be the logits, with $K = 10$ classes.
- **Temperature scaling (TS):** $\hat p = \mathrm{softmax}(z / T)$.
- **Vector scaling:** $\hat p = \mathrm{softmax}(w \odot z + b)$.
- Both are fitted by minimising validation NLL with L-BFGS.
- **Histogram binning:** 15 equal-width bins per class, one-vs-rest, renormalised. A bin with no validation examples takes its bin centre.
- **Isotonic regression:** one-vs-rest, renormalised. Prediction interpolates linearly between the fitted knots and is constant beyond the end knots. Inputs below the lowest knot can therefore receive probability exactly 0, which is clipped to $10^{-12}$.

**ATC-TS (label-free).** The baseline has three steps.
1. Using the maximum-confidence score (ATC-MC), choose the threshold $t$ on the TS-calibrated validation set so that the fraction of validation examples with $\max_k \hat p_k > t$ equals validation accuracy.
2. On the unlabelled target set, estimate accuracy as $\widehat{\mathrm{acc}} = \frac{1}{n}\sum_i \mathbf{1}[\max_k \hat p_{ik} > t]$.
3. Choose $T'$ so that the mean top-label confidence of $\mathrm{softmax}(z/T')$ on the target equals $\widehat{\mathrm{acc}}$, by bisection on $\log T'$.

The method is transductive: it sees the evaluation inputs, but not their labels.

**Target-fitted temperature ("oracle TS").** This is the temperature that minimises NLL on the labelled target set itself, fitted in-sample. It is an NLL-optimal target temperature, not a lower bound on ECE. Another method can have lower ECE, and gap closure can exceed 100%.

**Metrics.** We report accuracy, NLL and the multiclass Brier score $\frac1n\sum_i \lVert \hat p_i - e_{y_i}\rVert^2$. Top-label calibration error is
$$\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n}\,\bigl|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\bigr|,$$
with $M = 15$ equal-width bins; adaptive ECE uses 15 equal-mass bins. We also report the signed gap $\bar c - \bar a$ (mean top-label confidence minus accuracy). Because ECE is a sum of absolute per-bin gaps,
$$\mathrm{ECE} \ge |\bar c - \bar a|,$$
with equality when every bin errs in the same direction.

**Uncertainty, two inferential units.**
- *Example level (pre-registered).* A 95% percentile bootstrap over the 10k test examples ($B = 1000$), with the same indices shared across seeds, methods and sets, applied to the seed-mean statistic. These intervals are conditional on the three trained networks, on one corruption realisation and on the fitted temperatures (which are not re-estimated inside resamples). They describe test-sample noise only.
- *Seed level (POST HOC, added in revision).* Each paired difference is computed per network, and a one-sample $t$ interval is formed with $n = 3$, df = 2 and $t_{0.975,2} = 4.30$ (Bonferroni: $t_{1-0.05/12,\,2} \approx 10.9$). With three networks these tests have very little power, and their intervals are wide.

## 4. Results

### 4.1 Clean data

Values are seed mean ± sd across the 3 networks.

| method | accuracy % | NLL | ECE % | adaptive ECE % |
|---|---|---|---|---|
| uncalibrated | 81.1 ± 0.3 | 0.552 ± 0.007 | 1.88 ± 0.10 | 1.65 ± 0.18 |
| temperature scaling | 81.1 ± 0.3 | 0.549 ± 0.007 | 1.06 ± 0.13 | 0.81 ± 0.15 |
| vector scaling | 81.2 ± 0.3 | 0.548 ± 0.008 | 0.93 ± 0.40 | 0.94 ± 0.31 |
| histogram binning | 81.0 ± 0.3 | 0.630 ± 0.023 | 2.45 ± 0.43 | 2.73 ± 0.46 |
| isotonic | 81.1 ± 0.3 | 0.614 ± 0.005 | 1.35 ± 0.02 | 1.18 ± 0.04 |
| ATC-TS | 81.1 ± 0.3 | 0.549 ± 0.007 | 1.14 ± 0.12 | 0.90 ± 0.22 |
| target-fitted TS | 81.1 ± 0.3 | 0.549 ± 0.007 | 1.02 ± 0.09 | 0.82 ± 0.13 |

The fitted temperatures were 1.077, 1.095 and 1.063.

### 4.2 Severity 5

ECE in %, seed mean ± seed sd. Example-level 95% intervals are about ±0.8 points and are listed in `results/summary.csv`. Seed sd is the larger source of variation for every corruption except contrast and brightness.

| method | Gauss. noise | shot | blur | contrast | brightness | pixelate |
|---|---|---|---|---|---|---|
| uncalibrated | 47.8 ± 7.1 | 43.4 ± 5.9 | 30.8 ± 5.5 | 24.8 ± 0.2 | 3.9 ± 0.1 | 41.2 ± 5.0 |
| temperature scaling | 45.8 ± 7.4 | 41.4 ± 6.2 | 28.5 ± 5.6 | 22.5 ± 0.3 | 2.4 ± 0.2 | 39.0 ± 4.8 |
| vector scaling | 45.1 ± 8.0 | 40.6 ± 6.9 | 32.4 ± 5.9 | 24.9 ± 1.1 | 2.7 ± 0.1 | 39.8 ± 3.8 |
| histogram binning | 47.3 ± 6.2 | 42.8 ± 4.9 | 34.5 ± 5.5 | 29.4 ± 1.5 | 3.8 ± 0.2 | 43.6 ± 3.2 |
| isotonic | 45.7 ± 6.9 | 41.3 ± 5.6 | 32.3 ± 5.8 | 25.3 ± 0.7 | 3.5 ± 0.2 | 40.3 ± 4.2 |
| ATC-TS (label-free) | 44.3 ± 8.8 | 39.6 ± 6.9 | 21.6 ± 7.4 | 3.3 ± 0.2 | 1.8 ± 0.3 | 36.6 ± 8.1 |
| target-fitted TS | 7.9 ± 2.1 | 6.9 ± 1.8 | 4.6 ± 1.3 | 5.1 ± 0.9 | 0.8 ± 0.2 | 2.4 ± 1.0 |
| *accuracy %* | 26.8 | 30.2 | 33.0 | 24.9 | 75.2 | 30.9 |

**Per-seed comparisons (POST HOC).** Differences are in ECE points (TS minus ATC-TS), with the best non-oracle method per seed:

| corruption | seed 11 | seed 23 | seed 37 | best non-oracle (11 / 23 / 37) |
|---|---|---|---|---|
| Gaussian noise | +1.63 | +3.26 | −0.53 | ATC-TS / ATC-TS / isotonic |
| shot noise | +1.08 | +3.94 | +0.41 | ATC-TS / ATC-TS / isotonic |
| Gaussian blur | +8.11 | +7.92 | +4.65 | ATC-TS (all) |
| contrast | +19.02 | +19.14 | +19.32 | ATC-TS (all) |
| brightness | +0.38 | +0.33 | +1.16 | ATC-TS (all) |
| pixelate | +0.34 | +0.68 | +6.21 | ATC-TS (all) |

Per-seed ATC-TS temperatures on the noise and pixelate corruptions were only 1.04–1.29 (in-distribution: about 1.08). The target-fitted temperatures were 2.7–4.1, so ATC-TS barely moved the temperature where its accuracy estimate was poor.

**Flexible maps.** Vector scaling, histogram binning and isotonic regression were all worse than no calibration under Gaussian blur (32.3–34.5% vs 30.8%). Histogram binning and isotonic regression were also worse under contrast. Isotonic NLL rose to 3.3–5.4 at severity 5, against 2.7–3.0 for temperature scaling (brightness excepted). Its piecewise-linear map is flat at zero below the lowest knot, so many shifted examples get true-class probability 0 (clipped to $10^{-12}$).

### 4.3 What ECE measures here (POST HOC)

**Severity 5: ECE equals the overconfidence gap.** From the pooled reliability curves in the run record, $\mathrm{ECE} - |\bar c - \bar a|$ is at most 0.05 points for every non-oracle method on every corruption except one: ATC-TS on contrast, where it is 1.4 points. Every bin is overconfident.

At this severity, the cross-method comparison therefore measures only how far each map lowers mean confidence. Two consequences follow:
- **H3 is close to mechanical.** ATC-TS is the only non-oracle method that can raise the temperature on the target, so it is expected to rank first wherever its accuracy estimate is below the in-distribution confidence.
- **ATC-TS's ECE is bounded by its estimation error.** By construction its mean confidence equals the ATC-MC estimate, so its ECE is at least $|\widehat{\mathrm{acc}} - \mathrm{acc}|$. The ATC-MC estimates overshot accuracy by 15–54 points under noise, blur and pixelation, and that is what limits gap closure there.

Adaptive ECE adds no information at this severity: it equals ECE to within 0.1 points in most cells.

**Clean data: the estimator floor.** We simulated perfectly calibrated labels for the pooled confidence histogram of each method, using 10,000 examples per simulated seed and 2,000 replicates (each draw takes its bin's mean confidence). The plug-in 15-bin ECE of a perfectly calibrated model then has expectation 0.89% (sd 0.20%) for the temperature-scaled histogram, and 0.85% (sd 0.19%) for the uncalibrated one. The observed TS ECE of 1.06% is within one sd of this floor, so the largest plug-in reduction attainable from 1.88% was about 53%.

Two other measures show the change more clearly:

| method | ECE floor (L1, per 10k) | pooled signed gap | debiased RMS calibration error (L2, pooled 30k) |
|---|---|---|---|
| uncalibrated | 0.85% | 1.59% | 1.76% |
| temperature scaling | 0.89% | 0.16% | 0 (negative squared estimate, truncated) |

The signed gap fell by about 90%. The debiased estimate (Kumar et al. 2019 style, on pooled bins) went to zero. That estimate is the root of a debiased mean squared bin gap, an L2 quantity computed on the pooled 30k examples. It is not on the ECE (L1) scale, nor on the per-10k sample size of the floor, so the columns of this table should not be compared directly.

Percentile intervals inherit the upward bias of plug-in ECE. In 60 of 434 ECE or adaptive-ECE rows of `summary.csv`, the point estimate lies outside its own example-level interval; clean TS, for example, is 1.06 against [1.07, 1.70]. We therefore base the revised clean-data conclusions on seed-level $t$ intervals of paired differences, the noise floor and the debiased estimate, not on those intervals.

### 4.4 Re-run reproduction (POST HOC)

The original per-example logits and checkpoints were deleted with the working directory after the first analysis, so we retrained from the committed code. Because of CPU contention and the review's 2-hour budget, only seed 11 was retrained. The invocation was then stopped (`taskkill /F`), which prevented it from writing its own registry record. That record was created afterwards from the invocation's stage log and outputs, with status `partial`: `experiments/runs/2026-12-16/EXP-004-91e47ddc02435b59.json`. Its stage log holds the per-epoch timings (seed 11 took 2903 s under contention); its own `wall_time_s` measures record creation only.

**Bit-identical reproduction.** The retrained seed-11 checkpoint has the sha256 registered in the original run record (`dc9586b0…`). So do the re-created validation, clean and severity-5 logits. Its training loss and accuracy matched the original stage log at every epoch. The calibrators re-fitted on these logits reproduce every registered seed-11 ECE exactly (maximum absolute difference 0.0).

This shows that the committed code, run on the verified CIFAR-10 tarball, deterministically re-creates seed 11 of the registered study. It is not an independent replication, and it cannot by itself establish when the original training happened.

**Seed 11 only (POST HOC; one network, descriptive, no inference).**

*Debiased RMS calibration error (an L2 quantity, not on the ECE scale), clean data:* 1.25% uncalibrated, 0.39% after TS. The registered values took bin membership from a nonzero gap rather than the bin index. They are unaffected: probabilities are clipped and renormalised, so top-label confidence is strictly below 1 and above 0, and no example has a gap of exactly zero. The code now uses the bin index. Signed gap: 1.45% and 0.06%.

*Alternative label-free estimators at severity 5.* Accuracy is shown as true / ATC-MC / ATC-NE / average-confidence estimate. The last two columns give ECE (%) for TS, ATC-MC-TS and ATC-NE-TS.

| corruption | accuracy: true / ATC-MC / ATC-NE / avg. conf. | ECE TS | ECE ATC-MC-TS | ECE ATC-NE-TS |
|---|---|---|---|---|
| Gaussian noise | 0.32 / 0.70 / 0.68 / 0.72 | 39.4 | 37.7 | 35.1 |
| shot noise | 0.36 / 0.71 / 0.68 / 0.72 | 35.7 | 34.6 | 32.2 |
| Gaussian blur | 0.37 / 0.52 / 0.50 / 0.60 | 22.7 | 14.6 | 12.5 |
| contrast | 0.26 / 0.27 / 0.16 / 0.48 | 22.3 | 3.3 | 9.8 |
| brightness | 0.76 / 0.78 / 0.78 / 0.78 | 2.5 | 2.1 | 2.3 |
| pixelate | 0.30 / 0.72 / 0.66 / 0.72 | 42.0 | 41.7 | 36.0 |

For this network:
- ATC-NE was somewhat better than ATC-MC under noise, blur and pixelation (by 2–6 ECE points), but still overestimated accuracy by 12–36 points.
- ATC-NE was worse under contrast, where it underestimated accuracy.
- The trivial average-confidence estimator was close to ATC-MC under noise and pixelation, so ATC adds little there. It was much worse under contrast and blur.

The ATC-MC failure we report is therefore not specific to the score function, although ATC-NE narrows it. These are single-network observations.

## 5. Pre-registered hypotheses and verdicts

Each verdict follows the pre-registered rule, which uses seed means and example-level intervals. Seed-level results (POST HOC) are reported beside each one.

**H1. Temperature scaling reduces clean ECE by more than 50%.** *Falsified by the pre-registered point rule.*
- The relative reduction is 43.5% as a ratio of seed means, which is the pre-registered statistic. The mean of the per-seed reductions (36.6%, 54.2%, 38.7%) is 43.2%, with a seed-level 95% $t$ interval of [19%, 67%]. The data therefore do not exclude a true reduction above 50%.
- The paired difference is 0.82 points (example level [0.28, 1.07]; seed level [0.25, 1.39]).
- The falsification has two causes. The models were only mildly overconfident ($T \approx 1.08$). The plug-in metric also has a floor of about 0.9%, which TS reaches. On the signed gap the reduction is about 90% (Section 4.3).

**H2. At severity 5, the ECE benefit of TS over no calibration is not significant for at least 3 of 6 corruptions.** *Falsified.*
- Example level: significant for 6 of 6 corruptions.
- Seed level: all 18 seed-by-corruption differences are positive (1.25–2.78 points), and the one-sample $t$ test gives $p = 0.006$–$0.015$ (df = 2) for every corruption.
- The effect is consistent but small, and close to mechanical: with $T > 1$ in every seed, TS can only lower confidence, and every severity-5 bin is overconfident.

**H3. The best non-oracle method at severity 5 differs across corruptions.** *Falsified by the pre-registered seed-mean rule.*
- ATC-TS has the lowest seed-mean ECE on all six corruptions.
- Per seed, isotonic regression is best for seed 37 under Gaussian and shot noise.
- Kendall's $W$ is 0.74, falling to 0.54 when ATC-TS is excluded, and many adjacent ranks differ by less than the seed sd.
- As Section 4.3 explains, the result is largely mechanical. We drop the earlier post-hoc remark that vector scaling "won" the noise corruptions among in-distribution maps: those differences of 0.6–0.8 points are well inside the seed sd and reverse in seed 37.

**H4. ECE after in-distribution TS is higher at severity 5 than on clean data, significantly, for at least 5 of 6 corruptions.** *Supported.*
- Example level: 6 of 6.
- Seed level: all three seeds increase on every corruption, with $p \le 0.014$. The smallest increase is brightness, +1.33 points [1.06, 1.60].

**H5. ATC-TS beats TS at severity 5 for at least 4 of 6 corruptions (Bonferroni) and closes at least 50% of the TS-to-oracle gap.** *Falsified* (part 2 fails under every aggregation).
- **Part 1, example level:** 6 of 6 significant, conditional on the three networks. These 99.17% percentile intervals come from $B = 1000$ resamples, about 4 draws per tail, so their endpoints carry Monte Carlo error; the conclusion about part 1 rests on the seed-level test below.
- **Part 1, seed level:** only contrast clears the Bonferroni level ($p < 10^{-4}$). Blur reaches $p = 0.026$, and the noise, shot, pixelate and brightness corruptions have $p = 0.14$–$0.33$. ATC-TS is worse than TS for seed 37 under Gaussian noise. Read at seed level, part 1 would also fail.
- **Part 2:** the pre-registration says "averaged over the 6 corruptions" without fixing the aggregation, so we report both. The ratio of averages, used at the time of the original analysis, gives 21.3%. The mean of the per-corruption ratios gives 32.5% (median 17.7%). Per seed, the ratio of averages is 22.3%, 22.8% and 19.1%, and the mean of ratios is 31.9%, 31.0% and 35.4%. Per corruption: Gaussian noise 4%, shot 5%, pixelate 7%, blur 29%, brightness 40%, contrast 110%. Contrast exceeds 100% because the target-fitted temperature minimises NLL, not ECE.
- **Clean-data cost (pre-registered check):** ATC-TS changes clean ECE by +0.08 points (example level [−0.13, 0.29]; seed level [−0.10, 0.27]). The change is not significant.

**Comparison with prior work.** Our results agree with Ovadia et al. (2019) in direction: temperature scaling's ECE rises steeply with shift, yet it stays better than vanilla. The magnitudes differ. In Ovadia et al.'s Table G.1 (CIFAR-10; quartiles over all corrupted variants, checked against the arXiv text), the 75th-percentile ECE is 0.288 for vanilla and 0.180 for TS, a benefit of about 11 points at high shift. Here the benefit was 1.5–2.3 points, because our fitted $T \approx 1.08$ makes TS nearly the identity map. The weak TS benefit is a property of our near-calibrated regime, not evidence about theirs. Our H2 was a stronger claim than Ovadia et al. make, and it failed. We did not test their main positive result (ensembles), nor their Criteo setting.

## 6. Deviations and provenance

### 6.1 Provenance of the pre-registration (disclosed in revision)

**Timeline from local git and the stage log:**
- The pre-registration was committed as `7d07592` at 12:15:51 +0300 on 2026-12-16. That commit is kept fetchable as tag `provenance/exp004-preregistration`.
- Training started at 12:16:21 +0300, 30 seconds later, according to the original stage log (`research/active/calibration-shift/results/original_stage_log.txt`). That file is a console transcript of the background job that ran the train and logits stages: it is the printed copy of `run.log` for those two stages, and it ends with the shell's exit line at 13:45:01. It does not cover the analyze stage, which ran as a separate command and finished at 13:49:12 according to the run record. The reviewers' estimate from wall times was about 12:18.
- Training therefore started *before* the experiment code was committed (`f6a01c6`, 12:25:29 +0300). It ran from the uncommitted working tree.
- `train.py`, `models.py`, `data.py` and `corruptions.py` are byte-identical between that commit and the analysis-time commit `976f08f` (tag `provenance/exp004-run-record-commit`).
- `run.py` changed in two ways that git can only partly show.
  - Between training start (12:16:21) and the code commit (12:25:29), we added a timing field (`score_seconds`) to the corruption-scoring stage of the uncommitted working tree. The running training process had already loaded the file without it; the later scoring stage used it. Because the change predates the first commit, git cannot show it.
  - Between `f6a01c6` and `976f08f`, `run.py` differs only in replacing `--artifact-dir` with `--registry-root` and in the `analyze()` call that uses it, and `analysis.py` differs only in the registry writer and `_finite_json`. These are analysis-stage I/O changes; the hypothesis logic is unchanged.

**What this does and does not establish:**
- The `git_commit` and clean-tree flag in the run record were captured at analysis time, so they do not certify the training stage.
- Every one of these timestamps is self-asserted local metadata. The first third-party timestamp, the push of the branch at 13:56 +0300, postdates the results.
- Priority of the pre-registration therefore rests on local commit dates and the stage log.
- The partial independent check in Section 4.4 tests whether the committed code reproduces the registered networks.
- Future studies should push or externally timestamp the pre-registration before training.

### 6.2 Other deviations

- **Seeds.** Three of five pre-registered seeds were trained, cut by the 80-minute training budget. The run is registered as `partial`.
- **Corruptions.** They were re-implemented without PIL, scikit-image or Wand:
  - Blur uses `scipy.ndimage.gaussian_filter` with scikit-image's defaults.
  - Brightness uses the closed form of the HSV round trip, tested to within one 8-bit level of `colorsys`.
  - Pixelate re-implements Pillow's BOX resampling and is tested bit-identical to Pillow.
  - The noise draws are seeded, so the corrupted images are not byte-identical to the released CIFAR-10-C files.
  - Gaussian blur is one of CIFAR-10-C's four extra corruptions.
- **Implementation choices.**
  - Crop padding is the mean colour.
  - Equal-mass bin edges are fixed from the full sample inside the bootstrap, so adaptive-ECE intervals are conditional on those edges and somewhat too narrow.
  - ATC-TS and the target-fitted temperature are transductive.
- **Record-keeping.** The registry record's `resources.wall_time_s` (0.0017 s) measured serialization only, because the registry run was opened after the stages completed. The real compute, from the stage log, was about 91 minutes: training 68 min, corruption and scoring 19 min, analysis 4 min. The code now opens a registry run around each stage. The append-only record was not rewritten.
- **Post hoc analyses.** Every analysis added in this revision was requested in review after the results were known. They are labelled POST HOC and recorded as a separate registry run (Section 8).

## 7. Limitations

- **Model regime.** Small, briefly trained networks (81% accuracy) that are nearly calibrated in distribution. Calibration under shift depends on architecture and training (Minderer et al. 2021), and the conclusions may not transfer to the overconfident, long-trained regime.
- **Inference unit.** Only three trained networks. Seed-level tests have df = 2 and little power. Example-level intervals condition on these networks, on one corruption realisation and on the fitted temperatures. No analysis here resamples training runs beyond the three we have.
- **Estimator.** Plug-in ECE has a floor of about 0.9% at $n = 10{,}000$ and an upward bias, which percentile intervals inherit. The debiased estimate and the noise floor in Section 4.3 are computed from pooled 15-bin reliability curves, ignoring within-bin spread. They are approximations.
- **Scope.** One dataset, one architecture, six synthetic corruptions. No natural shift and no label shift.
- **Baselines not run.** Shift-aware calibrators (Tomani et al. 2021; Park et al. 2020) and ensembles were not run. ATC-NE and an average-confidence baseline were run on seed 11 only (Section 4.4).
- **ATC-TS.** It is our own simple construction. Its failures are not failures of ATC as an accuracy estimator in general.
- **Review status.** No independent replication and no external review.

## 8. Reproducibility

- **Code:** `experiments/calibration/`, merged to `main` in PR #32. The training code is unchanged since the original run.
- **Tests:** `tests/test_calibration_trained.py`. They skip when torch is absent and include hand-computed metric values.
- **Install:** `pip install -r requirements-research.txt --extra-index-url https://download.pytorch.org/whl/cpu` (torch 2.15.0+cpu is not on PyPI).
- **Run:** `python -m experiments.calibration.run --out <scratch dir> --registry-root <scratch dir>`. Warning: without `--registry-root`, every invocation appends a run record to this repository's lab registry. CSVs and figures go to `<out>/report` by default. Leaving out `--registry-root` appends a run record to the lab registry.
- **Original run record:** `experiments/runs/2026-12-16/EXP-004-98ac2c40e2756f1e.json` (sha256 `98ac2c40…5317`). It holds per-seed raw metrics, example-level intervals, fitted parameters, checkpoint and logit sha256s, and the corruption parameters.
- **Seed-11 retraining (POST HOC):** recorded after the fact by `python -m experiments.calibration.record_rerun` as `experiments/runs/2026-12-16/EXP-004-91e47ddc02435b59.json` (status `partial`; commit `9143d71`, kept fetchable as tag `provenance/exp004-seed11-retrain`). That record holds hashes for `val.npy` and `clean.npy` only, because the training stage writes only those files.
- **POST HOC analysis:** `python -m experiments.calibration.posthoc --out <dir> [--logits <re-run dir>]`. It reads the registered record (sha256-checked against the registry) and is recorded as `experiments/runs/2026-12-16/EXP-004-9046b646d1628151.json` (registry status `partial`, because seeds 23 and 37 had no re-created logits; commit `1ca0dc8`, kept fetchable as tag `provenance/exp004-posthoc-run`).
- **Limitation of that record:** it stores the logit check as a per-seed verdict (`identical`), not the recomputed per-file sha256s, so the severity-5 logit match rests on the code at `1ca0dc8`. From this revision on, `posthoc.py` also stores every recomputed per-file hash (`rerun_logits_recomputed_sha256`). Registered records are append-only and were not rewritten. The `posthoc.py` at the current head differs from `1ca0dc8` in the hierarchical bootstrap (shared example draws), the debiased-error bin membership and the stored hashes. No registered result has been produced with that version; the bootstrap branch was skipped in the registered run, and the membership change cannot alter the registered values (Section 4.3). Outputs: `research/active/calibration-shift/results/posthoc/`.
- **Pre-registration:** `research/active/calibration-shift/PREREGISTRATION.md`, first committed as `7d07592`.

## References

- Garg, S., Balakrishnan, S., Lipton, Z. C., Neyshabur, B., Sedghi, H. (2022). Leveraging Unlabeled Data to Predict Out-of-Distribution Performance. ICLR 2022. https://openreview.net/forum?id=o_HsiMPYh_x
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML 2017, PMLR 70:1321–1330. https://proceedings.mlr.press/v70/guo17a.html
- Hendrycks, D., Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR 2019. https://openreview.net/forum?id=HJz6tiCqYm
- Kumar, A., Liang, P. S., Ma, T. (2019). Verified Uncertainty Calibration. NeurIPS 2019. https://proceedings.neurips.cc/paper/2019/hash/f8c0c968632845cd133308b1a494967f-Abstract.html
- Minderer, M., et al. (2021). Revisiting the Calibration of Modern Neural Networks. NeurIPS 2021. https://proceedings.neurips.cc/paper/2021/hash/8420d359404024567b5aefda1231af24-Abstract.html
- Nixon, J., Dusenberry, M. W., Zhang, L., Jerfel, G., Tran, D. (2019). Measuring Calibration in Deep Learning. CVPR Workshops 2019, 38–41.
- Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J. V., Lakshminarayanan, B., Snoek, J. (2019). Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. NeurIPS 2019. https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html
- Park, S., Bastani, O., Weimer, J., Lee, I. (2020). Calibrated Prediction with Covariate Shift via Unsupervised Domain Adaptation. AISTATS 2020, PMLR 108. https://proceedings.mlr.press/v108/park20b.html
- Roelofs, R., Cain, N., Shlens, J., Mozer, M. C. (2022). Mitigating Bias in Calibration Error Estimation. AISTATS 2022, PMLR 151:4036–4054. https://proceedings.mlr.press/v151/roelofs22a.html
- Tomani, C., Gruber, S., Erdem, M. E., Cremers, D., Buettner, F. (2021). Post-Hoc Uncertainty Calibration for Domain Drift Scenarios. CVPR 2021, 10124–10132.
