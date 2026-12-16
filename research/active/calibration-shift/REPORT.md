# EXP-004 report: post-hoc calibration of trained CIFAR-10 networks under corruption shift

**Status: Preliminary.** One lab, small CPU-trained models, internal checks only. Not replicated and not peer reviewed.
Open problems: Q-001 and Q-002. Predecessor: EXP-001, which used synthetic logits.

- Pre-registration: [PREREGISTRATION.md](PREREGISTRATION.md), committed before any CIFAR-10 training (originally `7d07592`; the hash changed when the branch was rebased onto `main`, and the file content and author date are unchanged; it is the first commit on this branch).
- Run record (write-once, indexed in `experiments/registry.jsonl`): `experiments/runs/2026-12-16/EXP-004-98ac2c40e2756f1e.json`. It was produced at commit `976f08f` with the tree clean. That is the pre-rebase hash of the commit "EXP-004: write the run record through lab.registry"; the commit is still reachable on GitHub through the PR history. Its registry status is `partial` because 2 of the 5 planned seeds were cut.
- Tables: [results/summary.csv](results/summary.csv) (every set × method × metric, with seed mean, seed sd and 95% CI), [results/per_seed.csv](results/per_seed.csv), [results/atc_estimates.csv](results/atc_estimates.csv), [results/hypotheses.json](results/hypotheses.json).
- Reproduce (about 1.5 to 2 CPU-hours):
  `pip install -r requirements-research.txt --extra-index-url https://download.pytorch.org/whl/cpu`
  `python -m experiments.calibration.run --out <scratch dir> --registry-root <scratch dir>`
  CSVs and figures go to `<out>/report` by default. The committed results used `--report-dir research/active/calibration-shift`.
- Round-1 review revision: see "Round-1 review: POST HOC re-analysis and provenance" below.
  The stages (`--stage train|logits|analyze`) resume from cached checkpoints and logits.

## Summary

We trained a half-width ResNet-20 three times for 10 epochs (81.1 ± 0.3% clean test accuracy). We fitted calibrators on a 5k held-out split and evaluated them on clean CIFAR-10 and on 6 corruptions × 5 severities.

1. **In distribution, the networks were already close to calibrated.** Clean ECE was 1.9% and the fitted temperature was T ≈ 1.06–1.10. Temperature scaling (TS) cut clean ECE by 44%, which missed the pre-registered >50% bar (H1 falsified). This is the risk we recorded before the run: short training does not produce the strong overconfidence that Guo et al. report for long-trained deep networks.
2. **Under shift, every ID-fitted method became badly miscalibrated.** At severity 5, mean ECE over the 6 corruptions was 30% for TS, 32% for uncalibrated and 31–34% for VS, histogram binning and isotonic. A temperature fitted on the labelled shifted set (oracle) gets 4.6%. TS remained significantly better than uncalibrated for all 6 corruptions (H2 falsified), but the gain was about 2 ECE points out of 25–48. The relative benefit falls from 44% on clean data to 4–9% at severity 5 for 5 of the 6 corruptions (39% for brightness).
3. **More flexible ID maps did worse under shift than TS.** On gaussian blur, VS, histogram binning and isotonic were all worse than doing nothing. On contrast, histogram binning and isotonic were worse; VS was level with uncalibrated.
4. **The label-free ATC-TS baseline helped, but only where its accuracy estimate was good.** It had the lowest ECE among non-oracle methods for all 6 corruptions (so H3, as pre-registered, is falsified). It closed only 21% of the TS-to-oracle gap on average (H5 falsified). On contrast it closed all of the gap (it overshot slightly: 3.3% ECE vs 5.1% for the oracle). On noise and pixelate it closed 4–7%, because ATC predicted about 70% accuracy where the true accuracy was about 30%.

## Setup (as pre-registered unless listed under Deviations)

| Item | Value |
|---|---|
| Data | CIFAR-10 python tarball. MD5 verified `c58f30108f718f92721af3b95e74349a` (matches published), sha256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`. Split: 45k train / 5k validation (seed 2026), plus the official 10k test set |
| Shift | gaussian_noise, shot_noise, gaussian_blur, contrast, brightness, pixelate at severities 1–5, applied to the 10k test images (seed 1903). Constants copied from `make_cifar_c.py` (hendrycks/robustness, commit `ca360085d578`) |
| Model | ResNet-20 depth, widths 8/16/32 (69k parameters). SGD Nesterov, one-cycle LR 0.1, wd 5e-4, batch 128, 10 epochs, crop+flip augmentation, `torch.set_num_threads(3)` |
| Seeds | 11, 23, 37 trained. 53 and 71 were cut by the pre-registered 80-min training budget |
| ID-fitted | TS and VS (LBFGS on validation NLL); histogram binning and isotonic (one-vs-rest, renormalised) |
| Label-free | ATC-TS: ATC-MC accuracy estimate (Garg et al. 2022) on the unlabelled target, then the temperature whose mean confidence matches that estimate |
| Oracle | TS fitted on the labelled target set (in-sample upper reference) |
| Metrics | accuracy, NLL, Brier, ECE (15 equal-width bins), adaptive ECE (15 equal-mass bins) |
| Uncertainty | seed mean ± sd (n = 3), and a 95% percentile bootstrap over the 10k test examples (B = 1000, same resampled indices for all seeds, methods and sets, so differences are paired) |

Fitted ID temperatures: 1.077 / 1.095 / 1.063. Clean test accuracy: 81.39 / 80.90 / 81.04%. Training took 1408 / 1188 / 1487 s per seed.

## Results

Cells show the seed mean ± seed sd [95% bootstrap CI of the seed mean]. ECE values are in %.

### Clean test set

| method | group | acc % | NLL | Brier | ECE % | adaptive ECE % |
|---|---|---|---|---|---|---|
| Uncalibrated | none | 81.1 ± 0.3 | 0.552 ± 0.007 | 0.268 ± 0.003 | 1.88 ± 0.10 [1.65, 2.48] | 1.65 ± 0.18 |
| TS | ID-fitted | 81.1 ± 0.3 | 0.549 ± 0.007 | 0.267 ± 0.003 | 1.06 ± 0.13 [1.07, 1.70] | 0.81 ± 0.15 |
| Vector scaling | ID-fitted | 81.2 ± 0.3 | 0.548 ± 0.008 | 0.267 ± 0.003 | 0.93 ± 0.40 [1.03, 1.68] | 0.94 ± 0.31 |
| Hist. binning | ID-fitted | 81.0 ± 0.3 | 0.630 ± 0.023 | 0.273 ± 0.003 | 2.45 ± 0.43 [2.25, 3.02] | 2.73 ± 0.46 |
| Isotonic | ID-fitted | 81.1 ± 0.3 | 0.614 ± 0.005 | 0.269 ± 0.003 | 1.35 ± 0.02 [1.28, 1.99] | 1.18 ± 0.04 |
| ATC-TS | label-free | 81.1 ± 0.3 | 0.549 ± 0.007 | 0.267 ± 0.003 | 1.14 ± 0.12 [1.15, 1.82] | 0.90 ± 0.22 |
| Oracle TS | oracle | 81.1 ± 0.3 | 0.549 ± 0.007 | 0.267 ± 0.003 | 1.02 ± 0.09 [1.04, 1.66] | 0.82 ± 0.13 |

The point estimates for well-calibrated methods sit at or below the lower end of their percentile CIs. This is the known upward bias of binned ECE under resampling, since resampling adds noise to the bins. Read absolute ECE CIs near 1% with care. The paired differences used for the hypothesis tests are less affected.

### Severity 5: ECE % (seed mean [95% CI])

| method | gaussian noise | shot noise | gaussian blur | contrast | brightness | pixelate |
|---|---|---|---|---|---|---|
| Uncalibrated | 47.8 [47.1, 48.6] | 43.4 [42.7, 44.2] | 30.8 [30.0, 31.6] | 24.8 [24.1, 25.5] | 3.9 [3.5, 4.6] | 41.2 [40.4, 42.0] |
| TS | 45.8 [45.1, 46.6] | 41.4 [40.7, 42.2] | 28.5 [27.8, 29.3] | 22.5 [21.8, 23.2] | 2.4 [2.0, 3.0] | 39.0 [38.2, 39.8] |
| Vector scaling | 45.1 [44.4, 45.9] | 40.6 [39.9, 41.4] | 32.4 [31.7, 33.2] | 24.9 [24.2, 25.7] | 2.7 [2.3, 3.3] | 39.8 [39.0, 40.5] |
| Hist. binning | 47.3 [46.5, 48.0] | 42.8 [42.1, 43.6] | 34.5 [33.8, 35.3] | 29.4 [28.7, 30.1] | 3.8 [3.4, 4.4] | 43.6 [42.8, 44.4] |
| Isotonic | 45.7 [45.0, 46.5] | 41.3 [40.5, 42.1] | 32.3 [31.6, 33.1] | 25.3 [24.6, 26.0] | 3.5 [3.1, 4.2] | 40.3 [39.5, 41.1] |
| ATC-TS (label-free) | 44.3 [43.6, 45.1] | 39.6 [38.9, 40.4] | 21.6 [20.9, 22.4] | 3.3 [2.9, 3.9] | 1.8 [1.6, 2.5] | 36.6 [35.8, 37.4] |
| Oracle TS (labels) | 7.9 [7.4, 8.5] | 6.9 [6.3, 7.5] | 4.6 [4.0, 5.2] | 5.1 [4.5, 5.8] | 0.8 [1.0, 1.6] | 2.4 [2.2, 3.1] |
| *accuracy %* | 26.8 | 30.2 | 33.0 | 24.9 | 75.2 | 30.9 |

### Severity 5: NLL

| method | gaussian noise | shot noise | gaussian blur | contrast | brightness | pixelate |
|---|---|---|---|---|---|---|
| Uncalibrated | 3.13 | 2.91 | 2.83 | 2.84 | 0.72 | 3.08 |
| TS | 2.96 | 2.76 | 2.70 | 2.74 | 0.71 | 2.92 |
| Vector scaling | 2.91 | 2.71 | 2.74 | 2.69 | 0.71 | 3.00 |
| Hist. binning | 3.01 | 2.82 | 2.78 | 2.93 | 0.82 | 2.96 |
| Isotonic | 4.57 | 4.25 | 4.95 | 3.32 | 0.81 | 5.42 |
| ATC-TS | 2.87 | 2.64 | 2.40 | 2.20 | 0.71 | 2.81 |
| Oracle TS | 1.93 | 1.87 | 1.96 | 2.17 | 0.71 | 1.98 |

Isotonic NLL blows up under shift. Its piecewise-constant map sends many shifted examples to near-zero probability for the true class (after the 1e-12 clip). CIs and Brier/adaptive-ECE versions of these tables are in `results/summary.csv`.

### ECE (%) vs severity, averaged over the 6 corruptions

| method | clean | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Uncalibrated | 1.88 | 4.25 | 9.71 | 17.30 | 24.77 | 31.99 |
| TS | 1.06 | 3.10 | 8.02 | 15.46 | 22.84 | 29.94 |
| Vector scaling | 0.93 | 3.19 | 8.46 | 16.05 | 23.63 | 30.92 |
| Hist. binning | 2.45 | 4.61 | 10.20 | 18.10 | 25.92 | 33.57 |
| Isotonic | 1.35 | 3.80 | 9.13 | 16.61 | 24.09 | 31.40 |
| ATC-TS | 1.14 | 2.40 | 6.13 | 12.40 | 18.91 | 24.55 |
| Oracle TS | 1.02 | 1.01 | 1.71 | 2.89 | 3.78 | 4.61 |

### Figures

![ECE vs severity](results/ece_vs_severity.png)

The same layout is available for [adaptive ECE](results/ace_vs_severity.png), [NLL](results/nll_vs_severity.png) and [Brier](results/brier_vs_severity.png).

![Reliability diagrams](results/reliability_clean_vs_sev5.png)

Reliability diagrams for clean vs severity 5, pooled over seeds. Under noise, blur and pixelate, the ID-fitted maps put most mass in the 0.9–1.0 confidence bin while accuracy there is about 50%. The oracle temperature (≈3–4) spreads confidence out.

![ATC estimates](results/atc_accuracy_estimates.png)

ATC accuracy estimates vs truth for all 93 (seed, set) pairs. The mean overestimate is 0.6 pp on clean data, 2–6 pp at severity 1–2, and 24 pp at severity 5 (worst case 54 pp).

## Hypothesis verdicts (pre-registered criteria)

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | TS cuts clean ECE by >50% | **Falsified** | Relative reduction 43.5% (seed mean). Per seed: 37%, 54%, 39%. The paired difference is 0.82 pp [0.28, 1.07], so it is significant but below the bar. Cause: the 10-epoch models are only mildly overconfident (T ≈ 1.08) |
| H2 | At sev 5, TS benefit not significant for ≥3/6 corruptions | **Falsified** | TS is significantly better than uncalibrated for 6/6. The differences are 1.5–2.3 ECE points with tight paired CIs (e.g. contrast 2.32 [2.31, 2.34]). The effect is small in size but consistent in sign: T > 1 always lowers confidence, and the shifted models are overconfident |
| H3 | Top non-oracle method differs across corruptions | **Falsified** | ATC-TS is top for all 6. Kendall's W = 0.74 (largely stable ranking). Post-hoc and not pre-registered: among ID-fitted methods only, VS wins on the two noises and TS wins the other four. VS, histogram binning and isotonic are worse than uncalibrated on blur (histogram binning and isotonic also on contrast) |
| H4 | ID-fitted TS ECE rises at sev 5 vs clean (≥5/6) | **Supported** | Significant increase for 6/6. Brightness is the smallest (+1.4 pp, about 75% accuracy retained); gaussian noise rises from 1.1% to 45.8% |
| H5 | ATC-TS beats TS (≥4/6, Bonferroni) **and** closes ≥50% of TS→oracle gap | **Falsified** | Part 1 holds: 6/6 significant at 99.17%. Part 2 fails: closure is 21% on the averaged gap. Per corruption: noise 4% and 5%, pixelate 7%, blur 29%, brightness 40%, contrast 110%. ATC-TS did not significantly worsen clean ECE (+0.08 pp [−0.13, 0.29]) |

## Comparison with prior work

- **Guo et al. (2017)** found modern deep networks strongly overconfident and TS very effective in distribution (ECE with M = 15 bins). Our clean-data result agrees in direction: TS and VS were the best ID maps, and histogram binning was the worst on clean ECE and NLL. The magnitude differs because our small, briefly trained network was nearly calibrated to begin with. This is a regime difference, not a contradiction. Guo et al. themselves link miscalibration to depth, width and long training past the point of NLL overfitting.
- **Ovadia et al. (2019)** report on CIFAR-10-C with a ResNet-20 (200 epochs, 16 corruption types) that "while temperature scaling achieves low ECE for low values of shift, the ECE increases significantly as the shift increases", and that TS still "helps significantly over the vanilla method". Our results match both statements qualitatively:
  - TS ECE rose sharply with severity (H4 supported).
  - TS stayed significantly better than uncalibrated at every corruption (H2 falsified).

  The H2 framing in our pre-registration ("benefit not significant") was a stronger claim than Ovadia et al. make on CIFAR-10. Their "post-hoc calibration actually harms" statement concerns Brier on Criteo, and we did not test that setting. We did see a related effect for the *more flexible* ID maps: VS, histogram binning and isotonic were worse than no calibration on blur (histogram binning and isotonic also on contrast). We cannot compare with their ensemble, dropout or SVI results because we did not run those methods.
- **Hendrycks & Dietterich (2019)**: our corruptions follow their CIFAR generator's constants, but see Deviations. Accuracy drops (e.g. 81% to 27% for gaussian noise at severity 5) are steeper than for well-trained models, which is expected for a small, briefly trained network.
- **Garg et al. (2022), ATC**: ATC was accurate under contrast and brightness. It badly overestimated accuracy under noise and pixelation, where the network stays confident while being wrong. Using ATC to choose a temperature (our construction) inherits that failure. This bears on Q-002: a label-free accuracy estimate is only as useful as its calibration-under-shift assumption.

## Deviations from the pre-registration and from the original code

- **Seeds.** 3 of the planned 5 were trained; the pre-registered 80-min training budget cut the other two (per-seed time was 20–25 min under CPU contention). This is recorded as `failures` in the run record, and its registry status is `partial`.
- **Corruption re-implementation.** No PIL, scikit-image or Wand:
  - `gaussian_blur` uses `scipy.ndimage.gaussian_filter` with skimage's defaults (mode `nearest`, truncate 4.0).
  - `brightness` uses the closed form of the HSV round trip. It is tested to within ±1 uint8 level of `colorsys`.
  - `pixelate` re-implements Pillow's BOX coefficient rule. It is tested bit-identical to Pillow.
- **Noise realisations and corruption subset.** Noise is drawn from a seeded generator, so the corrupted images are not byte-identical to the released CIFAR-10-C files. Only 6 of the 19 corruptions are used, and gaussian_blur is one of CIFAR-10-C's 4 "extra" corruptions. Corrupted-set sha256s are in the run record.
- **Crop padding.** Padding is zero in normalised space (mean colour), not black.
- **Adaptive ECE bins.** Equal-mass bins are fixed from the full sample inside the bootstrap.
- **Transductive methods.** The oracle TS and ATC-TS see the evaluation inputs (the oracle also sees their labels).
- **Process deviations:**
  - The official toronto.edu host served at about 4 KB/s, so the tarball was fetched from the same URL with parallel HTTP range requests. The MD5 still matched.
  - Between pre-registration and analysis, `main` gained `lab/registry.py`. The run record is written through it (content-addressed file name plus a `registry.jsonl` line) rather than by a custom writer.
  - The branch was rebased onto the moving `main` several times. This changed the commit hashes, including the pre-registration's (originally `7d07592`). The author dates (pre-registration before training) and the contents are unchanged.

## Limitations

- **Model regime.** A small model (half-width ResNet-20, 81% accuracy) trained for 10 CPU epochs. Its in-distribution calibration regime differs from the long-trained models in the cited work. All conclusions are about this regime.
- **Seeds and uncertainty.** n = 3 seeds. Seed sd is reported, but with 3 seeds it is a rough estimate. The bootstrap CIs cover test-sample noise only, not training randomness. Many CIs are extremely tight because the compared maps are monotone transforms of the same logits.
- **Coverage.** One dataset, 6 synthetic corruptions, one architecture. There is no natural shift (e.g. CIFAR-10.1) and no label shift (Q-002 asks for both).
- **ECE bias.** Binned ECE is biased. Rankings were checked against adaptive ECE, NLL and Brier, which agree on the main conclusions (see `summary.csv`), but no debiased estimator was used.
- **ATC-TS.** It is a simple construction of ours, not a published method. Its failure modes should not be read as failures of ATC as an accuracy estimator in general.

## Next steps

1. Re-run H1–H5 on models in the Guo/Ovadia regime: full-width ResNet-20 or deeper, 160–200 epochs. This tests whether the "TS helps little under shift" pattern holds when TS helps a lot in distribution.
2. Add natural shift (CIFAR-10.1) and synthetic label shift, as Q-002 asks.
3. Replace ATC with label-free estimators that handle confident errors (e.g. agreement or disagreement across seeds), and compare against the oracle gap per corruption.
4. Use a debiased or kernel ECE and a hierarchical seed + example bootstrap.

## Needs compute (GPU)

- **Full-width ResNet-20 or ResNet-110, 200 epochs, 5 seeds:** about 12 CPU-hours per seed at the measured ~210 s per full-width epoch here, versus well under 1 GPU-hour per seed.
- **All 19 corruptions × 5 severities using the released CIFAR-10-C (2.9 GB):** inference only, but needs the download and storage.
- **Deep ensembles and MC dropout baselines**, to compare with Ovadia et al.'s main finding: 5–10× training cost.

## Round-1 review: POST HOC re-analysis and provenance

Everything in this section was requested by internal reviewers after the results were known. It is POST HOC, not pre-registered.
- Analysis: `python -m experiments.calibration.posthoc --out research/active/calibration-shift/results/posthoc --checkpoints <retrained ckpt dir>`.
- Registry record: `experiments/runs/2026-12-16/EXP-004-9046b646d1628151.json` (status `partial`: re-created logits exist for seed 11 only).
- Outputs: `results/posthoc/`.

**Seed-level inference.** The pre-registered example-level intervals hold the three trained networks fixed. At severity 5 the across-network sd of TS ECE is 4.8–7.4 points on the noise, blur and pixelate corruptions, an order of magnitude more than those intervals. We therefore re-ran the paired tests per network (one-sample t, n = 3, df = 2, t₀.₉₇₅ = 4.30):

| test | network level | example level (pre-registered) |
|---|---|---|
| H1 relative reduction | 43.2%, t interval [19%, 67%]; does not exclude >50% | 43.5% (point rule, falsified) |
| H2 uncal − TS, sev 5 | 18/18 cells positive, p = 0.006–0.015 | 6/6 significant |
| H4 TS sev 5 − clean | 18/18 positive, p ≤ 0.014 | 6/6 significant |
| H5 part 1 TS − ATC-TS (Bonferroni) | contrast only (p < 1e-4); blur p = 0.026; others p = 0.14–0.33 | 6/6 significant |
| H3 winners per network | isotonic best for seed 37 on Gaussian and shot noise | ATC-TS best on seed means, 6/6 |
| H5 part 2 closure | per network 22.3%, 22.8%, 19.1% (ratio of averages) | 21.3% (ratio of averages); mean of per-corruption ratios 32.5% |

None of the pre-registered verdicts changes. The claims "ATC-TS significantly better than TS on 6 of 6" and "best on all six" hold only conditional on these three networks, or for seed means.

**What ECE measures.**
- At severity 5, ECE equals the mean overconfidence gap: ECE − |mean confidence − accuracy| ≤ 0.05 points for every non-oracle method except ATC-TS on contrast. Method rankings there only reflect how far each map lowers confidence. ATC-TS's ECE is bounded below by its ATC-MC accuracy error.
- On clean data, the plug-in 15-bin ECE of a perfectly calibrated model with the same confidence histogram is about 0.89% ± 0.20% at n = 10k. TS's 1.06% is at that floor.
- The pooled signed gap fell from 1.59% to 0.16% (about 90%), and a Kumar et al.-style debiased RMS calibration error (an L2 measure, not on the ECE scale) fell from 1.76% to 0.

**Reproduction.** The cached logits and checkpoints had been deleted with the original worktree, so we retrained seed 11 from the committed code. The retrained checkpoint and its validation, clean and severity-5 logits match the registered sha256s bit for bit, and the re-fitted per-seed ECEs match exactly. Seeds 23 and 37 were not retrained (CPU budget). The retraining invocation was stopped after seed 11, before it could write a registry record. The record was created afterwards from its log and outputs by `experiments/calibration/record_rerun.py`: `experiments/runs/2026-12-16/EXP-004-91e47ddc02435b59.json`, status `partial`.

**Seed 11, descriptive.** ATC-NE was 2–6 ECE points better than ATC-MC under noise, blur and pixelation, but still overestimated accuracy by 12–36 points. It was worse under contrast. The trivial average-confidence estimator was close to ATC-MC under noise and pixelation.

**Provenance (disclosed).**
- The pre-registration was committed as `7d07592` at 12:15:51 +0300 (tag `provenance/exp004-preregistration`).
- Training started at 12:16:21 +0300 according to the original stage log (`results/original_stage_log.txt`, a console transcript of the train and logits stages only). That is 30 s later, and before the experiment code was committed (`f6a01c6`, 12:25:29 +0300).
- The training code files are byte-identical between `f6a01c6` and the analysis-time commit `976f08f` (tag `provenance/exp004-run-record-commit`). The run record's commit and clean-tree flag were captured at analysis time only.
- All of these timestamps are self-asserted local git metadata. The first external timestamp, the branch push at 13:56 +0300, postdates the results. Future studies should push or externally timestamp a pre-registration before training.

## Errata on the run record (review of PR #32)

The registry is append-only, so the EXP-004 run record was not rewritten. Two problems with it are noted here.

- **`resources.wall_time_s` = 0.0017 s is wrong as a measure of compute.** That record's registry run was opened only after training, scoring and analysis had finished, so the number times JSON serialization alone. The true compute comes from the run logs and the record's own `result.wall_time_seconds`: training 4083 s, corruption plus scoring 1134 s, analysis 235 s, about 91 min in total (see below).
- **Failures were not logged by the registry.** Under that code, an exception in a stage would have left no registry record. No stage failed in this run. The 2 cut seeds were recorded as `failures`.

Fixed in the code since that record:
- `experiments/calibration/run.py` now opens one `lab.registry` run around each invocation's stage execution (`--stage train|logits|analyze|all` each record their own run). Exceptions are recorded as `failed` runs, and `wall_time_s` covers the real work.
- It validates a reused `--out` directory against the requested epochs, width, seed list, split and corruption seed, and checks cached checkpoint sha256s. This happens before touching metadata or the registry; incompatible reuse fails with `IncompatibleOutputError`.
- Tests: `tests/test_calibration_trained.py::RunReuseTests`.

## Compute used

Total wall clock for the experiment pipeline was about 91 min on a shared 8-CPU Windows machine, with 3 torch threads:
- Training: 68 min (3 seeds).
- Corrupting and scoring 30 shifted sets: 19 min.
- Analysis (B = 1000 bootstrap): 4 min.

No GPU was used.
