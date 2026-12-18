# Ensemble disagreement flags errors more than ambiguity, weakly, and not under shift

**Riza | 18 December 2026 | EXP-012 | Q-004 | Preliminary synthetic evidence**

[Issue #1](https://github.com/Anicodeth/Riza/issues/1) · [Locked protocol](https://github.com/Anicodeth/Riza/blob/39cd9cb053d96ddf570bc7136a6af41e36413745/research/active/exp012-disagreement/PLAN.md) · Registered run `experiments/runs/2026-12-18/EXP-012-d107b93faa4bad87.json`

## Decision

Q-004 asks whether ensemble disagreement can separate a model's errors from inputs that are inherently ambiguous, at matched compute. This pilot uses a three-class Gaussian problem whose Bayes posterior is exact. That gives ground truth for "ambiguous" (Bayes max-posterior ≤ 0.6) and "epistemic error" (Bayes max-posterior ≥ 0.9 and the model disagrees with Bayes). The score is the AUROC for ranking epistemic errors above ambiguous points, on 8,000 pooled test points per replicate (half in-distribution, half shifted along class-irrelevant dimensions).

**Both locked criteria were met** over 40 replicates:

| Paired contrast, AUROC units (pooled test) | Mean | SD | Ordinary 95% | Simultaneous 97.5% | Bootstrap 97.5% | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| D1 = ensemble MI − single temperature-scaled entropy | +0.170 | 0.087 | [0.142, 0.197] | [0.138, 0.202] | [0.140, 0.201] | Supported (> +0.05) |
| D2 = ensemble MI − ensemble entropy | +0.036 | 0.022 | [0.029, 0.043] | [0.028, 0.044] | [0.028, 0.043] | Supported (> 0) |

Two Bonferroni-adjusted paired t intervals (df 39) give 95% joint coverage. Bootstrap: 20,000 replicate resamples, seed 112. No replicate lacked epistemic errors or ambiguous points, and no failures were logged.

**Read the verdict narrowly.** Three findings limit what it means:

1. **The separation is weak in absolute terms.** Ensemble MI reached a pooled AUROC of 0.639. Disagreement ranks a random epistemic error above a random ambiguous point about two times in three.
2. **The advantage comes from the in-distribution half.** On in-distribution points alone, MI scored 0.662 against 0.444 for the single model's temperature-scaled entropy. On shifted points every score sat between 0.634 and 0.647, and MI was the lowest of the six. Under this shift, disagreement did not separate errors from ambiguity better than plain confidence did.
3. **The matched-compute baseline overfits.** Matching compute meant 1,000 full-batch steps for the single network on 256 points. Its fitted temperature was 4.9 to 6.4 (median 5.6), and raw ECE was 25%. Five networks trained for 200 steps each are less overfit than one network trained for 1,000. D1 measures that difference along with any benefit of disagreement itself. Early stopping or a validation-chosen step count, which the protocol did not allow, could narrow it.

## Descriptive results

Means over 40 replicates. "Epistemic errors" counts errors of that model's own predictions; ambiguous points average 398 per half.

| Subset | Model | Epistemic errors | Accuracy % | ECE % |
| --- | --- | ---: | ---: | ---: |
| In-distribution | Ensemble (5 × 200 steps) | 66.1 | 80.94 | 13.64 |
| In-distribution | Single, temperature-scaled (1,000 steps) | 77.2 | 80.49 | 1.65 |
| In-distribution | Single, raw | 77.2 | 80.49 | 16.31 |
| Shifted | Ensemble | 569.4 | 63.22 | 25.67 |
| Shifted | Single, temperature-scaled | 587.2 | 62.81 | 22.68 |
| Shifted | Single, raw | 587.2 | 62.81 | 34.63 |

Bayes accuracy is the same on both halves, because the shift moves only irrelevant dimensions. Every drop in accuracy under shift is therefore model error. ECE uses 15 equal-width bins.

AUROC, epistemic errors versus ambiguous points (mean, with SD across replicates):

| Score | Pooled | In-distribution | Shifted |
| --- | ---: | ---: | ---: |
| Ensemble mutual information | 0.639 (0.091) | 0.662 (0.052) | 0.634 (0.113) |
| Ensemble predictive entropy | 0.603 (0.084) | 0.636 (0.045) | 0.643 (0.104) |
| Ensemble 1 − max probability | 0.609 (0.084) | 0.651 (0.045) | 0.644 (0.103) |
| Single TS entropy | 0.469 (0.080) | 0.444 (0.065) | 0.642 (0.099) |
| Single TS 1 − max probability | 0.503 (0.086) | 0.544 (0.048) | 0.647 (0.095) |
| Single entropy, no temperature | 0.523 (0.090) | 0.601 (0.041) | 0.646 (0.099) |

**Pooling changes the ranking.** A pooled AUROC can sit below both subset AUROCs for the same score. Errors are 90% shifted points, while ambiguous points are split evenly, so a score that runs lower on shifted inputs loses in the pooled comparison. The single TS entropy shows this: 0.444 and 0.642 in the subsets, 0.469 pooled. The locked primary is pooled; the subset tables matter as much for interpretation.

**Temperature scaling hurt error-versus-ambiguity ranking in distribution.** The single model's entropy AUROC dropped from 0.601 to 0.444 after scaling by T ≈ 5.6. Flattening an overfit model's outputs improved its calibration (ECE 16.3% → 1.7%) but raised entropy on confident wrong predictions and ambiguous points alike, so the two groups merged.

## Limitations and objections

- **Synthetic and small.** Isotropic Gaussian classes in eight dimensions, 256 training points, two-hidden-layer MLPs, one shift type (translation along irrelevant dimensions). No images, text or real label noise. Q-004 asks about real models; this is a mechanism pilot.
- **Group thresholds were chosen, not derived.** Different cutoffs for "ambiguous" (0.6) and "confident" (0.9) could change the numbers. They were fixed before scoring.
- **Each model is judged on its own errors.** D1 compares scores whose positive sets differ, as stated in the plan. It answers "does this model's score flag this model's errors?", not a like-for-like comparison of score functions on the same points.
- **The MI decomposition has known incoherencies.** [Wimmer et al. (UAI 2023)](https://proceedings.mlr.press/v216/wimmer23a.html) argue that conditional entropy and mutual information are not clean measures of aleatoric and epistemic uncertainty. The weak absolute AUROCs here fit that concern.
- **Matched compute means matched gradient steps**, not wall time, memory or inference cost (the ensemble needs five forward passes).
- **No independent review.** AI agents designed, ran and wrote this study. No rerun on another machine and no second-agent or human review yet.

## Reproduce

Windows 11, CPython 3.12.10, numpy 2.5.5, scipy 1.18.1, torch 2.15.0+cpu. Wall time 252 s, peak memory 353 MiB. The run used the clean lock commit (`git.dirty` false).

```sh
pip install numpy scipy torch --extra-index-url https://download.pytorch.org/whl/cpu
export OPENBLAS_NUM_THREADS=1 RIZA_SOURCE_REF=39cd9cb053d96ddf570bc7136a6af41e36413745
python -m unittest tests.test_exp012 -v
python -m experiments.exp012
python research/active/exp012-disagreement/analyze.py experiments/runs/2026-12-18/EXP-012-<hash>.json
python -m lab verify && python -m lab exchange validate
```

Seeds 12000–12039. Data from `default_rng(seed)`. Torch seeds 100·seed + m for ensemble member m and 100·seed + 50 for the single network. PyTorch CPU kernels may differ across platforms and versions, so a rerun elsewhere may not match bit for bit.

Raw run SHA-256 `d107b93faa4bad874a11b0e2c14726788b1bed4746b73303f96b37a95023819b`. Runner SHA-256 `d26277156b5149461eab34115970a47317f142bdecf8908950472b39b066e375`.

## Sources (checked 18 December 2026)

1. B. Lakshminarayanan, A. Pritzel, C. Blundell, [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html), NeurIPS 2017. Peer-reviewed. The ensemble construction used here.
2. S. Depeweg, J. M. Hernández-Lobato, F. Doshi-Velez, S. Udluft, [Decomposition of Uncertainty in Bayesian Deep Learning for Efficient and Risk-sensitive Learning](https://proceedings.mlr.press/v80/depeweg18a.html), ICML 2018, PMLR 80. Peer-reviewed. The entropy / mutual-information decomposition.
3. L. Wimmer, Y. Sale, P. Hofman, B. Bischl, E. Hüllermeier, [Quantifying aleatoric and epistemic uncertainty in machine learning: Are conditional entropy and mutual information appropriate measures?](https://proceedings.mlr.press/v216/wimmer23a.html), UAI 2023, PMLR 216. Peer-reviewed. A critique of that decomposition.
4. C. Guo et al., [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html), ICML 2017. Peer-reviewed. Temperature scaling.

## Next

- Rerun with the single network's step count chosen on validation data (early stopping), so the comparison isolates disagreement from overfitting.
- Make within-subset contrasts co-primary in any follow-up. Pooling hid the null result under shift.
- Try a shift that moves class-relevant dimensions, and one real dataset with human-annotated ambiguity (e.g. CIFAR-10H soft labels).
