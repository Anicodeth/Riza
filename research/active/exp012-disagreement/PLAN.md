# EXP-012 | 18 December 2026 | Q-004 | #1

Q-004 asks whether ensemble disagreement can tell errors apart from ambiguity at matched compute. On real data the ambiguity of a point is unknown, so this pilot uses a synthetic problem whose Bayes posterior is exact. All decisions below are locked before any study seed is scored.

## Hypothesis

On a three-class Gaussian problem, the mutual information of a five-member MLP ensemble ranks epistemic errors above ambiguous points better than (a) the temperature-scaled entropy of one MLP trained for the same total number of steps, by more than 0.05 AUROC, and (b) the ensemble's own predictive entropy.

## Data: ambig-v1

New seeds 12000..12039 (40 replicates), never used before. Per replicate, `numpy.random.default_rng(seed)` draws, in this order:

- train n=256, validation n=1000, in-distribution test n=4000, shifted test n=4000.
- Labels uniform on {0,1,2}. x ~ N(μ_y, I₈) with μ_c = 2e_c (c in dims 0..2).
- Shifted test adds +3 to dims 3..7. Those dims carry no class information, so the Bayes posterior is unchanged by the shift.

Bayes posterior: p*(c|x) = softmax_c(2x_c), since all μ_c have equal norm. Ambiguity is 1 − max_c p*(c|x).

The validation set is labeled, in-distribution and used only to fit the single model's temperature. Test labels are used only for scoring.

## Models

MLP 8-64-64-3 with ReLU, float64, cross-entropy, Adam (lr 1e-2, weight decay 1e-4), full batch, PyTorch default initialization.

- Ensemble: 5 members × 200 steps, torch seed 100·seed + m for member m.
- Single: one network × 1000 steps (the same total number of gradient steps), torch seed 100·seed + 50. Temperature T fitted by minimizing validation NLL over log T ∈ [−3, 3] (bounded scalar search).

## Groups and scores (pooled test, 8000 points)

- Ambiguous: max_c p*(c|x) ≤ 0.6.
- Epistemic error for model F: max_c p*(c|x) ≥ 0.9 and argmax of F ≠ argmax of p*. F is the ensemble mean for ensemble scores and the temperature-scaled single network for single scores.
- Score AUROC: probability that a random epistemic error has a higher score than a random ambiguous point (ties count one half).

Scores: ensemble mutual information H(p̄) − mean_m H(p_m) (disagreement), ensemble predictive entropy H(p̄), single-model temperature-scaled entropy (primary baseline). Descriptive only: ensemble and single 1 − max probability, single entropy without temperature, accuracy and 15-bin ECE per model, all split into ID and shifted subsets.

If a replicate has no epistemic errors for a model, that model's AUROC is missing; the run logs a failure note, and the replicate drops out of contrasts that need it. The count is reported.

## Decision

Paired over replicates, in AUROC units:

- D1 = AUROC(ensemble MI) − AUROC(single TS entropy). Supported if the lower bound exceeds +0.05; rejected if the upper bound is below +0.05; otherwise unresolved.
- D2 = AUROC(ensemble MI) − AUROC(ensemble entropy). Supported if the lower bound exceeds 0; rejected if the upper bound is below 0; otherwise unresolved.

Two-sided 97.5% paired t intervals (Bonferroni, 95% joint). The hypothesis is supported only if both are supported. Ordinary 95% intervals and 20,000 replicate bootstrap draws (seed 112) are sensitivity checks. Everything else is descriptive.

Note: D1 compares scores whose positive sets differ (each model's own errors). That is the operational question ("does this model's score flag this model's errors, not ambiguity?"), not a like-for-like comparison of score functions on the same points.

## Compute and records

One CPU process, `OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(2)`, 30-minute budget. Run through `lab.registry` as EXP-012. Results go to a separate draft PR. Website and earlier experiments are untouched.
