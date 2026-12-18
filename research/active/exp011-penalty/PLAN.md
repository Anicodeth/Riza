# EXP-011 | 18 December 2026 | Q-008 | #63

EXP-010 found that train-SD scaling, not centering, carried most of the depth reversal. Scaling centered features by training SD s_j with a unit penalty equals a raw-space penalty diag(s_j²). This study asks whether one scalar penalty, matched to the mean training variance, recovers the standardized readout at fixed depth four, or whether a per-feature penalty is needed. All decisions below are locked before any scoring.

## Hypothesis

On isotropic variable-degree blocks at fixed depth four, a raw ridge with scalar penalty λ = mean_j s_j² is within ±1 accuracy point of the diagonal penalty diag(s_j²) and beats the unit raw penalty by more than 2 points.

## Data: penalty-v1

New seeds only, never used in EXP-006..EXP-010. 512 vertices, ±1 labels, the four EXP-010 generators reused unchanged (`experiments.exp010.draw`).

- B, variable-degree blocks: seeds 11100..11179 (80). Primary population.
- R, regular blocks: seeds 11200..11279 (80).
- G, variable geometry: seeds 11300..11379 (80).

Two feature conditions per draw, from the same draw:

- iso: the EXP-010 features, eight standard Gaussian columns with 0.5y added to the first.
- aniso: the same matrix with column j multiplied by c_j, where c is 10^linspace(−1, 1, 8) permuted by `default_rng([seed, 7])`. The signal column's scale therefore varies across draws.

32 labeled vertices, 480 test, split from `draw`. Transductive propagation W=P^k, k ∈ {0,1,2,4,8}, plus 0/1/2 concatenation ("mixed").

## Readouts

s_j² is the training population variance of column j, with exact zeros replaced by one wherever it is used. All arms subtract the training-row feature mean (statistics recomputed inside every fit, including every CV fold) and fix the intercept at the training-label mean, which equals a free intercept. Loss is sum of squares, threshold at zero, positive ties.

1. raw-unit: Λ = I.
2. raw-meanvar: Λ = (mean_j s_j²) I.
3. raw-diag: Λ = diag(s_j²).
4. std-unit: divide by s_j, Λ = I. Must equal raw-diag logits to 1e-8 (unit test and a runtime check on every fit; a violation is logged as a failure).
5. cv-scalar: Λ = c·(mean_j s_j²) I, c ∈ {4⁻³,…,4³}, chosen per graph, depth and condition by repeated four-fold CV on the 32 labels (two passes, ordered then permuted, as EXP-010). Ties go to the larger c.

Depth selection by the same repeated CV is computed for arms 1–3 and 5 (descriptive). Ties favor shallower depth. Majority baseline recorded.

Per arm, depth and condition, record: test accuracy, condition number of AᵀA+Λ, effective degrees of freedom tr(A(AᵀA+Λ)⁻¹Aᵀ), test margin y·f quantiles (10/50/90) and mean, and representation overlap (test rows equal to a training row at 12 decimals). Also record the EXP-010 adjusted full-label diagnostic D's depth choice and the depth-4 accuracy versus D's choice, to test whether a constant-depth policy matches the oracle diagnostic's gains (descriptive).

## Decision (B, iso, depth 4 only)

Per graph, paired differences in percentage points over 80 graphs:

- E = acc(raw-meanvar) − acc(raw-diag). Equivalence band [−1, +1].
- S = acc(raw-meanvar) − acc(raw-unit). Threshold +2.

Two-sided 97.5% paired t intervals (df 79), Bonferroni for 95% joint coverage. 

- E: equivalent if both bounds lie inside [−1, +1]; not equivalent if the interval lies entirely outside the band; otherwise unresolved.
- S: supported if the lower bound exceeds +2; rejected if the upper bound is below +2; otherwise unresolved.

The hypothesis is supported only if E is equivalent and S is supported. It is falsified if either E is not equivalent or S is rejected. Report ordinary 95% intervals and 20,000 paired bootstrap draws (seed 111) as sensitivity. All other cells, aniso, R, G, cv-scalar, depth selection and diagnostics are descriptive.

Prior assumption for power: paired SD 3 points on E gives a 97.5% half-width of about 0.77 points at n=80.

## Compute and records

One CPU process, `OPENBLAS_NUM_THREADS=1`, 30-minute budget. Run through `lab.registry` as EXP-011; any failed seed is noted, not replaced. Previous experiments and the website are untouched. Results go to a separate draft PR.
