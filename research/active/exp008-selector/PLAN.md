# EXP-008 | Q-008 | #49 | 17 December 2026

## Primary test

Pair-weighted signal over walk noise improves mean test accuracy over repeated validation by more than one percentage point in both held-out generators. Reject practical transfer if either simultaneous upper endpoint is below 1 point. Support only if both lower endpoints exceed 1 point. Otherwise unresolved. This is a new test of selecting a depth. EXP-007 studied fixed-depth contrasts. No previous graphs reused or development tuning. The prior draft and issue are motivation only.

## Population and generation

Two held-out populations of 512 vertices. Independent NumPy default_rng seeds 8100..8147 for degree-corrected blocks and 8200..8247 for geometric graphs. One fresh undirected graph, split and noise draw per seed. Conditional estimand for each of these generators, no model selection between populations.

1. Blocks. Independent fair ±1 classes y, independent propensities w uniform [0.5,1.5]. Edge probability 12 w_i w_j (1 - 0.7 y_i y_j)/511, upper triangle mirrored.
2. Geometry. Uniform points on the unit torus in two dimensions. Connect within radius sqrt(12/(511π)). Classes are the sign of sin(4πx) using the first coordinate. Positions and propensities are never given to the learner.

Add unit loops and use symmetric degree normalization P. Keep isolated vertices. Eight iid N(0,1) channels with 0.5 y added to the first. Primary white noise. Secondary spatial condition replaces noise E with PE divided by each row norm of P, preserving marginal variance. Null condition replaces the target with fresh independent fair signs **after** constructing graph and primary features. Keep graph, label mask and evaluation order paired across conditions. No data exclusions. Check duplicate features and hash datasets and ordered split. All inputs are synthetic.

## Decision rules

Sample 32 labels by uniform permutation, no stratification or redraw. Remaining 480 only for scoring. Transductive propagation may use the full graph and features. Candidates k = 0,1,2,4,8. Use the first maximum in this order. For W=P^k, estimate s=y'Wy/n by tr(W)/n plus the sum over ordered distinct observed pairs W_ij y_i y_j divided by nπ₂ where π₂=32·31/(512·511). Rank by |estimate|/sqrt(sum(W² elementwise)/n). No clipping. Compare the signed estimate with full s only after freezing predictions. Also log the full-label score's chosen depth separately from maximum test accuracy over fitted candidates. Neither may select a deployed model.

Ridge regression on each W X with columns centered and scaled on current training subset, unpenalized intercept, unit penalty on sum-of-squares scale, threshold at zero with ties positive. Single-class training predicts that class. Primary comparator selects accuracy over two four-fold passes (split order and one fresh permutation, folds of 8), then refits on all 32. Secondary holdout uses first 24/last 8 with refit. Also include raw, all fixed depths, majority, concatenated [0,1,2] ridge, and a crude homophily rule choosing 1 if over half the observed non-loop edges join like classes, 0 otherwise including no edges. Equal label budgets, report cost and unequal capacities. Tests must establish hidden-label invariance, reconstruction of the signed estimate on enumerated masks, split integrity and one-class behavior.

## Inference

For each primary family estimate paired test accuracy gain in percentage points against repeated CV with a two-sided 97.5% t interval (df 47, Bonferroni family 95%). Sensitivity percentile bootstrap at the same levels over 20,000 whole paired seeds using rng 9123 per family. Approximate half-width 1.67 points at assumed paired SD 5 points, with about 80% marginal power for a true gain around 3.3 points against the margin. Small effects can remain unresolved. Secondary contrasts, controls, frequency of choices, bias, RMSE and regret are descriptive. Test predictions locked before full-label diagnostics. Abort and document any failure. One CPU process, ten minutes, no replacements. Register all cells and primary per-seed metrics in lab.registry.

Specialist AI design criticism flagged nonlinear selection bias, dependence between nodes, and invalid pair inclusion probabilities under class-stratified resampling. To isolate the selector from the classifier, all selectors use the same final ridge fits.
