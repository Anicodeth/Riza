# EXP-010 | 17 December 2026 | Q-008 | #56

On degree-corrected blocks, replacing the noise denominator reduces full-label depth regret by more than 2 accuracy points under centered scaled ridge and more than under uncentered scaled ridge. For each criterion reject if simultaneous upper bound below threshold, support if lower bound above, else unresolved. Require both for mechanism support. This is a full-label diagnostic prompted by EXP-008, not a deployable selection rule. All decisions below locked before scoring.

## Synthetic data center-v1

64 new seeds per population. 512 vertices each, ±1 labels, mean degree approximately 12 before unit loops. Use NumPy default_rng. No tuning, replacements or graph rejection.

- B (10100..10163) variable-degree blocks. Independent fair labels and independent w uniform [0.5,1.5]. Sample independent unordered edges with probability 12 w_i w_j (1 − 0.7 y_i y_j)/511.
- R (10200..10263) regular blocks. Two 256-node cycles (one per class), with 10 random distinct cyclic shifts linking opposite classes symmetrically. Degree 12, every node has 10 opposite-class neighbors.
- G (10300..10363) variable geometry. Uniform unit square torus, radius sqrt(12/(511π)), classes from sign of sin(4πx).
- L (10400..10463) regular geometry. Fixed ring, six closest nodes per side, four equal alternating class arcs. Replication covers only noise and splits. Controls differ in more than degree, so cross-family comparisons are descriptive.

Use symmetric degree normalization P after loops. X is eight independent standard Gaussian features with 0.5y added to the first. First 32 in a uniform permutation are labeled, 480 test. Transductive features and adjacency, train-only statistics and class information. No identifiers, coordinates or propensities in the learner. Hash generated arrays, split, predictions. Count test rows matching a training representation (round to 12 decimals) at each depth, retain and disclose. Unit tests cover intercept invariance and hidden labels.

## Readouts

Compute WX with W=P^k at k = 0,1,2,4,8. Fit ridge (sum loss plus unit L2, no automatic intercept) on all four combinations of training-mean feature subtraction and scaling by training population SD (replace exact zeros by one). Subtract training label mean from targets and add it back to prediction in all four. This fixes intercept in the transformed space. With feature centering this equals a free-intercept fit. Compare with zero intercept on the two scaled arms, using raw targets. Threshold at zero with positive ties. Lock all predictions before any full-label score or test comparison. Standard centered scaled readout also includes 0/1/2 concatenation, majority, and repeated four-fold validation (two passes, ordered then reshuffled, statistics fit inside each fold, best aggregate accuracy refit on 32). Tie-break toward shallower depths throughout.

## Mechanism diagnostics

Let C subtract the train-row mean, V=CW. Score baseline A by |yᵀWy|/(sqrt(n) ||W||F). For D change denominator to sqrt(n)||V||F. For J also replace numerator by |yᵀVy|. Flag any matrix denominator norm below 1e-12 and stop. Node-wise comparison M averages Φ(±0.5 y_i (Vy)_i / ||V_i||) over all vertices, choosing one global orientation maximizing the mean, floor row norms at 1e-12. Check mean test-row variance ||V_test||F²/480 against 64 independent Gaussian probes per graph and depth (same probes across depths, independent RNG). Record ratio, no rejection by Monte Carlo error. Full-label scores only evaluate the mechanism after the predictive phase. Do not estimate a new score from the test results.

## Decision

Regret = best single-depth test accuracy on a graph minus accuracy of chosen depth for the same readout. For B only, primary reduction g is accuracy(D) minus accuracy(A) in percentage points under centered scaled ridge. Interaction is g minus the same contrast under uncentered scaled ridge. Use two paired two-sided 97.5% t intervals over graphs, df 63, targeting 95% simultaneous coverage. Thresholds are +2 and 0 respectively. Report ordinary 95% intervals too and 20,000 paired bootstrap draws (seed 103) for sensitivity. Include unchanged choices as zeros. At assumed paired SD 8 points the simultaneous half-width is about 2.3 points with approximate 80% power at 3.15 points above threshold. No prior data used to fit test parameters. Other cells, choices, regret, overlap, scaling and zero-intercept checks descriptive only. One CPU process, 15 minutes, record any failure through lab.registry. No website updates.
