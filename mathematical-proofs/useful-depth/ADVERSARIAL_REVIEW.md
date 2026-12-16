# Adversarial review of the useful-depth program (self-review, same agent)

**Caveat up front:** this review was written by the agent that wrote the theory, after switching roles. By the lab's rules it is **not** independent review and does not raise any evidence status. Artifact: `experiments/runs/2026-12-16/EXP-006-cd8f0766075662a1.json`. Wall time was 2149 s on a shared 8-core CPU (2 torch threads). Code hashes in the artifact match the committed `usefuldepth.py` and `exp006.py`.

## A. What EXP-006 measured

### CSBM grid
24 cells: n ∈ {500, 2000}, d̄ ∈ {6, 20}, γ ∈ {0.3, 0.6}, s ∈ {0.5, 1, 2}. Each cell uses 6 graphs × 6 feature draws, depths L = 0..32, and a 1-D logistic readout trained on a random 50% of nodes.

| Best-depth predictor | Inputs | Hit (in one-SE set of trained-readout accuracy) | mean abs(ΔL★) |
|---|---|---|---|
| node-exact (Theorem B) | realized graph, true labels, true SNR, oracle threshold | **23/24** | 0.29 |
| exact J (Theorem A) | realized graph, true labels, true SNR | 20/24 | 0.88 |
| floor-refined J | same | 20/24 | 0.88 |
| mean-field (§5, no graph) | n, d̄, γ, s only | 14/24 | 1.29 |
| closed form (Prop. D, r = R_edge) | n, d̄, γ, s only | 2/24 | 7.38 |
| gap-only (label := λ₂ eigvec) | realized graph, true SNR | 7/24 | 9.79 |

Accuracy-curve agreement (mean absolute error over L = 0..32, per cell):

| Prediction | median MAE | max MAE |
|---|---|---|
| node-exact | 0.010 | 0.023 |
| floor-refined | 0.017 | 0.147 |
| Gaussian-equivalent Φ(√J) | 0.027 | 0.149 |

Theorem A vs Monte Carlo (ratio of means):
* On the J scale, the median of per-cell max relative error at L ≤ 8 is 0.09 and the max is 0.96.
* On the bounded R² = J/(1+J) scale, the median abs difference at L ≤ 8 is 0.013 and the max is 0.070. Over all L the max is 0.23.

### Counterexample cells

| Cell | What happened |
|---|---|
| heterophily γ = −0.6 | node-exact hits (L★ = 4) |
| disconnected (q = 0, 2 components) | accuracy saturates at 1.0, so the one-SE set is {4,…,11+}; Prop. D returns ∞ and gap-only returns 32 |
| bipartite without self-loops | saturates at 1.0, parity effects invisible |
| uncentered features | node-exact and exact J hit (L★ = 3); gap-only says 16, Prop. D says 31 |

### Planetoid
Linear SGC: multinomial logistic regression on Â^L X, with depths {0,…,6,8,…,64}, 5 random 60/20/20 splits plus the public split, and weight decay chosen on validation.

| Dataset | Observed L★ (one-SE set) | Public-split L★ | white | colored | realized | gap-only | Spearman(curve, observed): white / gap |
|---|---|---|---|---|---|---|---|
| Cora | 3 ({2..5}) | 2 | **4 ✓** | 4 ✓ | 4 ✓ | 24 ✗ | 0.95 / −0.44 |
| Citeseer | 2 ({2,3}) | 3 | **2 ✓** | 0 ✗ | 2 ✓ | 24 ✗ | 0.98 / −0.50 |
| Pubmed | 2 ({2}) | 4 | **2 ✓** | 0 ✗ | 0 ✗ | 64 ✗ | 0.73 / −0.99 |

## B. Attacks, and what was done about them

1. **The Monte Carlo check of Theorem A is close to tautological.** Theorem A is an *identity* given Lemma 2. Matching the ratio-of-means MC only checks the code, not any modelling claim.
   *What was done:* the real check is the exact-rational verification (240 instances, `FORMALIZATION.md`), plus a 4000-draw test in `tests/`. The artifact's MC uses only 36 draws per cell, and J = R²/(1−R²) amplifies noise when R² is near 1. That explains the 0.96 relative error, which shrinks to ≤ 0.07 on the R² scale. *Remaining:* the large-L discrepancy (up to 0.23 in R²) reflects that the floor noise has one degree of freedom per component, so 36 draws estimate its variance poorly. The artifact MC is **underpowered** and should not be cited as strong confirmation.

2. **The CSBM best-depth agreement is partly guaranteed.** Node-exact computes the exact expected accuracy of the same 1-D model the classifier sees, with the oracle threshold. The only things it can miss are learned-vs-oracle threshold effects and test-split noise. So 23/24 mostly shows that a trained 1-D logistic readout reaches near-oracle thresholds.
   The **genuinely a-priori predictors are weak**: mean-field 14/24, closed form 2/24.
   *What was done:* stated explicitly here and in `PROGRAM.md` (H2 wording). *Remaining:* an a-priori predictor that works on sparse graphs (d̄ = 6) does not exist yet.

3. **The Gaussian-equivalent accuracy is wrong on sparse graphs.** The pooled-variance J undercounts accuracy at depth. At d̄ = 6, γ = 0.6, the trained readout peaks at L★ = 6–11 while argmax J says 4–5. *Cause:* node values are heavy-tailed mixtures (degree heterogeneity), and the floor noise has few degrees of freedom.
   *Fixed* by Theorem B (node-exact; MAE 0.010 vs 0.027 median). The fix also shows that **Theorem A's J is a lossy summary** for sparse, degree-heterogeneous graphs. It is exact as a Fisher ratio, but the Fisher ratio is not accuracy.

4. **Prop. D overestimates L★ systematically** (e.g. 27–32 vs 2–11 at d̄ = 6; 5–8 vs 2–6 at d̄ = 20). This was anticipated in THEORY D5: the r^{2L} ansatz with r = R_edge ignores the L^{-3/2} moment decay and the small-L regime. *Remaining:* Prop. D should be read as a **scaling statement** (log n numerator, weak SNR dependence, κ → 0 ⇒ ∞), not as a calibrated predictor. Its consistency with Wu et al.'s rate is not independent evidence, because the rate is built into the ansatz.

5. **Heterophily claim in the first draft was wrong.** The draft said self-loops force L★ = 0 under heterophily. EXP-006 contradicts this at d̄ = 20 (L★ = 4). *Fixed* in THEORY §6.1.

6. **The Planetoid "win" for the white predictor may be luck plus forking paths.**
   * No primary predictor was designated before running. Three label-spectral variants were reported, and the one that hits 3/3 (white) is the *least* faithful model of real features.
   * The supposedly more faithful variants fail on at least one dataset: realized misses Pubmed and colored misses Citeseer and Pubmed.
   * Likely cause: the theory is scalar, along a fixed L = 0 one-vs-rest mean-difference direction, while the trained readout re-fits a d-dimensional direction at every depth. Propagation changes which direction is best, which the scalar curves cannot see.
   * *Remaining:* this is the most serious open problem. Before any claim, the next experiment must (i) pre-register one primary predictor and (ii) use a multi-dimensional (LDA / Fisher-trace) version of Theorem A. Until then H3 stays **Preliminary on 3 datasets with a post-hoc-favourable choice**.

7. **The gap-only baseline is our own construction, not a published method.** "Label := λ₂ eigenvector of the largest component" is a strawman-prone instantiation. Manir & Oates (2025) use the Fiedler value differently (empirical sweet-spot ranges, not an argmax depth rule). So "label spectrum beats the gap" means *beats this gap-only rule*. *Remaining:* include their actual procedure in UD-003.

8. **The predictors are oracles.** All Planetoid theory curves use all labels (ρ, S², the class-mean direction). This is diagnostic, not deployable. H4 (20 labels per class) is untested, and the observed public-split optima (2, 3, 4) differ from the 60%-split optima (3, 2, 2), so the label-scarce regime behaves differently.

9. **The analysis pipeline was adjusted after seeing results.** Two changes:
   * The SGC feature scaling was changed from column standardization to global RMS scaling. The trigger was that the quick run gave accuracies far below published SGC numbers (Cora public L=2: 0.66 vs about 0.81). The change was made after seeing only the L ≤ 4 smoke-run curves, before the full run, and it brings Cora public L = 2 to 0.808.
   * The node-exact predictor was added after seeing the first (aborted) run's sparse-cell mismatch.

   Both changes are disclosed here. They mean the CSBM node-exact hit rate is *not* a pre-registered result.

10. **Counterexample cells were badly designed.** The disconnected and bipartite cells were so easy that accuracy saturates at 1.0, so best depth is ill-defined and the cells test nothing about parity or λ = −1. *Remaining:* rerun at s ≤ 0.5 and lower d̄.

11. **Hidden assumptions in Theorem A.**
    * The label vector is binary. Multi-class needs one-vs-rest, and the aggregation (prior-weighted R²) was a design choice.
    * Features are scalar along the oracle direction; there is no estimation error.
    * f = μ·P y (centered class means). The general matrix form covers offsets, but the clean spectral statement does not.
    * Ratio of expectations: J ≠ E[J] when noise has few degrees of freedom (point 1).
    * Hutchinson traces (64 probes) were used for Pubmed's white curve, adding noise that is not propagated into a CI.

12. **Statistical reporting gaps.** The one-SE set uses SE over 36 curves that share 6 graphs, so it is not independent and the SE is optimistic. Bootstrap CIs in the artifact are over curves, not over graphs. The Planetoid one-SE set uses only 5 splits.

13. **Provenance hashes depended on line endings.** EXP-006 ran on Windows from CRLF working-copy files, while the repository stores LF (`.gitattributes: eol=lf`). The artifact's `experiment_code_sha256` and `core_code_sha256` are therefore hashes of the *CRLF rendering* of the committed code. Converting the committed blobs to CRLF reproduces them exactly; this was checked, and the LF blob hashes are recorded in the registry note. The artifact itself is immutable and was not edited. The registry sha256 is over the LF bytes stored in git (`python -m lab verify` passes). *Fixed for future runs:* `exp006.py` now hashes LF-normalized bytes and writes artifacts with LF line endings.

## C. Net assessment
* **Theorem A and Theorem B:** correct as identities, by exact checks and by MC with enough draws. Usefulness: B is a sharp *explanatory* tool on CSBM. A's J is a lossy accuracy proxy on sparse graphs.
* **A-priori depth prediction from (n, d̄, γ, s):** weak. Mean-field gets 14/24 and the closed form is badly calibrated.
* **Real graphs:** an encouraging but fragile signal. The label-spectral curves correlate with observed SGC accuracy (Spearman 0.73–0.98), while the gap-only rule is anti-correlated (−0.44 to −0.99) and predicts depths of 24–64. Three datasets, oracle labels and a post-hoc choice among variants mean this is **Preliminary**, not "Experimentally supported".
