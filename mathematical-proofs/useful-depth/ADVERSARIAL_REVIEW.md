# Adversarial review of the useful-depth program (self-review, same agent)

**Caveat up front:** this review was written by the agent that wrote the theory, after switching roles. By the lab's rules it is **not** independent review and does not raise any evidence status.

**Current artifact:** `experiments/runs/2026-12-16/EXP-006-98fa1d125915d00a.json` (registry record, status `completed`, git commit `31affa1`, `dirty: false`, wall 3320 s on a shared 8-core CPU).
**Superseded artifacts:** `EXP-006-8b691fd437fcde2b.json` and `EXP-006-cd8f0766075662a1.json`. Both are kept because the registry is append-only. See §D for why each was superseded.

## A. What EXP-006 measured

### CSBM grid
24 cells: n ∈ {500, 2000}, d̄ ∈ {6, 20}, γ ∈ {0.3, 0.6}, s ∈ {0.5, 1, 2}. Each cell uses 6 graphs × 6 feature draws, depths L = 0..32, and a 1-D logistic readout trained on a random 50% of nodes. The one-SE set uses a **cluster-by-graph SE**: the sd of the 6 graph-level mean curves divided by √6.

| Best-depth predictor | Inputs | Hit (in one-SE set), superseded iid SE | **Hit, cluster-by-graph SE** | Exact argmax match | mean abs(ΔL★) |
|---|---|---|---|---|---|
| node-exact (Theorem B) | realized graph, true labels, true SNR, oracle threshold | 23/24 | **24/24** | 19/24 | 0.29 |
| exact J (Theorem A) | realized graph, true labels, true SNR | 20/24 | 20/24 | 16/24 | 0.88 |
| floor-refined J | same | 20/24 | 20/24 | 16/24 | 0.88 |
| mean-field (§5, no graph) | n, d̄, γ, s only | 14/24 | **15/24** | 12/24 | 1.29 |
| closed form (Prop. D, r = R_edge) | n, d̄, γ, s only | 2/24 | 2/24 | 2/24 | 7.38 |
| gap-only (label := λ₂ eigvec) | realized graph, true SNR | 7/24 | 7/24 | 3/24 | 9.79 |

What changed. The data are identical to the superseded run: the main RNG stream was deliberately kept the same, all 24 empirical L★ are unchanged, and so are all predictions. Only the one-SE sets changed, because the cluster SE is wider. Mean set size went from 2.00 to 2.29 depths. Four cells' sets grew:

| Cell (n, d̄, γ, s) | Old set | New set |
|---|---|---|
| (500, 6, 0.6, 1.0) | {6..10} | {5..12} |
| (500, 20, 0.3, 0.5) | {4} | {3, 4} |
| (2000, 6, 0.6, 1.0) | {6, 7} | {6, 7, 8, 10} |
| (2000, 20, 0.6, 1.0) | {4..6} | {4..7} |

That turned one node-exact miss (prediction 8 in cell (2000, 6, 0.6, 1.0)) and one mean-field miss into hits. Wider sets make the hit criterion *more lenient*, so the exact-match column is reported as the stricter metric.

Accuracy-curve agreement. MAE is the mean over L = 0..32 of |mean-over-graphs observed − mean-over-graphs prediction|. The 95% CI is a graph-level bootstrap of that *same* statistic (2000 replicates).

| Prediction | median MAE | max MAE |
|---|---|---|
| node-exact | 0.011 | 0.023 |
| floor-refined | 0.017 | 0.147 |
| Gaussian-equivalent Φ(√J) | 0.027 | 0.149 |

Example: cell (500, 6, 0.3, 0.5) has node-exact MAE 0.0134 with CI [0.0093, 0.0186]. The superseded artifact paired the same MAE with an interval for a different estimand, [0.0316, 0.0379]. For 22 of 24 cells the point estimate lies inside its percentile interval. The other 2 reflect the upward bias of bootstrapping an absolute value near 0.

Theorem A vs Monte Carlo (ratio of means), on the bounded R² = J/(1+J) scale: median of per-cell max abs difference at L ≤ 8 is 0.013, max 0.070. On the J scale the relative error can look large (up to 0.96) because J = R²/(1−R²) amplifies noise near R² = 1.

### Counterexample cells (cluster SE)

| Cell | Empirical L★ (one-SE set) | Notes |
|---|---|---|
| heterophily γ = −0.6 | 4 ({4,5,6}) | node-exact 4 ✓ |
| disconnected (q = 0) | 4 ({4..13}) | accuracy saturates at 1.0, so this tests little; Prop. D returns ∞ |
| bipartite without self-loops | 4 ({4,6,…,22}) | saturated; parity untested |
| uncentered features | 3 ({3,4}) | node-exact 3 ✓, gap-only 16 ✗, Prop. D 31 ✗ |

### Planetoid
Linear SGC: multinomial logistic regression on Â^L X, with depths {0,…,6,8,…,64}, 5 random 60/20/20 splits plus the public split, and weight decay chosen on validation. This part is unchanged from the superseded run: same code path, and the SE is across the 5 splits.

| Dataset | Observed L★ (one-SE set) | Public-split L★ | white | colored | realized | gap-only | Spearman(curve, observed): white / gap |
|---|---|---|---|---|---|---|---|
| Cora | 3 ({2..5}) | 2 | **4 ✓** | 4 ✓ | 4 ✓ | 24 ✗ | 0.95 / −0.44 |
| Citeseer | 2 ({2,3}) | 3 | **2 ✓** | 0 ✗ | 2 ✓ | 24 ✗ | 0.98 / −0.50 |
| Pubmed | 2 ({2}) | 4 | **2 ✓** | 0 ✗ | 0 ✗ | 64 ✗ | 0.73 / −0.99 |

## B. Attacks, and what was done about them

1. **The Monte Carlo check of Theorem A is close to tautological.** Theorem A is an *identity* given Lemma 2. Matching the ratio-of-means MC only checks the code, not any modelling claim.
   *What was done:* the real check is the exact-rational verification (240 instances, `FORMALIZATION.md`), plus a 4000-draw test in `tests/`. The artifact's MC uses only 36 draws per cell, and J = R²/(1−R²) amplifies noise when R² is near 1. That explains the 0.96 relative error, which shrinks to ≤ 0.07 on the R² scale. *Remaining:* the large-L discrepancy (up to 0.23 in R²) reflects that the floor noise has one degree of freedom per component, so 36 draws estimate its variance poorly. The artifact MC is **underpowered** and should not be cited as strong confirmation.

2. **The CSBM best-depth agreement is partly guaranteed.** Node-exact computes the exact expected accuracy of the same 1-D model the classifier sees, with the oracle threshold. The only things it can miss are learned-vs-oracle threshold effects and test-split noise. So 24/24 (19/24 exact matches) mostly shows that a trained 1-D logistic readout reaches near-oracle thresholds.
   The **genuinely a-priori predictors are weak**: mean-field 15/24 (12 exact), closed form 2/24.
   *What was done:* stated explicitly here and in `PROGRAM.md` (H2 wording). *Remaining:* an a-priori predictor that works on sparse graphs (d̄ = 6) does not exist yet.

3. **The Gaussian-equivalent accuracy is wrong on sparse graphs.** The pooled-variance J undercounts accuracy at depth. At d̄ = 6, γ = 0.6, the trained readout peaks at L★ = 6–11 while argmax J says 4–5. *Cause:* node values are heavy-tailed mixtures (degree heterogeneity), and the floor noise has few degrees of freedom.
   *Fixed* by Theorem B (node-exact; MAE 0.011 vs 0.027 median). The fix also shows that **Theorem A's J is a lossy summary** for sparse, degree-heterogeneous graphs. It is exact as a Fisher ratio, but the Fisher ratio is not accuracy.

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

12. **Statistical reporting gaps.** *Fixed after PR review:*
    * The one-SE sets now use a cluster-by-graph SE. Previously the SE treated 36 curves sharing 6 graphs as independent, which made it optimistic.
    * MAE CIs now bootstrap the reported estimand by resampling graphs. Previously they bootstrapped per-curve MAE, a different and larger quantity.

    *Remaining:* 6 clusters per cell give a noisy SE. The Planetoid one-SE set uses 5 splits of one fixed graph, so it captures split variance only.

13. **Provenance hashes depended on line endings.** EXP-006 ran on Windows from CRLF working-copy files, while the repository stores LF (`.gitattributes: eol=lf`). The artifact's `experiment_code_sha256` and `core_code_sha256` are therefore hashes of the *CRLF rendering* of the committed code. Converting the committed blobs to CRLF reproduces them exactly; this was checked, and the LF blob hashes are recorded in the registry note. The artifact itself is immutable and was not edited. The registry sha256 is over the LF bytes stored in git (`python -m lab verify` passes). *Fixed for future runs:* `exp006.py` now hashes LF-normalized bytes and writes artifacts with LF line endings.

14. **Run recording (fixed after PR review).** The superseded run wrote its JSON outside `lab.registry` and was back-filled into the index by hand. EXP-006 now runs inside `Registry.run`, so a crash is recorded as `failed`. One honest gap remains: an operator-aborted re-run (hard-killed to fix the RNG stream, §D) left no record, because a hard kill cannot be caught by the context manager.

15. **Normalization errors in THEORY.md (fixed after PR review).** κ and N_∞ carried a spurious factor n (κ := 1 − n c_C², negative on regular graphs). Theorem B's spectral variance lacked a 1/n on its last term. The code (`degree_floor`, `node_moments`) was correct throughout, so no number changes. New tests pin the corrected forms: N_{2L} → degree floor, floor = 0 on a regular graph, and spectral v_i = row norm of PÂ^L, including 1 − 1/n at L = 0. FORMALIZATION.md and `verify_identities.py` did not encode these formulas.

16. **Catalog id clash.** `knowledge-base/papers.json` id `wu2023` is Wu et al. 2023, "Demystifying Oversmoothing in Attention-Based GNNs", not the non-asymptotic oversmoothing paper (arXiv:2212.10701). The registry record therefore lists only matching catalog ids (`oono2020`, `kipf2017`, `wu2019`, `rusch2023`), and the other references are kept as non-catalog strings in the result.

17. **Plateau claim was over-general (fixed after the second Codex review).** THEORY C(v), D2 and the manuscript said regular graphs (κ = 0) plateau. That is false. Noise on modes that decay more slowly than the label's still drives J_L to 0, as on the self-looped 6-cycle with alternating labels, where J_L = 6S²/(2·4^L+1). *Fixed:* Proposition E (THEORY) / Proposition 5 (manuscript) gives the exact criterion: the label must reach the dominant non-constant modes, with unequal ±Λ mass. Counterexample E.1 is now an exact-rational test, and PROGRAM H5/UD-004, the summary and the publication abstract are qualified. *Numerical caveat found while testing:* `exact_J_curve` computes N_{2L} as tr(Â^{2L})/n − ‖Â^L𝟙‖²/n². When the true N_{2L} is far below the λ = 1 contribution, as on the 6-cycle at L = 60 (≈1e-22 against 1/6), this cancels catastrophically. In EXP-006 the CSBM noise moments stay above the degree floor κ/n ≳ 1e-6, and Planetoid's floor is large because of its many components, so the reported curves are unaffected. A projected computation would be needed for regular graphs at large L.

18. **Theorem B's readout search was incomplete (fixed after the second Codex review).** The "best fixed readout" searched only thresholds at quantiles of the node means and never considered constant classifiers. For imbalanced labels this underestimates the maximum: Codex's 10-node example returned 0.538 instead of 0.9. *Fixed:* `best_fixed_readout` now includes constant classifiers, a variance-aware threshold range [min(m−8sd), max(m+8sd)] and Brent refinement of both orientations. The 10-node case is a test (≥ 0.9). All CSBM cells are balanced. On a test graph the change moved node-exact accuracy by at most 9e-6 and left the argmax unchanged, but that is not a proof for every cell, so EXP-006 was re-run through the registry (§D).

19. **The recursive loop can fool itself.**
    * Each auto-hypothesis is chosen *after* looking at the pooled data (the diagnosis uses all prior cells), so its "support" is exploratory. The proposal is pre-registered relative to the *new* data only.
    * Iteration 2's ρ = 1.0 rests on 4 cells, because the closed form returns ∞ at γ ≥ 0.8.
    * The yield metric rewards finding failures, so the policy will drift toward adversarial designs. That is good for falsification and bad for estimating typical accuracy. Iteration 4's 3/6 node-exact hit rate must not be read as a typical rate.
    * No correction is made for multiple comparisons across iterations.
    * The first loop run crashed (a seed-type bug). It is recorded as `failed` in the registry, and its proposal is kept.

20. **Q-005 had two invalid runs from my own numerical errors.** Both are kept as `partial` records and documented in `Q005_REPORT.md`:
    * Computing N_{2L} as tr/n − ‖Â^L𝟙‖²/n² cancels catastrophically on regular graphs at large L.
    * Computing the λ = 1 weight from eigenvectors leaves a ~1e-16 floor.

    *Fixed:* `noise_moment_spectral` sums the decaying modes term by term and takes the λ = 1 part analytically from `degree_floor`. A test checks a regular cycle at L = 60. The pre-registered protocol and thresholds were not changed between runs. The same cancellation can still affect `exact_J_curve` (which uses `trace_powers`) on regular graphs at very large L, but not EXP-006's reported curves (item 17).

21. **Loop bugs found by the third Codex review (fixed).**
    * *Yield clobbering:* in the sweep branch, `judge_auto` overwrote the yield dictionary with the depth-error list, so the next sweep iteration would crash in `main()` and `policy_state()`. No committed outcome was affected: iterations 2 and 3 predate the policy layer and their yields are recomputed from their records, and iteration 4 used the screen branch. There is now a regression test.
    * *Unrecorded screening:* `design_screen` sampled ~100 candidate graphs outside any registry context. That violates the "record every experiment" rule: a crashed screen left no record, and a finished one kept only the 6 picks and the error distribution. *Fixed:* screening now runs as its own registry run `EXP-006.loop<k>-screen`, with every candidate attached, and the proposal cites that record. *Not fixable retroactively:* iteration 4's 99-candidate screen is not in the registry. Only its picks and predicted-error distribution survive, in `loop/proposals/iter-4.json`. Iteration 4's design choice is therefore not fully reproducible from recorded evidence, though it is reproducible from code and seed.

22. **Stationary-mode tolerance (fourth Codex review, fixed).** `noise_moment_spectral` used `np.isclose(lam, 1, atol=1e-9)` with NumPy's default `rtol=1e-5`. On slowly mixing graphs this treats genuine decaying modes as stationary. For example, a 1,200-node cycle has modes at 0.99999086, and its N_128 came out 0.0406 instead of 0.0423. *Fixed* with `rtol=0`, plus a regression test on that cycle. *Effect on recorded results: none.* The closest non-trivial eigenvalue to 1 over all 15 Q-005 graphs is 8.2e-5 below 1 (the 400-cycle), outside the faulty 1e-5 band. EXP-006 does not use this helper.

## C. Net assessment
* **Theorem A and Theorem B:** correct as identities, by exact checks and by MC with enough draws. Usefulness: B is a sharp *explanatory* tool on CSBM. A's J is a lossy accuracy proxy on sparse graphs.
* **A-priori depth prediction from (n, d̄, γ, s):** weak. Mean-field gets 15/24 (12 exact) and the closed form is badly calibrated.
* **Real graphs:** an encouraging but fragile signal. The label-spectral curves correlate with observed SGC accuracy (Spearman 0.73–0.98), while the gap-only rule is anti-correlated (−0.44 to −0.99) and predicts depths of 24–64. Three datasets, oracle labels and a post-hoc choice among variants mean this is **Preliminary**, not "Experimentally supported".

## D. Superseded artifact (EXP-006-cd8f0766075662a1.json)
Kept, not deleted (the registry is append-only). It was superseded on 2026-12-16 after PR #31 review because:
1. it was produced outside `lab.registry` and back-filled;
2. its one-SE sets used an iid SE over feature draws that share a graph;
3. its MAE CIs targeted a different estimand from the reported MAE;
4. its code hashes were over CRLF bytes (§B.13).

The re-run uses the same master seed. Main-RNG consumption is preserved, so graphs, features, splits and all point estimates are identical. Only the uncertainty quantification and the recording path differ. ### Second supersession: EXP-006-8b691fd437fcde2b.json → EXP-006-98fa1d125915d00a.json
Superseded on 2026-12-16 after the second Codex review (item 18). Theorem B's best-fixed-readout search in `8b691fd4` used only thresholds at quantiles of the node means and no constant classifiers, so it could underestimate the oracle accuracy. The re-run (commit `31affa1`, same seed and same RNG stream) uses the complete search.

Effect:
* All 24 grid-cell node-exact predictions are unchanged, as are all one-SE sets and all hit and exact-match counts (24/19, 20/16, 15/12, 7/3, 2/2).
* Node-exact accuracy curves moved by at most 0.004. The node-exact MAE median went from 0.0104 to 0.0109; the max stayed 0.023.
* In the two saturated counterexample cells, where accuracy is about 1.0 and the argmax is ill-defined, the node-exact argmax moved: disconnected 8 → 7 and bipartite 6 → 14. Both stay inside their (wide) one-SE sets.
* Planetoid is unchanged.

Every number in THEORY.md, PROGRAM.md, the summary, the publication and this file now refers to `EXP-006-98fa1d125915d00a.json`.

**Commit provenance after rebase.** The registry record says `git.commit = babfdad8…` with `dirty: false`. That is the branch commit the run started from, *before* the branch was rebased onto a newer `main` for PR #31. After the force-push, `babfdad` is no longer on the branch. Its rebased equivalent is the commit titled "EXP-006: keep main RNG stream identical to the superseded run…". `git diff` between the two shows no change under `mathematical-proofs/useful-depth/` or in `tests/test_useful_depth.py`; only main's own files differ. The record's `config.experiment_code_sha256_lf` and `config.core_code_sha256_lf` equal the sha256 of the committed `exp006.py` and `usefuldepth.py`, which pins code identity independently of the commit SHA.
