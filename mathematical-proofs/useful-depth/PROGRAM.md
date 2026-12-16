# Research program: a spectral theory of useful depth in message passing

**Workstream E · opened 2026-12-16 · horizon 6–9 months · owner: Riza theory swarm (agent-run; maintainer review required)**

## Question
For a given graph, task and feature distribution, how many rounds of message passing actually help, and *which spectral object determines that number*? The spectral gap alone is the folklore answer. Our claim to test is that the answer is set by **where the label signal lives in the spectrum** (the label spectral measure ρ), by the **feature-noise spectral profile**, and by the **degree-heterogeneity floor** κ/n. See `THEORY.md`. The CSBM special case is prior work (Wu et al. 2023; see `PRIOR_ART.md`).

## Hypotheses (evidence statuses use the lab's vocabulary; see `lab/models.py`)

| ID | Hypothesis | Status | Falsification criterion |
|---|---|---|---|
| H1 | Theorem A (master formula) is a correct identity for every finite graph and the scalar Gaussian feature model. | **Preliminary**: derived; exact-rational checks on 240 instances; Monte Carlo agreement in EXP-006. Not independently reviewed, not formally verified. | Any counterexample instance (exact arithmetic), or a Lean proof attempt that exposes a missing hypothesis. |
| H2 | For linear SGC on CSBM graphs (see also the loop's out-of-sample tests: 14/18 on loop-generated designs, failing in the sparse, high-γ regime), the theory's best depth (node-exact, Theorem B) predicts the empirically best depth of a trained readout within the one-SE set in at least 80% of grid cells, and beats gap-only and mean-field predictors. | **Preliminary**. EXP-006 (`98fa1d12…`, cluster-by-graph SE): node-exact 24/24 within the one-SE set and 19/24 exact matches. That predictor is an oracle, so the agreement is partly guaranteed. The a-priori mean-field predictor reaches only 15/24 (12 exact) and the closed form 2/24. See `ADVERSARIAL_REVIEW.md` §B.2. | Hit rate < 80%, or no better than gap-only on a pre-registered fresh grid (new seeds, n ∈ {1k, 8k}, d̄ ∈ {4, 10, 40}). |
| H3 | On real graphs, the label-spectral predictor ("white" or "colored") predicts the best linear SGC depth at least as well as the spectral-gap-only predictor. | **Preliminary on 3 datasets** (EXP-006). The white predictor hit 3/3 and gap-only 0/3, but there was no pre-registered primary variant and the other variants hit 2/3 and 1/3. Three datasets cannot support a general claim. | On ≥ 10 homophilous and heterophilous benchmarks (pre-registered list), the label-spectral predictor's median |ΔL★| is not smaller than gap-only's. |
| H4 | A *deployable* version that estimates ρ and S² from training labels only (e.g. 20 per class) keeps most of the oracle predictor's accuracy. | **Hypothesis** | Median |ΔL★| of the estimated predictor exceeds the oracle's by more than 2 depth steps on the public splits. |
| H5 | For the symmetric operator with a trained intercept, linear oversmoothing is driven by the degree floor κ/n. Degree-regularizing the operator (removing the D̃^{1/2}𝟙 direction or using D̃⁻¹Ã with intercept) turns degradation into a plateau **when the label has energy on the dominant non-constant modes** (THEORY Prop. E: the label's slowest mode decays no faster than the noise's slowest, with unequal ±Λ mass). The plateau height is then given by Prop. E(b). Without that condition, degradation persists even at κ = 0 (Counterexample E.1, the 6-cycle). | **Hypothesis**. Consistent with Wang et al. 2024 and Chen et al. 2026, which remove that direction; not tested here. | Corrected propagation still degrades at large L on CSBM in a way Theorem A (with κ=0) does not predict. |
| H6 | The label spectral measure ρ explains part of nonlinear GCN depth behaviour. With depth L★_lin from the linear theory, nonlinear GCN optimal depth correlates with L★_lin across datasets (Spearman ≥ 0.6). | **Speculative** | Spearman < 0.3 on the EXP-005 datasets once its sweeps are available. Do not run our own nonlinear sweeps (EXP-005 owns them). |
| H7 | Feature centering matters for symmetric propagation on degree-heterogeneous graphs: the uncentered offset injects a degree-shaped nuisance (THEORY §6.6). | **Hypothesis** (one counterexample cell in EXP-006). | On Planetoid, centering features before propagation changes the best SGC depth by ≤ 1 and accuracy by < 0.5 pp across all depths. |

## Recursive research loop (`loop/`)
The aim is automated, recursive research: each registered result should produce the next registered experiment without a human rewriting the plan, while evidence labels stay human-gated. `loop/recursive_loop.py` implements one such cycle for this program:

| Step | What the code does | Output |
|---|---|---|
| Evaluate | Reads the newest completed `EXP-006` record plus all `EXP-006.loop<k>` records from `experiments/registry.jsonl`, and scores each machine-checkable hypothesis in `loop/hypotheses.json` (H2, H2-apriori, H3). | verdicts and *proposed* statuses |
| Diagnose | Finds the a-priori predictor (mean-field or closed form) with the most best-depth misses. Within it, picks the design factor (n, d̄, γ, s) whose values correlate most with its error (\|Spearman\| ≥ 0.3), skipping (predictor, factor) pairs that earlier iterations already tested. | a new question |
| Propose | Writes `loop/proposals/iter-<k>.json` **before** any data exist. It contains an auto-hypothesis ("error of P is monotone in F"), a falsification rule, a 6-cell design that sweeps F over unseen values, and stop rules. | a pre-registration whose sha256 goes into the run config |
| Execute | Runs the design inside `lab.registry` as `EXP-006.loop<k>`, recorded even on failure, reusing `exp006.csbm_cell`. Because the graphs and design points are new, the same run is an **out-of-sample test of H2**. | a registry record |
| Judge | Scores the auto-hypothesis and H2 on the new cells, re-evaluates all hypotheses on the pooled evidence, and writes `loop/outcomes/iter-<k>.json`. | evidence for the next step |

Stop rules: wall-clock budget, no a-priori misses left, no untested factor with \|ρ\| ≥ 0.3, or the iteration cap.

Guard rails (RESEARCH_CHARTER):
* the loop never edits PROGRAM.md, summaries or publications, and never moves a status above Preliminary;
* falsifications and promotions are written as proposals for human or independent review;
* registry records are append-only.

What it does **not** do yet:
* design experiments on real graphs;
* change the theory when a hypothesis is falsified (a human or agent still writes the next derivation);
* control multiple comparisons across iterations (every auto-hypothesis is exploratory by construction).

### Policy layer: the proposer evaluates itself
Following Jeff Dean's distinction (PRIOR_ART.md, "Automated experimental loops"), a loop that only improves *results* is self-improvement. A loop that improves *its own way of proposing experiments* takes a step toward recursive self-improvement. `loop/` now does a small version of the second:
* There are two proposal strategies. **sweep** varies the factor most associated with a predictor's error. **screen** is value-of-experiment screening: it scores ~100 candidate designs with Theorem B as a fast evaluator (about 2 s per design, against about 1 min per executed cell) and runs only the designs where the strongest a-priori predictor is predicted to fail worst.
* Each judged iteration records its **realized information yield**: new a-priori failures per cell, with failures of the main theory counted 3x.
* The next strategy is chosen by **UCB1** over those yields, and every proposal stores the ledger.

The loop's own track record therefore decides how it proposes. This is a bandit over two hand-written strategies, not open-ended self-modification.

### What the loop found (iterations 1–4, all registered as `EXP-006.loop<k>`)
| Iter | Strategy (chosen by) | Auto-hypothesis | Verdict | Yield | H2 out of sample (node-exact hit / exact) |
|---|---|---|---|---|---|
| 1 | sweep | (run crashed: seed-type bug; recorded as `failed`) | n/a | n/a | n/a |
| 2 | sweep (only strategy at the time) | closed-form error rises with γ | supported (ρ = 1.0) | 1.33 | 5/6 / 4 |
| 3 | sweep (next untested pair) | mean-field error falls with d̄ | supported (ρ = −0.70) | 0.33 | 6/6 / 1 |
| 4 | **screen (UCB: untried)** | mean-field misses at ≥ half of the 6 worst-screened of 99 designs | supported | **2.17** | **3/6** / 1 |

The screen found real failures of the main theory, not just of mean-field. On sparse, strongly homophilous designs (d̄ = 4–5, γ = 0.9) node-exact predicts best depths of 15–16 against empirical 12–13. Over the loop's new designs, H2's out-of-sample hit rate is **14/18 (78%)**, just under the 80% bar; pooled with the original grid it is 38/42. Because iteration 4's designs were chosen adversarially, this rate is not representative. It does locate the regime where Theorem B's oracle-threshold approximation breaks. **Next derivation target:** sparse, high-γ graphs (adaptive thresholds and heavy-tailed node mixtures; issue draft UD-005).

The next step is to let an LLM agent propose *structural* hypotheses (new terms in Theorem A, new predictors) from the outcome files, under the same pre-registration and registry gate.

## Milestones

| Month | Milestone | Exit criterion |
|---|---|---|
| 0 (done) | Theorem A, Theorem B, Prop. D; EXP-006 CSBM grid and Planetoid oracle diagnostics | this PR |
| 1 | Independent review of THEORY.md (human or separate agent with a fresh context); Lean skeletons compile (statements only) | review notes merged; `lake build` passes with `sorry` |
| 2 | Lean proofs of Lemma 1, Theorem A (matrix form) and Prop. C(iii) | `lake build` with no `sorry` in those files → only then "Formally verified" for those statements |
| 2–3 | H4: estimated (non-oracle) predictor; public-split evaluation | H4 falsification test run |
| 3–4 | H3 at scale: ≥ 10 datasets incl. heterophilous (e.g. Chameleon, Squirrel, Roman-empire, Amazon-ratings) with fixed splits | pre-registered analysis plan committed before running |
| 4–5 | Multi-class Theorem A (matrix-valued ρ, Fisher trace/LDA) and a non-Gaussian (mixture) accuracy theory that removes the oracle-threshold gap | proofs plus exact checks |
| 5–6 | H5/H6: corrected operators; join with EXP-005 nonlinear sweeps | report |
| 6–9 | Write-up as a technical report; external review request | maintainer decision |

## Compute
Everything up to month 4 is CPU-only. EXP-006 took 36–49 minutes on 2 threads on a shared CPU. Planetoid-scale eigendecompositions are avoided through matvec moments and Hutchinson traces. Ten more datasets at ≤ 200k nodes: about 2–4 CPU-hours. Lean: a Mathlib build (~1–2 GB download; local CPU).

## When to abandon
* H3 fails on the pre-registered ≥ 10-dataset test, i.e. the label-spectral predictor is no better than gap-only. Then the "spectral theory of useful depth" adds nothing over folklore for linear SGC, and we stop, keeping Theorem A only as a didactic identity.
* H4 fails badly (the oracle quantities cannot be estimated from realistic label budgets). The theory is then explanatory only, not prescriptive, so we downgrade to a short note.
* A paper is found that already states Theorem A and Proposition C(iv) in label-spectral-measure form. We then cite it, re-scope to the real-graph validation (H3/H4) only, and remove the novelty language.

## GitHub issue drafts (format follows `research/open-problems/Q-001.md`)

---
### [UD-001] Lean 4 proof of the useful-depth master formula
**Domain:** Graph learning / formal methods | **Priority:** Normal | **Status:** Open hypothesis

#### Question
Can Theorem A of `mathematical-proofs/useful-depth/THEORY.md` (matrix form) be proved in Lean 4 + Mathlib, with the noise expectation encoded by its trace identity?

#### Prior work
[wu2023](https://arxiv.org/abs/2212.10701) for the CSBM setting; statement skeletons in `FORMALIZATION.md`.

#### Required investigation
Make the skeletons compile, then prove `fisher_eq_corr_ratio`, `master_formula` and `augmented_normalized_gt_neg_one`. Record the toolchain and Mathlib commit.

#### Falsification criterion
Reject the current statement if the proof needs an extra hypothesis (e.g. non-degenerate denominator) that the paper text omits. Fix THEORY.md accordingly.

#### Deliverables
- Lean project under `mathematical-proofs/useful-depth/lean/` with a pinned toolchain.
- CI step running `lake build`.
- Only after a clean build: change status to "Formally verified" for the proved statements and record the certificate (commit + toolchain hash).

#### Resources
CPU only. Do not claim verification until `lake build` passes with no `sorry`.

---
### [UD-002] Deployable useful-depth predictor from 20 labels per class
**Domain:** Graph learning | **Priority:** High | **Status:** Open hypothesis

#### Question
Does the label-spectral predictor keep its accuracy when ρ, S² and the residual profile are estimated from training labels only?

#### Prior work
[wu2023](https://arxiv.org/abs/2212.10701); [sgc2019](https://arxiv.org/abs/1902.07153); EXP-006 oracle diagnostics.

#### Required investigation
Estimate M_L and G_L from labeled nodes (e.g. by inverse-propensity-weighted quadratic forms on the training mask), and S² from the training-set Fisher ratio. Compare predicted with observed L★ on the public Planetoid splits and 10 random 20-per-class splits.

#### Falsification criterion
Reject if the median |ΔL★| of the estimated predictor exceeds the oracle predictor's by more than 2 steps.

#### Deliverables
- Preregistered protocol, tests, exact command, raw JSON artifact.
- Report including failures.

#### Resources
CPU pilot (< 1 h).

---
### [UD-003] Ten-dataset test: label spectrum vs spectral gap for linear SGC depth
**Domain:** Graph learning | **Priority:** High | **Status:** Open hypothesis

#### Question
Across ≥ 10 homophilous and heterophilous node-classification graphs, does the label-spectral predictor beat the gap-only predictor at choosing SGC depth?

#### Prior work
[manir2025](https://arxiv.org/abs/2508.12993) (Fiedler-value predictor); [wu2023](https://arxiv.org/abs/2212.10701).

#### Required investigation
Commit the dataset list, splits, depth grid, readout and metric (|ΔL★|, one-SE hit rate, Spearman of curves) **before** running. Use `exp006.py`'s planetoid predictors generalized to other loaders.

#### Falsification criterion
Reject H3 if the label-spectral predictor's median |ΔL★| is not smaller than gap-only's.

#### Deliverables
Artifact JSON, negative results reported in full.

#### Resources
CPU, 2–4 h.

---
### [UD-004] Does removing the degree floor turn linear oversmoothing into a plateau?
**Domain:** Graph learning | **Priority:** Normal | **Status:** Open hypothesis

#### Question
Proposition C(iv)–(v) predicts that, for symmetric Â with a trained intercept, the non-decaying degree-shaped noise (total variance κ/n) causes linear oversmoothing. Do corrected operators (Â minus its D̃^{1/2}𝟙 component, or D̃⁻¹Ã) plateau, with height given by Theorem A at κ=0, *in the cells where the label reaches the dominant non-constant modes* (THEORY Prop. E), and degrade where it does not?

#### Prior work
[wang2024corrected](https://arxiv.org/abs/2405.13987); [chen2026](https://arxiv.org/abs/2606.23572).

#### Required investigation
CSBM grid with heterogeneous degrees (degree-corrected SBM), comparing measured plateau accuracy to the Theorem A prediction.

#### Falsification criterion
Reject if corrected propagation still degrades by more than 2 pp beyond the predicted plateau at L = 64 in most cells.

#### Deliverables
Tests, artifact, report.

#### Resources
CPU < 1 h.

---
### [UD-005] Exact accuracy theory for adaptive (trained) readouts
**Domain:** Graph learning / theory | **Priority:** Normal | **Status:** Open hypothesis

#### Question
Theorem B is exact for fixed readouts. A readout trained on the same noisy draw adapts to the low-rank floor noise. Can the trained-readout accuracy at large depth be predicted, e.g. by conditioning on the floor noise's few degrees of freedom?

#### Prior work
[dalle2024](https://proceedings.mlr.press/v269/dalle25a.html) (Gaussian mixtures for linearized GCN).

#### Required investigation
Derive the accuracy conditional on the projection of g onto the λ=1 eigenspace, then average. Compare with EXP-006 large-L cells.

#### Falsification criterion
Reject the conditioning approach if the mean absolute error at L ≥ 12 is not below that of Theorem B.

#### Deliverables
Derivation in THEORY.md, exact checks, artifact.

#### Resources
CPU.
