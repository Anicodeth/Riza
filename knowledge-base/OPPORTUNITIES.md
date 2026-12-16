# Research opportunities from the literature graph

Generated 2026-12-16 from `knowledge-base/graph.json` (71 verified papers, 18 `contradicts` edges, 15 `limitation-of` edges). Every item below is **Speculative** or **Hypothesis**. None is a claim of novelty. Each lists the prior-art searches that were run. Those searches were quick checks (alphaXiv `discover_papers`, one query per line, top results skimmed by title and abstract snippet), not systematic reviews. Related work turned up by a search is named so the item can be repositioned before any experiment is registered. Paper ids refer to `knowledge-base/papers.json`. Open-problem ids refer to `research/open-problems/backlog.json`.

Ordering follows the lab's existing projects (R-001 to R-005). It is not a ranking of importance.

---

## O-1. Which diagnostic predicts deep-GNN failure: smoothing, trainability or squashing? (Hypothesis)

- **Tension in the graph:** li2018 and oono2020 attribute deep-GCN degradation to oversmoothing. cong2021 says trained deep GCNs need not oversmooth and that generalization is the problem. alon2021 and topping2022 point instead to over-squashing at negatively curved bottlenecks. rusch2023 argues that mitigating oversmoothing is necessary but not sufficient.
- **Supporting ids:** li2018, oono2020, cong2021, alon2021, topping2022, rusch2023, chen2020, kipf2017. Relevant to Q-005, Q-006 and R-002.
- **Testable question:** On controlled graph families (cycle, grid, expander, barbell or dumbbell with a tunable bottleneck, and SBM with tunable homophily), train GCN, GCN+initial-residual and GAT at depths 2 to 64. Record three diagnostics on the same trained models: normalized Dirichlet energy (smoothing), final training accuracy (trainability), and the norm of the input-output Jacobian between distant nodes (squashing). Which diagnostic best predicts the drop in test accuracy with depth?
- **Prediction (Hypothesis):** On bottleneck graphs, Jacobian decay predicts the accuracy drop better than Dirichlet energy. On expanders, Dirichlet energy predicts it better.
- **Falsification:** Reject if the best diagnostic is the same on both graph families across 5 seeds (paired bootstrap 95% CI on rank correlation), or if training accuracy alone explains the drop as well as either structural diagnostic.
- **Prior-art check:** I searched "papers that jointly measure oversmoothing, over-squashing and trainability in deep GNNs" (keywords: oversmoothing, over-squashing, trainability). The search found close prior work: arXiv 2408.03669 ("Beyond Over-smoothing: Uncovering the Trainability Challenges in Deep GNNs"), 2502.10818 (vanishing gradients, over-smoothing and over-squashing), 2502.04591 (measuring oversmoothing correctly) and 2610.22595 (layer-wise probe entropy). **Joint diagnostics are not new.** What may still be useful is the controlled-graph-family design tied to the lab's EXP-002 probe. Read those four papers before registering the experiment.

## O-2. Does attention change the rate of collapse, or only residuals do? (Hypothesis)

- **Tension in the graph:** GAT (velickovic2018) is often assumed to resist oversmoothing. wu2023 proves that attention-based GNNs still lose expressive power exponentially. chen2020 and he2016 credit residual and identity paths. zhao2020 credits normalization.
- **Supporting ids:** velickovic2018, wu2023, chen2020, zhao2020, he2016, ioffe2015. Relevant to Q-007 and R-002.
- **Testable question:** With residual and normalization ablated (a 2x2x2 design of attention, residual and normalization, at matched parameters), is the empirical decay rate of Dirichlet energy for GAT different from GCN's at finite depth (up to 64 layers), on graphs with matched spectral gap?
- **Falsification:** Reject "attention slows collapse at finite depth" if the 95% CI of the fitted decay rate for GAT without a residual overlaps GCN's on every graph family tested. Reject "residuals alone explain preservation" if GAT plus residual beats GCN plus residual on class-relevant variance by more than the seed-to-seed spread.
- **Prior-art check:** I searched "Does graph attention without residual connections oversmooth at the same rate as GCN; ablation of attention, residual and normalization" (keywords: oversmoothing, graph attention, residual). Close prior work: arXiv 2406.02997 ("Residual Connections and Normalization Can Provably Prevent Oversmoothing in GNNs") and 2501.00762 ("Residual connections provably mitigate oversmoothing"). The theory side is well covered. The open part is a **finite-depth, matched-budget empirical decay-rate comparison** across graph families, and even that may exist in those papers' experiments, so check them first.

## O-3. Do calibration rankings between architectures survive label shift? (Hypothesis)

- **Tension in the graph:** guo2017 reports that modern networks are miscalibrated and fixes this with temperature scaling. minderer2021 finds recent architectures better calibrated, with architecture as a major determinant. ovadia2019 shows that temperature scaling fitted in-distribution falls short under shift. lipton2018 handles pure label shift. kumar2019 warns that binned ECE underestimates the calibration error of scaling methods.
- **Supporting ids:** guo2017, minderer2021, ovadia2019, lipton2018, kumar2019, park2020. Relevant to Q-001, Q-002 and R-001.
- **Testable question:** For CPU-scale models of different inductive bias (small CNN, MLP, small attention model) trained to matched in-distribution accuracy, does the NLL penalty of a temperature fitted in-distribution, under controlled label shift and conditional shift, depend on architecture? Does BBSE-style prior correction close the gap uniformly?
- **Falsification:** Reject an architecture effect if the paired difference in post-shift NLL penalty between architectures has a 95% CI that includes 0 across 5 seeds and 3 shift severities. Report ECE with the kumar2019 debiased estimator alongside binned ECE, and treat any conclusion that flips between the two estimators as unsupported.
- **Prior-art check:** I searched "Does temperature scaling calibration transfer under label shift depend on model architecture (CNN vs vision transformer) at matched accuracy" (keywords: temperature scaling, label shift, calibration). The search returned minderer2021 itself, arXiv 2607.13423 ("Temperature Scaling Is Not Enough: calibration gaps under human label distributions"), 2606.11865 (conformal Bayes under label shift) and the alphaXiv-listed "Does Post-Hoc Confidence Calibration Help or Hurt Adaptive Conformal Prediction? A Multi-Score and Distribution-Shift Analysis" (2026). I saw no matched-accuracy, label-shift-by-architecture study at small scale, but the search was shallow. Mark **Hypothesis**, not novel.

## O-4. Is "abrupt" model collapse partly a metric artifact? (Speculative)

- **Graph link:** schaeffer2023 contradicts wei2022emergent by showing that discontinuous metrics create apparent jumps. The collapse literature (shumailov2024, alemohammad2024, dohmatob2024) reports both gradual tail loss and sudden degradation, and Q-019 asks which diversity metric predicts downstream loss. The same metric-choice mechanism could make collapse look abrupt.
- **Supporting ids:** schaeffer2023, wei2022emergent, shumailov2024, dohmatob2024, alemohammad2024. Relevant to Q-018, Q-019 and R-005.
- **Testable question:** In a recursive mixture-of-Gaussians simulation (the R-005 design), track a thresholded metric (number of components with mass above epsilon) and continuous metrics (tail-component mass, KL to the true mixture, coverage). Is the generation at which collapse "occurs" stable across metrics?
- **Falsification:** Reject the artifact hypothesis if the continuous metrics show a change point at the same generation (within 1 generation, across 10 seeds) as the thresholded metric. Support it if the continuous metrics decay smoothly (no significant change point under a piecewise-linear fit) while the thresholded metric jumps.
- **Prior-art check:** I searched "Is abrupt model collapse a metric artifact? Continuous vs thresholded diversity metrics in recursive training" (keywords: model collapse, diversity metric). I found no paper framing collapse abruptness as a metric artifact. Related: arXiv 2609.11149 ("Break Step"), which reports abrupt degradation from sampling noise, and 2603.15276 (dataset diversity metrics). **Speculative.** The search was a single query.

## O-5. Does real-data accumulation preserve rare modes under a fixed total budget? (Hypothesis)

- **Tension in the graph:** shumailov2024 reports collapse when data is replaced each generation. gerstgrasser2024 reports bounded error when data accumulates. bertrand2024 proves stability above a real-data fraction. Accumulation lets the dataset grow, while Q-017 and Q-020 fix the real-data budget. No paper in the catalog tests rare-mode mass specifically under a fixed total budget.
- **Supporting ids:** shumailov2024, shumailov2025, gerstgrasser2024, bertrand2024, dohmatob2024, alemohammad2024. Relevant to Q-017, Q-020 and R-005.
- **Testable question:** With total sample count fixed per generation, compare replace, accumulate-and-subsample, and fixed-real-fraction schedules. Measure the mass of a rare component (prior 1 to 5%) over 20 generations. Does a constant real fraction above bertrand2024's stability condition keep rare-mode mass within tolerance?
- **Falsification:** Reject if rare-mode mass decays below 50% of its true value under every schedule with real fraction 0.5 or less within 20 generations (10 seeds), or if the schedules are indistinguishable.
- **Prior-art check:** I searched "Model collapse with accumulated versus replaced real data: rare mode or tail retention threshold for real data fraction" (keywords: model collapse, accumulate, tail). Close prior work: arXiv 2611.30897 ("Predicting Rare-Mode Collapse in Recursive Generative Training", which maps real-data quotas against rare prevalence), 2610.01318 (total replacement versus fixed-budget training in diffusion) and 2611.00259 (a sharp criterion for iterative Gaussian estimation). **This space is crowded and recent.** Position R-005 as a reproduction and extension of 2611.30897 and bertrand2024, not as an original contribution, unless a gap shows up after reading them.

## O-6. NoPE versus relative positions on systematic and length splits (Hypothesis)

- **Tension in the graph:** csordas2021 credits relative positional embeddings for transformer systematic generalization on SCAN, CFQ and COGS. kazemnejad2023 finds NoPE best for length generalization and ALiBi, rotary and absolute encodings poorly suited, which contradicts press2022's extrapolation claim at the downstream-task level.
- **Supporting ids:** csordas2021, kazemnejad2023, press2022, lake2018, keysers2020. Relevant to Q-009, Q-015 and R-003.
- **Testable question:** On the SCAN length and add-jump splits and the COGS generalization set, with matched parameters and the csordas2021 training recipe, does a decoder-only NoPE transformer match or beat relative-position encodings?
- **Falsification:** Reject "NoPE at least as good" if relative PE beats NoPE by more than 2 seed-standard-deviations on 2 of 3 splits (5 seeds). Also reject any gain that disappears under token relabeling (the Q-009 control).
- **Prior-art check:** I searched "Positional encoding choice (NoPE vs relative) for compositional generalization on SCAN length split" (keywords: NoPE, SCAN, length generalization). The search returned kazemnejad2023, arXiv 2404.12224 (length generalization of causal transformers without position encoding) and several 2026 length-generalization theory papers. None was specific to SCAN or COGS among the top results. Plausibly a gap, but the search was not exhaustive.

## O-7. Verifier versus voting at matched inference budget on a symbolic task (Hypothesis)

- **Graph link:** cobbe2021, wang2023 and lightman2024 all improve accuracy by spending more inference samples. Q-012 asks whether a deterministic verifier helps at equal inference cost. dziri2023 suggests errors compound with depth, which predicts that verifier gains should grow with composition depth.
- **Supporting ids:** cobbe2021, wang2023, lightman2024, dziri2023, lake2018. Relevant to Q-012 and R-003.
- **Testable question:** On SCAN-style commands with an exact symbolic checker, compare greedy decoding, majority vote over N samples, and checker-selected best-of-N at identical N (1, 4, 16). Does checker selection beat majority vote at equal N, and does the gap grow with command depth?
- **Falsification:** Reject if checker selection does not beat majority vote at equal N by more than the seed spread, or if the gap does not increase with composition depth (Spearman rho of 0 or less across depth buckets).
- **Prior-art check:** I searched "Verifier reranking versus majority voting (self-consistency) at matched number of samples" (keywords: self-consistency, verifier, best-of-N). Close prior work: arXiv 2611.38395 ("Verification Beats Voting, If the Verifier Is Stronger"), 2611.31165 ("When Does Overriding the Majority Vote Help?") and 2611.06606 (verifier-guided self-consistency). The comparison itself is not new. The possible contribution is the depth-dependence prediction on a fully controlled symbolic task.

## O-8. State size versus recall in bounded-memory models: a replication baseline for R-004 (Hypothesis, replication)

- **Tension in the graph:** gu2024 reports parity with transformers on perplexity, while jelassi2024 and arora2024 report a recall and copying gap for fixed-state models. Q-013 asks what memory/length trade-off preserves retrieval.
- **Supporting ids:** gu2022, gu2024, katharopoulos2020, jelassi2024, arora2024, hochreiter1997. Relevant to Q-013, Q-014 and R-004.
- **Testable question:** On MQAR with a CPU-scale setup, does recall accuracy of linear-attention and SSM layers fall off once the number of key-value pairs exceeds a threshold proportional to state size, while softmax attention does not?
- **Falsification:** Reject if no recall drop appears as the number of pairs is increased to 4 times the state dimension, or if the threshold does not scale with state size (fitted slope CI includes 0).
- **Prior-art check:** I searched "Associative recall capacity of fixed-state recurrent or state space models as function of state size and number of key-value pairs" (keywords: associative recall, MQAR, state size). Many close papers came back: arXiv 2609.16183 ("Anatomy of Associative Recall in Fixed-State Recurrences"), 2612.03155 ("Linear Attention Has Superlinear Capacity"), 2609.07681 (recall scaling laws in Mamba) and 2508.19029 (revisiting associative recall in recurrent models). **Not novel.** It is listed as a replication target that would give R-004 a validated baseline before any original claim. 2612.03155's superlinear-capacity claim is a direct falsification target for the "proportional to state size" prediction.

---

### Notes on method

- A contradiction or tension edge in the graph records a disagreement between published claims. It does not mean the lab has verified either side.
- Every falsification criterion above must be written into a registered hypothesis (see AGENTS.md) before any run. Thresholds such as "5 seeds" and "2 standard deviations" are starting proposals for review.
