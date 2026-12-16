# EXP-005: Depth and representation collapse on real graphs

Project R-002 · open problems Q-005, Q-006, Q-007, Q-008 · branch `research/graph-gnn-depth`

**Evidence status: Preliminary.** These are single-lab runs with 5 seeds (Texas: 5 splits)
and no hyperparameter tuning. Nothing here is replicated or peer reviewed. The pre-registered
criteria for H1, H2 and H4 were met, but because of the limitations listed below we label the
findings *Preliminary* rather than *Experimentally supported*.

## Pre-registration

[PREREGISTRATION.md](PREREGISTRATION.md) was committed ahead of any EXP-005 training run, and
its commit precedes the results commit on this branch. The criteria are evaluated mechanically
by `experiments/gnn/run.py:evaluate_hypotheses`, and the output is stored in the artifact under
`result.hypotheses`.

## Run

- **Current artifact:** `experiments/runs/2026-12-16/EXP-005-0a03c955937cf719.json`, at code
  commit `1291cc2` (a pre-rebase hash; tag `exp-gat-rerun2-provenance`) with a clean tree.
  Registry status `partial`.
  - It contains 80 GAT runs from the reference-faithful GAT: attention-logit biases, and an
    independent input-dropout mask per head. These cover Cora, Citeseer and Texas at every
    planned GAT depth, 5 seeds each.
  - It also contains the 434 non-GAT runs copied unchanged from the first artifact.
    `result.reused_from` records that artifact's sha256.
  - The record carries the first run's 76 never-started non-GAT cells in `result.not_run`
    (flagged `inherited_from_reuse`). It also records the 5 non-finite Texas GAT depth-64 runs
    as registry failures.
  - The GAT re-run took 1,075 s wall and 2,993 s CPU on 3 single-thread workers.
- **Superseded GAT runs (artifacts kept unchanged, append-only):**
  - `EXP-005-4fbaa6627bea8fe2.json` (first run). Code `5b2d12f`, tag `exp-003-005-provenance`.
    Its non-GAT runs remain current and are reused.
  - `EXP-005-378ec7d014b4c193.json` (GAT only). Code `97face0`, tag
    `exp-gat-rerun-provenance`. Its registry status `completed` is misleading: it did not carry
    the inherited `not_run` cells or the non-finite runs.
  - Code review (Codex, PR #37) found two differences from the reference GAT code:
    1. The attention-projection biases were missing. We had claimed they cancel, but they sit
       before LeakyReLU, so they do not.
    2. One input-dropout mask was shared across heads. The reference draws a mask per head.
  - Both fixes, and the runner fixes for status and `not_run`, are unit-tested.
  - The H1-H4 verdicts were identical under all three GAT versions.
- **Run counts:** 514 runs finished, and 0 jobs raised. 5 runs stopped on a non-finite training
  loss: all 5 Texas GAT depth-64 seeds, at epoch 2, both before and after the fix. Their
  metrics come from the initial checkpoint and are included in the aggregates.
- **Not started within the first run's 50-minute budget (76 runs):**
  - depth 64 on Cora/Citeseer for GCNII, MLP, GCN+res and PairNorm;
  - plain GCN at depth 64 on Citeseer (5 seeds) and on Cora (1 of 5 seeds);
  - the whole transformer arm on Cora/Citeseer (pre-registered tier P4).
- **First run cost:** 3,127 s wall and 9,184 s CPU.

Command:

```sh
python -m experiments.gnn.run --exp EXP-005 --out . --budget-min 50 --seeds 5      # first run
python -m experiments.gnn.run --exp EXP-005 --out . --models gat --seeds 5 --budget-min 20 \
    --reuse experiments/runs/2026-12-16/EXP-005-4fbaa6627bea8fe2.json            # GAT re-run
python -m experiments.gnn.figures experiments/runs/2026-12-16/EXP-005-0a03c955937cf719.json research/active/gnn-depth
```

## Results

Test accuracy (%), mean over 5 seeds [95% bootstrap CI]. Ef = effective rank of the
representation fed to the classifier (out of 64). E = normalized Dirichlet energy. Full table:
[exp005_depth_summary.csv](exp005_depth_summary.csv).

| Dataset | Model | depth 2 | depth 8 | depth 32 | Ef d2 → d32 | E d2 → d32 |
|---|---|---|---|---|---|---|
| Cora | MLP | 58.5 [57.8, 59.5] | 22.5 [14.9, 30.2] | 20.8 [13.1, 28.5] | 17.6 → 1.00 | 0.167 → 0.075 |
| Cora | GCN | 81.8 [81.7, 82.0] | 35.4 [25.4, 41.8] | 17.9 [14.5, 21.1] | 10.5 → 2.47 | 0.059 → 0.111 |
| Cora | GAT | 82.8 [82.1, 83.5] | 27.8 [16.8, 34.8] | 13.0 [11.2, 14.9] | 20.5 → 1.57 | 0.124 → 0.075 |
| Cora | GCN+res | 81.8 [81.7, 82.0] | 78.3 [77.2, 79.4] | 20.6 [13.3, 27.9] | 10.5 → 4.00 | 0.059 → 0.072 |
| Cora | GCNII | 80.4 [79.6, 81.4] | 79.8 [79.0, 80.5] | **84.2 [83.8, 84.7]** | 12.0 → 12.3 | 0.027 → 0.016 |
| Cora | GCN+PairNorm | 72.3 [70.9, 73.7] | 64.4 [62.1, 66.5] | 12.8 [10.2, 15.4] | 33.4 → 1.62 | 0.135 → 0.001 |
| Citeseer | MLP | 57.5 [57.0, 58.2] | 21.9 [18.3, 25.4] | 17.4 [16.6, 18.1] | 11.4 → 1.00 | 0.089 → 0.042 |
| Citeseer | GCN | 71.8 [71.5, 72.1] | 27.1 [20.1, 34.0] | 20.1 [18.9, 21.6] | 8.2 → 1.30 | 0.036 → 0.015 |
| Citeseer | GAT | 71.5 [70.9, 72.2] | 19.3 [13.2, 23.7] | 16.2 [11.6, 19.6] | 20.7 → 2.97 | 0.064 → 0.042 |
| Citeseer | GCN+res | 71.8 [71.5, 72.1] | 61.1 [58.2, 63.1] | 16.5 [15.2, 17.4] | 8.2 → 3.70 | 0.036 → 0.043 |
| Citeseer | GCNII | 66.7 [66.1, 67.4] | 65.7 [62.9, 68.5] | **71.5 [71.0, 71.9]** | 8.1 → 10.5 | 0.011 → 0.006 |
| Citeseer | GCN+PairNorm | 48.0 [45.2, 51.5] | 47.3 [44.9, 49.9] | 16.4 [12.8, 18.9] | 32.6 → 1.53 | 0.117 → 0.001 |
| Texas | MLP | **78.9 [74.6, 82.7]** | 61.1 [53.5, 68.1] | 58.4 [53.5, 62.7] | 6.3 → 1.00 | 0.308 → 0.172 |
| Texas | GCN | 63.2 [58.4, 67.6] | 59.5 [54.6, 64.3] | 58.4 [52.4, 63.2] | 3.1 → 2.4 | 0.199 → 0.190 |
| Texas | GCN+res | 63.2 [58.4, 67.6] | 56.2 [50.8, 60.0] | 59.5 [53.5, 63.2] (d16: 64.9 [58.9, 69.7]) | 3.1 → 2.7 | 0.199 → 0.088 |
| Texas | GCNII | 57.8 [52.4, 63.2] | 58.4 [53.0, 62.7] | 58.4 [53.5, 62.7] | 2.5 → 1.5 | 0.076 → 0.003 |
| Texas | GCN+PairNorm | 56.2 [51.9, 59.5] | 55.7 [50.3, 60.0] | 62.2 [55.1, 69.7] | 26.4 → 5.2 | 0.479 → 0.642 |
| Texas | GAT | 58.4 [54.6, 61.6] | 58.4 [53.5, 62.7] | 43.2 [24.3, 62.2] | 5.8 → 1.03 | 0.183 → 0.172 |
| Texas | Transformer | 58.4 [53.5, 62.7] | 58.4 [53.5, 62.7] | 58.4 [53.5, 62.7] | 1.18 → 1.02 | 0.172 → 0.172 |

Plain GCN reached 15.0% on Cora at depth 64 (4 seeds). On Texas, the mean majority-class rate
over splits 0-4 is 58.4%, so many cells above are "always predict the majority class".

Figures (the CSV above is their data):
[accuracy vs depth](exp005_test_acc_vs_depth.png) ·
[Dirichlet energy vs depth](exp005_dirichlet_vs_depth.png) ·
[effective rank vs depth](exp005_eff_rank_vs_depth.png).

![accuracy vs depth](exp005_test_acc_vs_depth.png)
![effective rank vs depth](exp005_eff_rank_vs_depth.png)

## Hypothesis verdicts (pre-registered criteria, applied mechanically)

| | Criterion | Outcome | Verdict |
|---|---|---|---|
| **H1** | Cora GCN: d2 − d32 > 20 points | 81.8 − 17.9 = **63.9 points**, bootstrap CI of the drop [60.7, 67.3] | **Supported** |
| **H2** | GCNII Ef(d32) ≥ 0.5·Ef(d2) and ≥ 2·Ef_GCN(d32), on Cora and Citeseer | Cora: ratios 1.02 and 4.96. Citeseer: 1.29 and 8.11 | **Supported** |
| **H3** | GAT d32: E ≤ 10% of d2 and accuracy drop ≥ 20 points, on both datasets | Accuracy drop 69.8 (Cora) and 55.2 (Citeseer) points, but energy ratios of only 0.60 and 0.66 (superseded GAT versions: drops 50-60, ratios 0.59-0.66) | **Inconclusive** (neither the support nor the refutation branch fired) |
| **H4** | Texas: MLP d2 beats every message-passing GNN at every depth ≥ 8, with every required cell at its planned 5 runs (coverage rule added after review; an observed counterexample can still refute on partial data) | MLP 78.9 [74.6, 82.7] vs best 64.9 [58.9, 69.7] (GCN+res d16); the CIs do not overlap. All 20 required cells complete (5/5 runs each) | **Supported** |

None of the four hypotheses was refuted. H3 was not supported, for the reason explained next. The verdicts are the same in all three artifacts. The evaluator now requires every cell a criterion quantifies over to have its planned runs before it returns supported or refuted (H4 may still be refuted by an observed counterexample). Both artifacts meet that coverage for H1-H4.

## Interpretation and an important metric caveat (post hoc, not pre-registered)

1. **Normalized Dirichlet energy does not detect collapse to a constant here.** With the
   symmetric operator Â = D̃^-1/2(A+I)D̃^-1/2, a representation whose rows are all equal has
   E = 0.0748 on Cora, 0.0419 on Citeseer and 0.1719 on Texas. It does not have E = 0 (we
   computed these values directly). The zero-energy direction is proportional to √(deg+1), not
   to the constant vector. Deep MLPs, deep GAT and the Texas transformer end at exactly these
   values, with effective rank about 1-3 and train accuracy at chance. Their representations
   therefore *did* collapse, to a near-constant matrix, and H3's energy criterion was the wrong
   instrument. Effective rank captured it: GAT fell from 20.5 to 1.6 on Cora and from 20.7 to
   3.0 on Citeseer. Under a post-hoc rank criterion, H3 (attention without residuals does not
   prevent collapse) would hold. Because the criterion was not pre-registered, we report H3 as
   inconclusive. A follow-up should pre-register a rank-based criterion, or an energy measured
   relative to the constant subspace.
2. **For plain GCN, the theory's prediction shows up at initialization and is partly undone by
   training.** Init-time energy falls from 0.18 (d2) to 4.5e-4 (d32) and 9.5e-5 (d64) on Cora,
   which matches the exponential decay of Oono & Suzuki. Trained deep GCNs, however, end with
   *higher* energy (0.11 at d32) but rank about 2.5 and train accuracy of 14-23%. The layer
   biases inject a constant component that this energy does not penalize. The accuracy loss in
   deep GCNs is therefore a mix of oversmoothing at initialization and failure to train. Our
   data cannot cleanly separate the two, as the pre-registration warned.
3. **The MLP control collapses too.** A 16- or 32-layer MLP with no graph at all falls to chance
   accuracy and rank 1. Under this protocol (no normalization, no residuals, dropout 0.5,
   200 epochs), depth alone is enough to break training. Graph propagation is not required.
   This weakens any attribution of the GCN/GAT depth curves to oversmoothing specifically.
4. **The initial residual with identity mapping (GCNII) is the only variant that improved with
   depth on Planetoid.** It reached 84.2% on Cora and 71.5% on Citeseer at depth 32, above its
   own depth-2 result and above GCN at depth 2. The plain residual (GCN+res) held up to depth 8
   and then failed. PairNorm hurt accuracy at depth 2 (Cora 72.3 vs 81.8; Citeseer 48.0 vs
   71.8) and collapsed at depth 32 on Planetoid.
5. **Heterophily (Q-008).** On Texas no graph model clearly beat the majority-class rate at any
   depth. Only the MLP clearly beat it (78.9%). GCN+res d16 and PairNorm d32-64 reached about
   62-65%, with CIs that overlap the majority rate. The transformer with Laplacian PE never
   left the majority class at any depth (train accuracy 54%), so the untuned protocol failed
   it. We report this as a negative result for this protocol, not as evidence about graph
   transformers in general.

## Limitations

- 5 seeds (Texas: splits 0-4 only). One public split for Cora/Citeseer. No tuning: one shared
  optimizer setup, which is known to disadvantage GAT, PairNorm and the transformer.
- The budget truncated the grid. Depth 64 on Planetoid is mostly missing, and the transformer
  was not run on Cora/Citeseer at all. The transformer arm of Q-007 therefore remains open.
- Depth is counted differently across families (see PREREGISTRATION.md). GCNII also has an
  input and an output linear layer.
- Collapse metrics are computed on one representation (the classifier input), in eval mode, at
  the restored best-validation checkpoint.
- The Texas GAT depth-64 runs diverged at epoch 2. They are recorded as such, and their numbers
  come from the initial checkpoint.

## Next steps

1. Pre-register a constant-subspace-aware collapse measure (rank, or energy after projecting
   out the constant and √deg directions) and rerun H3.
2. Separate trainability from smoothing: rerun the deep GCN/GAT/MLP arms with the same widths
   but with (a) no bias, (b) LayerNorm, and (c) more epochs and a lower lr.
3. Run the remaining P3/P4 cells (depth 64 on Planetoid, and the transformer on Cora/Citeseer)
   with a larger budget, and run all 10 Texas splits.
4. Q-005: vary the spectral gap on controlled synthetic graph families, keeping this exact
   protocol.
