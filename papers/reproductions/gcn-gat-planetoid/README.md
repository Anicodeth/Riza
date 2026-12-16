# EXP-003: Reproducing GCN and GAT on the Planetoid public split

**Evidence status: Preliminary replication by the lab.** This is one lab rerunning published
experiments with its own code. It is not independent replication and has not been peer reviewed.

## Sources

- T. N. Kipf, M. Welling. *Semi-Supervised Classification with Graph Convolutional Networks*.
  ICLR 2017. arXiv:1609.02907. Table 2 reports test accuracy of 81.5 (Cora), 70.3 (Citeseer) and
  79.0 (Pubmed). Reference code: github.com/tkipf/gcn.
- P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, Y. Bengio. *Graph Attention
  Networks*. ICLR 2018. arXiv:1710.10903. Table 2 reports 83.0 ± 0.7 (Cora), 72.5 ± 0.7
  (Citeseer) and 79.0 ± 0.3 (Pubmed). Reference code: github.com/PetarV-/GAT.
- Z. Yang, W. Cohen, R. Salakhutdinov. *Revisiting Semi-Supervised Learning with Graph
  Embeddings*. ICML 2016. arXiv:1603.08861. Planetoid data and split: 20 labels per class,
  500 validation nodes and 1000 test nodes.

## Setup

- **Data.** Raw `ind.{cora,citeseer,pubmed}.{x,y,tx,ty,allx,ally,graph,test.index}` files come
  from `github.com/kimiyoung/planetoid/raw/master/data/` and are cached in the gitignored
  `data-cache/`. The artifact records each file's sha256. The loader
  (`experiments/gnn/data.py`) follows `gcn/utils.py:load_data` line for line, including the
  Citeseer `tx_extended`/`ty_extended` zero rows for the 15 isolated test-range nodes. The
  pickles are read with a restricted unpickler that resolves only numpy, scipy.sparse and
  defaultdict classes.
- **Graph statistics** after symmetrization and deduplication: Cora has 2708 nodes and 5278
  edges; Citeseer has 3327 nodes and 4552 edges; Pubmed has 19717 nodes and 44324 edges. These
  match the edge counts commonly reported for these graphs (PyG: 10556, 9104 and 88648 directed
  edges).
- **GCN.** Two layers, 16 hidden units, ReLU, dropout 0.5 on the input (sparse dropout) and on
  the hidden layer, no bias, Glorot init. Training uses Adam with lr 0.01 for at most 200
  epochs, with an L2 penalty of 5e-4·½‖W₁‖² on the first layer only. Training stops at epoch
  t > 10 if the validation loss (including the L2 term, as in the original code) exceeds the
  mean of the previous 10. The model at the stopping epoch is evaluated. Features are
  row-normalized and Â = D̃^-1/2(A+I)D̃^-1/2.
- **GAT.** On Cora and Citeseer: 8 heads × 8 hidden units with ELU, then 1 output head; dropout
  0.6 on layer inputs, attention coefficients and projected features; LeakyReLU slope 0.2;
  Adam with lr 0.005 and L2 5e-4 on all parameters. On Pubmed: 8 output heads (averaged), lr
  0.01 and L2 1e-3, as stated in the paper. Early stopping uses patience 100 on validation
  loss and accuracy, following `execute_cora.py`. The checkpoint saved when both improve is
  restored for testing.
- **Seeds and statistics.** Seed s sets `torch.manual_seed(s)`, `numpy` and the dropout
  generator. We report the mean, the sd, and a 95% percentile bootstrap CI of the mean (10,000
  resamples). Verdict rule: the reproduction **agrees** if the published mean lies inside our
  CI. Otherwise we report the gap.

Commands (from the worktree root, with the pinned research environment):

```sh
# first run (its GCN runs are current; its GAT runs are superseded)
python -m experiments.gnn.run --exp EXP-003 --out . --budget-min 35 --gcn-seeds 100 --gat-seeds 20
# current GAT run (both review fixes applied); the GCN runs are copied from the first artifact
python -m experiments.gnn.run --exp EXP-003 --out . --models gat \
    --reuse experiments/runs/2026-12-16/EXP-003-c40d27b6b3f7f216.json --gcn-seeds 100 --gat-seeds 20 --budget-min 22
python -m experiments.gnn.figures experiments/runs/2026-12-16/EXP-003-34e478592cff9c4c.json papers/reproductions/gcn-gat-planetoid
```

## Artifacts, and why two GAT runs were superseded

All three artifacts are kept unchanged (append-only).

| Artifact | Code commit (pre-rebase; tag) | GAT implementation | Status |
|---|---|---|---|
| `EXP-003-c40d27b6b3f7f216.json` | `5b2d12f` (`exp-003-005-provenance`) | no attention-logit biases; one input-dropout mask shared by all heads | GCN runs **current** (reused below). GAT runs **superseded** |
| `EXP-003-5bf104ea814b9886.json` | `97face0` (`exp-gat-rerun-provenance`) | biases restored; mask still shared | GAT runs **superseded** |
| `EXP-003-34e478592cff9c4c.json` | `1291cc2` (`exp-gat-rerun2-provenance`), clean tree | biases restored; an independent input-dropout mask per head | **current**. Holds the GAT runs plus the 300 GCN runs copied from the first artifact (`result.reused_from` records its sha256). Registry status `partial`. GAT re-run: 1,384 s wall and 4,071 s CPU |

Two review findings (Codex, PR #37) showed that the earlier GAT runs did not match the
reference `utils/layers.py` / `models/gat.py`:

1. **Attention-logit biases.** `f_1 = conv1d(seq_fts, 1, 1)` and `f_2` carry trainable biases,
   and the score `f_1 + f_2^T` passes through LeakyReLU *before* the softmax. Our earlier
   claim that the biases cancel was wrong: they change the attention whenever a
   neighbourhood's scores straddle zero.
2. **Input dropout per head.** The reference builds each head with its own `attn_head` call,
   so each head draws an independent input-dropout mask. Our earlier code dropped the input
   once and shared that mask across all 8 heads.

Both are fixed and unit-tested in `tests/test_gnn.py`. The GAT numbers in each version:

| GAT | Published | v1: no bias, shared mask | v2: bias, shared mask | **v3 (current): bias, per-head masks** |
|---|---|---|---|---|
| Cora | 83.0 ± 0.7 | 83.40 [83.17, 83.62] (20) | 83.57 [83.34, 83.80] (20) | **83.14 [82.80, 83.47] (20)** |
| Citeseer | 72.5 ± 0.7 | 72.46 [72.15, 72.77] (12) | 72.22 [71.89, 72.58] (20) | **72.83 [72.48, 73.17] (20)** |
| Pubmed | 79.0 ± 0.3 | not run | 77.93 (3 seeds) | **not run** |

The shared input mask, not the missing biases, accounts for the Cora gap. Restoring the
biases alone moved Cora further *above* the published value (+0.57). Restoring per-head masks
brought it to +0.14, inside our CI.

## Results (test accuracy, %, public split; current artifact)

| Model | Dataset | Published | This lab: mean ± sd | 95% bootstrap CI | n seeds | Published inside CI? |
|---|---|---|---|---|---|---|
| GCN | Cora | 81.5 | 81.47 ± 0.70 | [81.33, 81.61] | 100 | **yes** |
| GCN | Citeseer | 70.3 | 69.97 ± 6.43 | [68.57, 70.94] | 100 | **yes** (see note on 2 early-stopped seeds) |
| GCN | Pubmed | 79.0 | 79.07 ± 0.34 | [79.00, 79.14] | 100 | **no, at the boundary.** The CI's lower edge is 79.003. The published value is rounded to 0.1, so its interval [78.95, 79.05) overlaps our CI |
| GAT | Cora | 83.0 ± 0.7 | 83.14 ± 0.78 | [82.80, 83.47] | 20 | **yes** |
| GAT | Citeseer | 72.5 ± 0.7 | 72.83 ± 0.81 | [72.48, 73.17] | 20 | **yes** |
| GAT | Pubmed | 79.0 ± 0.3 | not run | | 0 | **blocker**: CPU budget |

![reproduction vs published](exp003_accuracy_vs_published.png)
(Data: [exp003_accuracy_vs_published.csv](exp003_accuracy_vs_published.csv), rendered from
the current artifact.)

**Citeseer GCN, early-stopping failure mode.** In 2 of 100 seeds (seeds 20 and 61), Kipf &
Welling's stopping rule ("stop at epoch t > 10 if the validation loss exceeds the mean of the
previous 10") fired at epochs 16 and 14. Those models reached 28.5% and 22.5% test accuracy.
Of the other 98 seeds, 86 ran the full 200 epochs and the rest stopped between epochs 155 and
199. Without the two seeds the mean is 70.88 ± 0.65, with CI [70.75, 71.01], which does not
include 70.3. The headline row above is the pre-specified analysis of all seeds. The exclusion
is a post-hoc sensitivity check and is shown only to make the failure mode visible. The rule we
implemented is the original code's rule; whether it fired at a similar rate in the authors'
100 runs is unknown.

**GAT details (current runs).** Runs lasted 655-1,176 epochs on Cora and 560-1,092 on
Citeseer, so the 100,000-epoch cap was never reached. The restored checkpoints came from epochs
67-797 (Cora) and 54-558 (Citeseer). Test accuracy ranged from 81.5 to 84.8 on Cora and from
71.2 to 73.9 on Citeseer.

## Verdict

- **GCN, Cora and Citeseer:** the published means lie inside our 95% CIs. We reproduce them.
- **GCN, Pubmed:** our mean is 79.07, 0.07 points above the published 79.0. The published value
  sits exactly at our CI's lower edge, and the two agree within the published rounding. We
  count this as agreement and flag it as a boundary case.
- **GAT, Cora:** with the reference-faithful implementation (v3), the published 83.0 lies
  inside our CI (83.14 [82.80, 83.47]). **This changes our earlier conclusion.** We previously
  reported a +0.4 (v1) and then +0.57 (v2) discrepancy. Both came from implementation
  deviations, mainly the shared input-dropout mask.
- **GAT, Citeseer:** the published mean lies inside our CI (72.83 [72.48, 73.17], 20 seeds).
- **GAT, Pubmed:** not reproduced. No v3 seed fit in the budget. The earlier 3-seed v2 estimate
  (77.93) used the superseded implementation and supports no claim.

Overall status: **Preliminary replication by the lab** for GCN (Cora, Citeseer, Pubmed) and
GAT (Cora, Citeseer). GAT Pubmed is open.

## Blockers and failures

- GAT Pubmed has no current-implementation runs. The runner stops starting jobs when its
  budget ends, and every unstarted job is listed in `result.not_run`. This is a compute limit
  on a CPU shared with other agents, not a method failure.
- No job raised an exception in any artifact.

## Deviations from the original implementations

| # | Area | Original | This reproduction | Expected effect |
|---|---|---|---|---|
| 1 | Framework | TensorFlow 1.x | PyTorch 2.15.0+cpu, float32, CPU | Different kernels and summation order |
| 2 | Sparse products | `tf.sparse_tensor_dense_matmul` | scipy CSR float32 inside a custom autograd function (backward uses the precomputed transpose). torch's CPU sparse kernels were 5-20x slower on this machine | Numerically equivalent up to float rounding (unit-tested against dense) |
| 3 | GAT attention | Dense n×n masked softmax (`bias_mat`) | Edge-list softmax with scatter-max subtraction; aggregation via per-head scipy CSR | Same function. Unit-tested against `index_add` |
| 4 | GAT attention-logit biases | `conv1d` for f₁ and f₂ carries a trainable, zero-initialised bias, added before LeakyReLU | Same: trainable zero-initialised scalar biases per head. v1 omitted them on the wrong claim that they cancel (superseded, see above) | None in the current runs |
| 5 | Dropout RNG | TF RNG | numpy PCG64 Bernoulli masks seeded per run (torch's CPU sampler was the bottleneck) | Same distribution, different random stream |
| 6 | GAT input dropout | Dense dropout on dense features, an independent mask per head (`attn_head` is called once per head) | Dropout on stored nonzeros only, an independent mask per head. v1/v2 shared one mask across heads (superseded) | Distributionally identical in v3 (zeros stay zero) |
| 7 | Initialisation | Glorot uniform (TF) | Glorot uniform (torch `xavier_uniform_`, per head for GAT) | Same distribution |
| 8 | Raw self loops | networkx adjacency keeps A_ii = 1 (Citeseer has 124 such nodes, Pubmed 3) before adding I | Same for GCN (`keep_raw_self_loops=True`). GAT only uses the edge pattern | None |
| 9 | Seeds / runs | GCN paper: mean of 100 random initialisations. GAT paper: 100 runs | GCN 100 seeds; GAT 20 (Cora), 20 (Citeseer), 0 (Pubmed) | Wider CIs for GAT; GAT Pubmed untested |
| 10 | GAT max epochs | 100,000 (never reached) | 100,000 (never reached) | None |
| 11 | Parallelism | n/a | 3 worker processes with 1 torch thread each (machine shared with other agents) | None on results |
| 12 | Wall-clock budget | n/a | The runner stops starting new seeds when its budget ends (35 min for the first run, 24 and 22 min for the GAT re-runs). Unstarted jobs are listed in `not_run` | Fewer seeds for configurations late in the queue |

## Limitations

- One implementation by one lab, on one machine. Agreement shows that the published numbers
  can be obtained from the paper's description. It is not independent replication.
- The bootstrap CI covers seed variance on a single fixed split. It does not cover split
  variance, which is known to be large on Planetoid (Shchur et al. 2018, arXiv:1811.05868).
- The published GCN number is a mean of 100 runs with no reported sd, so we compare only means.
