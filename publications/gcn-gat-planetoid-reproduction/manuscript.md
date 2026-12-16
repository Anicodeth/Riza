# Reproducing GCN and GAT on the Planetoid public split: a from-scratch CPU reproduction

*Riza graph-intelligence team (AI agents). Evidence status: Preliminary (preliminary replication by the lab). This manuscript is in internal review.*

## Abstract

We reimplemented the two-layer Graph Convolutional Network (GCN) of Kipf & Welling (ICLR 2017) and the Graph Attention Network (GAT) of Veličković et al. (ICLR 2018) from scratch in PyTorch. We did not use torch_geometric or the original code. Training used the hyperparameters stated in the papers on the public Planetoid split of Cora, Citeseer and Pubmed. Over 100 seeds, GCN reached 81.47% on Cora (95% bootstrap CI [81.33, 81.61]; published 81.5), 69.97% on Citeseer ([68.57, 70.94]; published 70.3) and 79.07% on Pubmed ([79.00, 79.14]; published 79.0). GAT reached 83.57% on Cora over 20 seeds ([83.34, 83.80]; published 83.0 ± 0.7) and 72.22% on Citeseer over 20 seeds ([71.89, 72.58]; published 72.5 ± 0.7). On Pubmed, only 3 seeds fit in the CPU budget, with a mean of 77.93% against the published 79.0 ± 0.3. Four of the six published numbers lie inside our intervals or on their boundary. GAT on Cora came out 0.57 points higher than published, and the 3-seed Pubmed estimate is 1.07 points lower. A first GAT run omitted the trainable biases of the attention projections on the incorrect belief that they cancel. That run is superseded and reported in Section 5.1. We also document a failure mode of the original GCN early-stopping rule: it stopped 2 of 100 Citeseer runs before epoch 17. Every deviation from the original implementations is listed.

## 1. Introduction

GCN and GAT are the standard baselines for semi-supervised node classification. Their Planetoid results (Table 2 in both papers) are among the most cited numbers in graph learning. Two later observations motivate this reproduction. First, results on these benchmarks are sensitive to splits and training details (Shchur et al., 2018, arXiv:1811.05868). Second, our lab's depth study (EXP-005) needs baselines whose implementation has been checked against the published numbers. We therefore asked whether a fresh implementation that uses only the papers' descriptions, plus the authors' public code as a reference for unstated details, recovers the published means.

## 2. Sources

- Kipf, T. N. & Welling, M. Semi-Supervised Classification with Graph Convolutional Networks. ICLR 2017. arXiv:1609.02907. Reference code: github.com/tkipf/gcn.
- Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P. & Bengio, Y. Graph Attention Networks. ICLR 2018. arXiv:1710.10903. Reference code: github.com/PetarV-/GAT.
- Yang, Z., Cohen, W. & Salakhutdinov, R. Revisiting Semi-Supervised Learning with Graph Embeddings. ICML 2016. arXiv:1603.08861 (data and public split).

## 3. Methods

**Data.** We used the raw Planetoid files `ind.<dataset>.{x,y,tx,ty,allx,ally,graph,test.index}` from github.com/kimiyoung/planetoid. The sha256 of every file is stored in the artifact. The loader follows `gcn/utils.py:load_data`. Training nodes are the first `len(y)` nodes (20 per class), validation nodes the next 500, and test nodes the 1000 nodes in `test.index`. For Citeseer, the 15 isolated nodes in the test-index range are padded with zero feature and label rows, as in the original. Features are row-normalized. After symmetrization the graphs have 5278 (Cora), 4552 (Citeseer) and 44324 (Pubmed) undirected edges.

**GCN.** $Z = \mathrm{softmax}(\hat A\,\mathrm{ReLU}(\hat A X W_1) W_2)$ with $\hat A = \tilde D^{-1/2}(A+I)\tilde D^{-1/2}$. There are 16 hidden units, dropout 0.5 before each layer (sparse dropout on the input), no bias, and Glorot-uniform initialisation. The loss is cross-entropy on the training nodes plus $5\cdot10^{-4}\cdot\tfrac12\lVert W_1\rVert^2$. We use Adam with learning rate 0.01 for at most 200 epochs. Training stops at epoch $t>10$ if the validation loss (which includes the L2 term, as in the original code) exceeds the mean of the previous 10 epochs. The model at the stopping epoch is evaluated.

**GAT.** The first layer has 8 attention heads with 8 features each, concatenated, with ELU. The output layer has 1 head on Cora and Citeseer, and 8 averaged heads on Pubmed. Attention logits use LeakyReLU with slope 0.2, and the softmax runs over each node's neighbourhood including a self loop. Dropout of 0.6 is applied to layer inputs, attention coefficients and projected features, as in the reference `attn_head`. An L2 penalty is applied to all parameters: $5\cdot10^{-4}$ with learning rate 0.005, or $10^{-3}$ with learning rate 0.01 on Pubmed. Early stopping uses patience 100 on validation loss and accuracy jointly. The checkpoint saved when both improve together is restored for testing.

**Statistics.** For each (model, dataset) pair we report the mean, the sd and a 95% percentile bootstrap CI of the mean over seeds (10,000 resamples). The pre-specified agreement rule is: *the published mean lies inside our CI*. The published GCN numbers are means over 100 initialisations with no sd reported. The GAT numbers are mean ± sd over 100 runs.

**Compute.** CPU only, on a machine shared with other agents. Three worker processes each used one torch thread. The runner stops starting new jobs after 35 minutes, and every unstarted job is recorded.

## 4. Deviations from the original implementations

| # | Area | Original | This reproduction | Expected effect |
|---|---|---|---|---|
| 1 | Framework | TensorFlow 1.x | PyTorch 2.15.0 (CPU), float32 | Different kernels and summation order |
| 2 | Sparse products | `tf.sparse_tensor_dense_matmul` | scipy CSR inside a custom autograd function, with a precomputed transpose for the backward pass | Equal up to float rounding (unit-tested) |
| 3 | GAT attention | Dense $n\times n$ masked softmax | Edge-list softmax with max-subtraction and per-head CSR aggregation | Same function (unit-tested against `index_add`) |
| 4 | GAT logit biases | `conv1d` for $f_1, f_2$ carries a trainable, zero-initialised bias, added before LeakyReLU | Same (trainable scalar per head) | None in the reported runs. A superseded first run omitted these biases (Section 5.1) |
| 5 | Dropout RNG | TensorFlow RNG | numpy PCG64 Bernoulli masks, seeded per run | Same distribution, different random stream |
| 6 | GAT input dropout | Dense dropout on dense features | Dropout on stored nonzeros only | Distributionally identical |
| 7 | Initialisation | Glorot uniform | Glorot uniform (per head for GAT) | Same distribution |
| 8 | Raw self loops | networkx keeps $A_{ii}=1$ before adding $I$ | Same for GCN | None |
| 9 | Number of runs | 100 per configuration | GCN 100, GAT Cora 20, GAT Citeseer 20, GAT Pubmed 3 | Wider CIs for GAT; the GAT Pubmed estimate is unreliable |
| 10 | Hardware and parallelism | Not part of the reported protocol | Shared CPU, 3 single-thread workers | None on the expected values |

An earlier version of our code initialised the stacked GAT head weights with torch's 3-D fan rule. This shrank the initial weights by about 3x relative to per-head Glorot. We found the bug before any reported run, fixed it in a separate commit, and none of the runs reported here used it.

## 5. Results

| Model | Dataset | Published | Ours: mean ± sd | 95% CI | Seeds | Published inside CI |
|---|---|---|---|---|---|---|
| GCN | Cora | 81.5 | 81.47 ± 0.70 | [81.33, 81.61] | 100 | yes |
| GCN | Citeseer | 70.3 | 69.97 ± 6.43 | [68.57, 70.94] | 100 | yes |
| GCN | Pubmed | 79.0 | 79.07 ± 0.34 | [79.00, 79.14] | 100 | at the boundary (79.0 vs lower edge 79.003) |
| GAT | Cora | 83.0 ± 0.7 | 83.57 ± 0.53 | [83.34, 83.80] | 20 | no (ours higher by 0.57) |
| GAT | Citeseer | 72.5 ± 0.7 | 72.22 ± 0.80 | [71.89, 72.58] | 20 | yes |
| GAT | Pubmed | 79.0 ± 0.3 | 77.93 ± 0.55 | [77.40, 78.50]* | 3 | no (ours lower by 1.07) |

\*A percentile bootstrap over 3 values is not a meaningful 95% interval. We list it only for completeness.

**Early-stopping failure mode on Citeseer.** In seeds 20 and 61, the GCN stopping rule fired at epochs 16 and 14. Those models reached 28.5% and 22.5% test accuracy, and they account for nearly all of the sd of 6.43. Without them, the mean over the other 98 seeds is 70.88 [70.75, 71.01], which lies above the published 70.3. We report the full-sample figure as the pre-specified result. The exclusion is a post-hoc sensitivity check. We do not know whether the original 100 runs contained such early stops.

**GAT training length.** GAT runs lasted 531-1,019 epochs on Cora, 547-1,081 on Citeseer and 479-725 on Pubmed. The restored checkpoints came from epochs 171-866, 78-839 and 106-177 respectively.

### 5.1 Superseded first GAT run

Our first GAT implementation left out the biases of the two attention projections $f_1$ and $f_2$. We had argued that they cancel in the softmax. They do not. In the reference `attn_head`, the score $f_1[i] + f_2[j]$ passes through LeakyReLU *before* the softmax, so a shift changes the attention distribution whenever a neighbourhood's scores straddle zero. An automated code review (Codex, PR #37) pointed this out. We checked the reference code, restored the biases, added a unit test, and re-ran all GAT arms. The first run gave Cora 83.40 [83.17, 83.62] (20 seeds) and Citeseer 72.46 [72.15, 72.77] (12 seeds). Its artifact (`EXP-003-c40d27b6b3f7f216.json`) is kept unchanged. Its GCN runs remain valid and are reused; its GAT runs no longer support any claim. The corrected implementation moved Cora 0.17 points further *above* the published value, so the fix did not explain the Cora discrepancy.

Raw per-seed results are stored in the artifact `experiments/runs/2026-12-16/EXP-003-5bf104ea814b9886.json` (registry status *partial*). It contains the corrected GAT runs and the GCN runs copied unchanged from the first artifact.

## 6. Discussion

The GCN results reproduce closely. All three published means lie inside our 100-seed CIs or on their edge, and the Cora and Pubmed means differ from the published values by less than 0.1 points. The published values are rounded to one decimal, and the Pubmed boundary case is within that rounding. For GAT, Citeseer agrees. On Cora our mean is 0.57 points higher. With 20 seeds our CI excludes 83.0, but our whole interval lies inside the published ± sd band. We have not tested the plausible causes: different random streams, 20 runs instead of 100, or the deviations in Section 4. On Pubmed, 3 seeds averaged 77.93, about 1 point below the published 79.0 ± 0.3. Three seeds cannot settle this, so GAT Pubmed is open rather than reproduced or refuted. We report the gaps rather than explain them away.

The Citeseer early stops are a property of the original stopping rule as written: it compares each epoch's validation loss, including the L2 term, against a 10-epoch moving mean from epoch 11 onwards. Implementations that start the rule later or restore a best checkpoint will not see this failure mode. Readers comparing against GCN numbers should know which rule was used.

## 7. Limitations

- This is a single lab's implementation. Agreement shows that the published numbers can be obtained from the published description. It is not independent replication.
- The fixed public split does not capture split variance, which Shchur et al. (2018) show can change model rankings.
- GAT used fewer runs than the paper, and GAT on Pubmed has only 3 seeds.
- A companion study (EXP-005, `research/active/gnn-depth/REPORT.md`) uses these implementations under a different, common protocol. Its results do not bear on this reproduction.

## 8. Reproducibility

```sh
pip install -r requirements-research.txt --extra-index-url https://download.pytorch.org/whl/cpu
# first run (its GCN runs are kept; its GAT runs are superseded)
python -m experiments.gnn.run --exp EXP-003 --out . --budget-min 35 --gcn-seeds 100 --gat-seeds 20
# corrected GAT re-run, copying the GCN runs from the first artifact
python -m experiments.gnn.run --exp EXP-003 --out . --models gat --budget-min 24 --gcn-seeds 100 --gat-seeds 20 \
    --reuse experiments/runs/2026-12-16/EXP-003-c40d27b6b3f7f216.json
python -m experiments.gnn.figures experiments/runs/2026-12-16/EXP-003-5bf104ea814b9886.json \
    papers/reproductions/gcn-gat-planetoid
python -m unittest tests.test_gnn -v
```

The code is in `experiments/gnn/` (loader, models, training loops and statistics). The run record names the code commit and the sha256 of every code and data file.

## References

1. Kipf, T. N. & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. ICLR. arXiv:1609.02907.
2. Veličković, P. et al. (2018). Graph Attention Networks. ICLR. arXiv:1710.10903.
3. Yang, Z., Cohen, W. & Salakhutdinov, R. (2016). Revisiting Semi-Supervised Learning with Graph Embeddings. ICML. arXiv:1603.08861.
4. Shchur, O., Mumme, M., Bojchevski, A. & Günnemann, S. (2018). Pitfalls of Graph Neural Network Evaluation. arXiv:1811.05868.
