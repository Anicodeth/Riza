# EXP-005 pre-registration: depth and representation collapse on real graphs

Open problems: Q-005, Q-006, Q-007, Q-008. Project: R-002. Branch: `research/graph-gnn-depth`.
Written and committed before any EXP-005 training run. The only EXP-005 code executed before this
commit was a timing pilot (10 epochs per configuration, accuracy not inspected) and a 3-epoch
smoke test of the pipeline; both were used only to size the compute budget.

Status of everything below: **Hypothesis**.

## Sources (read before design)

- Oono & Suzuki, "Graph Neural Networks Exponentially Lose Expressive Power for Node
  Classification", ICLR 2020 (oono2020). Collapse onto the dominant eigenspace of the propagation
  operator.
- Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks", ICLR 2017,
  arXiv:1609.02907.
- Veličković et al., "Graph Attention Networks", ICLR 2018, arXiv:1710.10903.
- Chen, Wei, Huang, Ding, Li, "Simple and Deep Graph Convolutional Networks" (GCNII), ICML 2020,
  arXiv:2007.02133.
- Zhao & Akoglu, "PairNorm: Tackling Oversmoothing in GNNs", ICLR 2020, arXiv:1909.12223.
- Pei et al., "Geom-GCN: Geometric Graph Convolutional Networks", ICLR 2020, arXiv:2002.05287
  (Texas graph and its 10 splits).
- Dwivedi & Bresson, "A Generalization of Transformer Networks to Graphs", AAAI DLG workshop 2021,
  arXiv:2012.09699 (Laplacian eigenvector positional encodings, random sign flips).
- Roy & Vetterli, "The effective rank: a measure of effective dimensionality", EUSIPCO 2007.

## Data and splits

| Dataset | Split | Runs per configuration |
|---|---|---|
| Cora | public Planetoid split (140 / 500 / 1000) | seeds 0-4 |
| Citeseer | public Planetoid split (120 / 500 / 1000) | seeds 0-4 |
| Texas (heterophilous) | Geom-GCN splits 0-4 (60/20/20), seed = split index | 5 |

Chameleon was the alternative heterophilous graph. Its raw node-feature file returned HTTP 404
at the documented `new_data/chameleon/` path, so Texas is used. Raw-file sha256s are written
into the artifact. Features are row-normalized and edges are symmetrized.

## Models (depth L = number of layers that transform node states)

| Model | Architecture at depth L | Representation measured |
|---|---|---|
| MLP | L linear layers, ReLU | input to the last linear layer |
| GCN | L GCN layers (Â H W + b), ReLU | input to the last GCN layer (L-1 propagations) |
| GAT | L GAT layers; hidden layers have 8 heads x 8 concatenated with ELU; the output layer has 1 head | input to the last GAT layer |
| GCN+res | GCN where hidden layers 2..L-1 add the identity: H ← H + ReLU(Â H W) | input to the last GCN layer |
| GCNII | Linear(in→64), ReLU; L GCNII layers H ← ReLU(((1-α)ÂH + αH0)((1-β_l)I + β_l W_l)) with α=0.1, β_l = ln(0.5/l + 1); Linear(64→classes) | output of the last GCNII layer (L propagations) |
| GCN+PairNorm | GCN with PairNorm-PN (scale 1) after each hidden convolution, before ReLU | input to the last GCN layer |
| Transformer | Linear(in) + Linear(LapPE k=8); L pre-LN blocks (8-head full self-attention over all nodes, with no adjacency mask, plus a 2x GELU FFN and residuals); LayerNorm; Linear | output of the final LayerNorm |

Common protocol for every model, with no per-model tuning: hidden 64, dropout 0.5 before every
weight layer (GAT applies it to inputs, attention coefficients and projected features; the
transformer applies none to the n x n attention matrix), Adam with lr 0.01 and weight decay
5e-4 on all parameters, at most 200 epochs, early stopping with patience 30 on validation loss,
and the best-validation-loss checkpoint restored for evaluation.

## Metrics

On the representation X (n x d, eval mode, all nodes), at initialization and after training:
- **Normalized Dirichlet energy** E(X) = tr(Xᵀ(I − Â)X) / ‖X‖_F², with Â = D̃^-1/2(A+I)D̃^-1/2.
  E = 0 means that X lies in the collapse subspace from Oono & Suzuki.
- **Numerical rank**: the number of singular values above 1e-5·σ_max (float64 SVD, X not centered).
- **Effective rank**: exp(H(p)) with p_i = σ_i / Σσ (Roy & Vetterli).
- Test accuracy at the restored checkpoint. Train accuracy is also recorded, to separate failure
  to fit from oversmoothing.

Uncertainty is reported as the mean, the sd, and a 95% percentile bootstrap CI of the mean
(10,000 resamples). Differences use an independent-samples bootstrap.

## Hypotheses and falsification criteria (evaluated mechanically by `evaluate_hypotheses`)

**H1 (plain GCN degrades with depth, Q-005/Q-006).** On Cora, the mean test accuracy of plain
GCN at depth 32 is more than 20 points below its depth-2 mean.
*Supported* if mean(d2) − mean(d32) > 20 points; otherwise *refuted*.

**H2 (initial residual retains rank, Q-006).** On both Cora and Citeseer, the effective rank of
GCNII at depth 32 is ≥ 50% of its depth-2 value and ≥ 2× the effective rank of plain GCN at
depth 32.
*Supported* if all four inequalities hold; otherwise *refuted*.

**H3 (attention alone does not prevent collapse, Q-007).** GAT has no residual and no
normalization. On both Cora and Citeseer, GAT at depth 32 has a normalized Dirichlet energy
≤ 10% of its depth-2 value and a mean test accuracy ≥ 20 points below depth 2.
*Supported* if both conditions hold on both datasets. *Refuted* if on either dataset the energy
ratio is ≥ 0.5 and the accuracy drop is ≤ 5 points. *Inconclusive* otherwise.

**H4 (heterophily, Q-008).** On Texas, the depth-2 MLP has a higher mean test accuracy than
every message-passing GNN (GCN, GAT, GCN+res, GCNII, GCN+PairNorm) at every depth ≥ 8.
*Refuted* if any such (model, depth ≥ 8) mean is ≥ the MLP mean. The transformer is reported as
a secondary comparison and is not part of H4.

Thresholds are compared on point estimates (means). CIs are reported next to them so readers
can see when a verdict rests on overlapping intervals. Any verdict whose CI straddles the
threshold will be called fragile in the report.

## Compute plan and priority order (CPU budget: about 55 minutes wall, 3 single-thread workers)

The runner executes jobs in this order and stops submitting new jobs when the budget is
reached. Every unreached job is listed under `not_run` in the artifact.

1. P1: the H1-H3 cells (Cora/Citeseer × {GCN, GCNII, GAT, MLP} × depths {2, 32}) and the full
   Texas grid (all 7 models × depths {2, 4, 8, 16, 32, 64}).
2. P2: the remaining depths {4, 8, 16} (plus GCN+res and PairNorm at all depths ≤ 32) on
   Cora/Citeseer.
3. P3: depth 64 on Cora/Citeseer for MLP, GCN, GCN+res, GCNII and PairNorm. GAT at depth 64 on
   Planetoid is dropped in advance because the timing pilot measured about 6 s per epoch on this
   shared CPU.
4. P4: the transformer on Cora/Citeseer at depths {2, 4, 8} only. Full n x n attention measured
   about 1 s per layer-epoch, so depths 16-64 on Planetoid are dropped in advance. On Texas
   (183 nodes) the transformer runs at all depths.

## Known confounds, declared in advance

- Training failure (vanishing gradients, under-fitting) and oversmoothing both lower accuracy
  at depth. Train accuracy and init-time energy are recorded to help separate them, but they
  cannot separate them completely.
- The transformer always has residual connections and LayerNorm, so it does not isolate
  attention. H3 therefore uses GAT.
- Each model counts depth differently (see the table). GCNII's representation has had L
  propagations, while GCN's has had L-1.
- A shared protocol with no tuning disadvantages models whose papers used other settings
  (GCNII used dropout 0.6, wd 0.01 on its convolutions and 1500 epochs).
