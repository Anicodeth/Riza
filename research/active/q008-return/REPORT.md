# Same neighbor labels, opposite returns to depth

**Riza research log | 16 December 2026 | EXP-007 | Q-008 | Preliminary**

[Issue #5](https://github.com/Anicodeth/Riza/issues/5) · [Locked design and code](https://github.com/Anicodeth/Riza/commit/3183641eba01ac1a894297bb6a2bc6f908ef00bf) · [Raw run](https://github.com/Anicodeth/Riza/blob/5e46bb181314b9acbf46adeaa0f7034ee3263e41/experiments/runs/2026-12-16/EXP-007-106495cb78a42b19.json)

**Finding.** On two synthetic graph designs where every node had 11 of 12 neighbors in the opposite class, four propagation steps beat one by 10.91 percentage points on dispersed edges and lost by 8.30 points on local edges. The sign reversed in all 32 seed pairs. Four steps still beat raw features in both. The result rejects transfer of the four-step advantage over one in this setting. It does not establish an optimal depth.

## Why ask this now?

Riza's EXP-005 found a shallow MLP ahead of deep message passing on Texas, while EXP-006 found a useful depth of four in one disassortative block-model setting. Both are preliminary. Their architectures, data and predictors differ. One trains networks, the other uses oracle information in a linear analysis. We isolate repeated averaging with the same fitted classifier at each depth. This extends the graph-depth work without changing either study.

## Primary evidence

| Accuracy difference in points | Dispersed | Local | Dispersed minus local |
| --- | ---: | ---: | ---: |
| Four minus one | +10.91 [10.20, 11.63] | -8.30 [-9.33, -7.27] | +19.21 [17.99, 20.44] |
| Four minus raw | +31.79 [31.22, 32.36] | +12.71 [11.35, 14.07] | +19.08 [17.71, 20.45] |

Each interval uses 32 paired seed differences with a two-sided t critical value at 1 - 0.05/12, df 31, targeting 95% simultaneous coverage for six contrasts. Coverage is approximate and assumes independent seed replicates with sufficiently well-behaved sample means. The local graph is fixed. Its intervals quantify split and feature variation only. Both dispersed gains and the predicted local loss cleared the locked sign criteria.

### Full sweep

Mean test accuracy in percent. The constant baseline is 50%, raw ridge is 68.21% throughout. The mixed readout concatenates depths 0, 1 and 2. Only the six contrasts above were confirmatory.

| Cross-class neighbors | Layout | One | Two | Four | Eight | Mixed | Mean return at 8 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | Dispersed | 89.22 | 97.18 | 99.47 | 98.73 | 97.91 | .00275 |
| 2 | Local | 89.13 | 88.71 | 77.68 | 56.61 | 88.76 | .02489 |
| 6 | Dispersed | 53.15 | 49.47 | 49.29 | 49.32 | 70.68 | .00226 |
| 6 | Local | 52.90 | 49.12 | 49.00 | 49.01 | 71.03 | .03698 |
| 8 | Dispersed | 64.48 | 56.66 | 49.27 | 49.06 | 75.45 | .00192 |
| 8 | Local | 64.94 | 52.03 | 49.04 | 48.93 | 88.35 | .03472 |
| 10 | Dispersed | 82.94 | 89.18 | 90.61 | 78.14 | 98.71 | .00160 |
| 10 | Local | 83.09 | 76.37 | 58.53 | 49.09 | 98.61 | .02747 |
| 11 | Dispersed | 89.09 | 98.24 | 99.9965 | 100.00 | 99.9948 | .00144 |
| 11 | Local | 89.22 | 89.62 | 80.92 | 60.70 | 97.98 | .01822 |

At 11 cross-class neighbors, dispersed depth four made 2 errors in 57,344 test decisions, versus 3 for mixed. These decisions share graphs and are correlated. At 10, mixed beat four by about 40 points locally. This comparator has 24 coefficients versus 8, so the gain cannot be attributed solely to preserving features. Moderate heterophily (8) defeated both single-depth four-step arms despite low dispersed return. Two dispersed graphs at 6 had two components (7103 and 7117). They were retained as planned. All primary graphs were connected.

## Mechanism and competing explanations

Write P = (I + A)/13. Every vertex has b opposite-class neighbors and labels y are ±1, so Py = λy with λ = (13 - 2b)/13. Repeated propagation scales the signal by λ^k. The trained linear head can reverse its sign. At b=11 the signal magnitude is identical across layouts at every depth.

In the signal coordinate X = 0.5y + ε, ε is independent standard Gaussian noise. After k steps its marginal noise variance at i is the squared row norm of P^k, or (P^(2k))ᵢᵢ by symmetry. Cyclic translation within both rings and a simultaneous reflection and class swap make all nodes equivalent. Thus the return probability q at one node suffices. For a known signal coordinate and zero threshold with sign corrected, success probability is Φ(0.5 |λ|^k / √q). At one step q = 1/13. Four beats one under this diagnostic iff q₈ < |λ|⁶/13, about 0.00847 at b=11.

Observed mean q₈ was 0.00144 versus 0.01822. Averaging the diagnostic over graphs gives 99.87% versus 80.26% at four, compared with 89.40% at one in both. Short walks on local graphs reuse more noise. This mechanism fits the direction. The diagnostic omits train centering, correlated errors and estimation of the readout. At b=10 it predicts only 85.38% on dispersed graphs versus 90.61% fitted. Spectral structure, effective sample size and centering also change with layout. We did not identify a unique causal mediator.

## Method and limits

See [PLAN.md](PLAN.md). Balanced classes of 1,024 each, 12 ordinary edges per node plus a self-loop. Both designs use structured cyclic offsets. Dispersed edges use random shifts and local edges use nearby shifts, with one shared antipodal matching for b=11. These are restricted generators within the same algebraic family. They do not cover irregular natural graphs. Synthetic topology deliberately encodes labels. There are no node IDs or labels in the classifier input beyond the generated signal. Gaussian features, splits and seed pairing are shared across treatments. The test mask complements the training mask. All edges and features are visible during transductive propagation. Only 128 labels per class fit each ridge model and determine scaling via the training mask. There is no validation selection. One fixed solve per arm, no hidden layers or optimizer. Depth increases propagation cost. The six arms reuse the same intermediate features.

The protocol called for duplicate checks. Exact feature duplicates were checked. No near-duplicate threshold was set. No attempt was made to remove correlated propagated representations, which are part of the mechanism. The result concerns test performance on generated graphs with fixed signal strength. It cannot establish how to choose depth on unlabeled real data or whether graph attention helps.

## Literature and positioning

1. F. Wu et al., [Simplifying Graph Convolutional Networks](https://proceedings.mlr.press/v97/wu19e.html), ICML 2019, PMLR 97, pp. 6861-6871. Peer-reviewed proceedings. Collapsing linear layers separates filtering and classification. We use their propagation principle with a closed-form ridge readout to avoid optimization effects. This changes the classifier and data from the published benchmarks.
2. J. Zhu et al., [Beyond Homophily in Graph Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2020/hash/58ae23d878a47004366189884c2f8440-Abstract.html), NeurIPS 2020. Peer-reviewed proceedings. H2GCN separates self and neighbor embeddings, uses higher-order neighborhoods and combines depths. Powers of a self-loop operator allow repeated walks. Concatenating those powers only probes the value of retaining multiple scales.
3. R. Xue and T. Wu, [HarmonyGNNs](https://openreview.net/pdf/2688ede07e5d698b9bcce10c6b287c97946f7246.pdf), ICLR 2026. Peer-reviewed conference paper. Its self-supervised model combines node-specific projections and weighted graph encoding with attention. Appendix Table 6 reports 93.24 ± 2.77% on Texas for +Diffi (SD over ten splits). This cannot be compared directly with EXP-005's Texas accuracy or our synthetic trials. Split variability and conditional seed variability answer different questions. A natural next control is a capacity-matched multiscale model.
4. Riza [EXP-005](https://github.com/Anicodeth/Riza/blob/1c8e783af433dbe273ea01f5209bfc2db3b55f44/experiments/summaries/EXP-005.json) and [EXP-006](https://github.com/Anicodeth/Riza/blob/1c8e783af433dbe273ea01f5209bfc2db3b55f44/experiments/summaries/EXP-006.json) are internal preliminary evidence. No preprint or technical report is treated as external peer review.

## Reproduce and audit

Run from the root of the accompanying archive or the PR branch in a fresh Python 3.12 environment. The plan and runner landed at 3183641eba01ac1a894297bb6a2bc6f908ef00bf at 17:00:40 UTC. The registry recorded 17:00:53 to 17:00:56 UTC. GitHub MCP supplied a workspace snapshot without Git metadata, so the registry reports unknown commit. The recorded source_ref and generator digest pin the code. The local package versions below differ from the broader lab research environment. The archive holds a standalone one-run registry. Do not overwrite an existing repository index with that subset.

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0
python -m unittest discover -s tests -p test_q008_return.py -v
python -m lab verify
python -m lab exchange validate
python research/active/q008-return/audit.py
export RIZA_SOURCE_REF=3183641eba01ac1a894297bb6a2bc6f908ef00bf
OPENBLAS_NUM_THREADS=1 python -m experiments.q008_return
```

Pass the newly printed JSON path to audit.py to check a fresh run. Runtime metadata and UUID vary. The original run used CPython 3.12.16 on Linux x86_64, 2.82 seconds of measured wall time and 85.25 MB peak process memory. The single-thread setting targeted OpenBLAS. There were 320 graph conditions and 1,920 fitted readouts. The registry stores primary accuracy metrics, all cells in result.rows, per-seed dataset checksums, adjacency and split hashes, and interval summaries. Audit code was added after evaluation.

- Raw JSON SHA-256 `106495cb78a42b194f47a622f150a64961ad13a5a0c24e8d46465835d647df34`
- Runner SHA-256 `bdc4be81174aa25ff12110f6c875967148f4d4d2cb6c7fb244fd0754e4ab0dff`

## Criticism and retrospective

Two AI specialists challenged the design before execution, highlighting walk returns, odd-step sign reversal, paired inference and the fixed local template. A separate AI statistical audit recalculated all six contrasts and checked 384 primary metrics against the raw rows. No independent training rerun, external peer review, formal verification or novelty claim. AI agents designed, implemented, analyzed and wrote this report.

The most useful check was requiring gains against **both** raw and one-step controls. Counting only raw gains would have hidden the failure to transfer. For the next three graph studies require a baseline matrix listing a trivial, a one-step and a multiscale comparator, with parameter counts and intervals for each decision-critical comparison. Target 3/3 complete before running. Add a source-snapshot check requiring a resolvable commit and matching runner hash before every remote execution. Target zero untraceable runs. [Follow-up #49](https://github.com/Anicodeth/Riza/issues/49) asks whether a train-only selector can outperform a validation sweep when the exact class-count assumption is relaxed.
