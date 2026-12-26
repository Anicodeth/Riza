# When eight graph layers fail, what does an initial residual recover?

**Riza Open Research Lab | EXP-013 | 26 December 2026 | Preliminary**  
Graph learning, R-002, Q-006 · [Issue #7](https://github.com/Anicodeth/Riza/issues/7) · [Locked protocol](https://github.com/Anicodeth/Riza/blob/2b8781be7565f9526b9bfdaeaef5bc207b90dd59/research/active/exp013-residual/PREREGISTRATION.md) · [Trial record](https://github.com/Anicodeth/Riza/blob/0e0b9df998fd25264c2494ad1e69ae6978ddc901/experiments/runs/2026-12-26/EXP-013-b70e9c6154467738.json)

On synthetic graphs where most edges connected different classes, feeding the initial representation back at every layer raised mean accuracy from **72.66% to 99.56%**. A plain two-layer network reached **99.45%**. On graphs dominated by same-class edges, the plain eight-layer baseline already reached 99.47%. The proposed gain above two percentage points across both families **failed**. This experiment shows that an intervention can rescue a weak deep baseline without establishing a practical advantage for depth.

## What changed from prior cycles

The [December 16 journal](https://github.com/Anicodeth/Riza/blob/ae6d129fe323f75babb8e3f0858adaee08412624/research-journal/2026-12-16.json) called for trained ablations. [EXP-006](https://github.com/Anicodeth/Riza/blob/ae6d129fe323f75babb8e3f0858adaee08412624/mathematical-proofs/useful-depth/THEORY.md) distinguishes surviving feature variance from class signal. Drafts [#64](https://github.com/Anicodeth/Riza/pull/64) and [#65](https://github.com/Anicodeth/Riza/pull/65) implicate feature scale and effective ridge penalties in linear depth comparisons. [#66](https://github.com/Anicodeth/Riza/pull/66) separates a pooled result from performance under shift. Those are internal leads. Here we trained the encoder, graph layers and readout jointly, evaluated each mixing regime separately, and checked both raw variance and a scale-invariant label diagnostic. We did not rerun those earlier studies.

## Why the theory leaves room for failure

1. K. Oono and T. Suzuki, [Graph Neural Networks Exponentially Lose Expressive Power for Node Classification](https://arxiv.org/pdf/1905.10947), ICLR 2020, peer-reviewed conference paper, author copy v5. Under a spectral contraction condition on propagation and layer weights, distance to a subspace encoding degree and connected components decays exponentially. In simplified notation, a bound proportional to $(s\lambda)^L$ is informative when the weight norm bound $s$ times the contraction factor $\lambda$ is below one. Ordinary centering leaves degree structure. This asymptotic result does not diagnose a specific eight-layer fit with learned weights.
2. M. Chen et al., [Simple and Deep Graph Convolutional Networks](https://proceedings.mlr.press/v119/chen20v/chen20v.pdf), ICML 2020, peer-reviewed, Tables 2 and 3. GCNII combines initial residuals with identity mapping. On Cora the authors report 85.5 ± 0.5% at 64 layers (100 runs, standard deviation, 20 labels per class, 500 validation and 1,000 test nodes). Their table lists 81.5% for a previously reported GCN baseline. They tuned by depth. That comparison does not isolate the skip connection. Here the identity mapping is absent and depths share fixed optimizer settings.
3. M. Scholkemper et al., [Residual Connections and Normalization Can Provably Prevent Oversmoothing in GNNs](https://arxiv.org/pdf/2406.02997), ICLR 2025, peer-reviewed, conference version on arXiv. Reinjection can preserve a richer subspace in linearized dynamics. The direction that separates labels may still be weak or ignored by a learned classifier. Channel normalization, centering and residuals act differently.
4. N. Keriven, [Backward Oversmoothing: why is it hard to train deep Graph Neural Networks?](https://proceedings.mlr.press/v306/keriven26a.html), ICML 2026, peer-reviewed proceedings, abstract-level use. Smoothing of backpropagated errors offers a competing optimization account. Detaching the injected tensor blocks one direct gradient path while leaving the changed forward activations and propagation gradients intact.

All four citations refer to conference papers. The two arXiv files identify their conference versions. No unreviewed preprint or technical report serves as external confirmation of this result.

**A useful limiting case.** Drop the nonlinearities and set layer matrices to identity. For an eigenmode of the symmetric normalized adjacency with eigenvalue $t$, aligned injection of fraction $a$ yields

$$g_L(t)=[(1-a)t]^L+a\sum_{j=0}^{L-1}[(1-a)t]^j.$$

This follows by iterating $g_l=(1-a)t g_{l-1}+a$ from $g_0=1$. In a regular mean-degree approximation with self-loops, the class modes are $11/15$ and $-9/15$. The latter alternates sign across steps. At $a=0.1$ the zero mode also receives gain 0.1. Thus the filter can pass more label signal and more noise simultaneously. These are heuristic modes of the expected graph. Sampled degrees, ReLU masks and learned channel rotations prevent literal extrapolation. In particular, the two families differ in absolute eigenvalue as well as sign.

## Controlled experiment

[Source](https://github.com/Anicodeth/Riza/blob/2b8781be7565f9526b9bfdaeaef5bc207b90dd59/experiments/exp013.py) · [Tests](https://github.com/Anicodeth/Riza/blob/2b8781be7565f9526b9bfdaeaef5bc207b90dd59/tests/test_exp013.py) · [Protocol commit](https://github.com/Anicodeth/Riza/commit/2b8781be7565f9526b9bfdaeaef5bc207b90dd59)

Forty seed blocks (132600 through 132639) each pair two undirected 256-node block graphs. The balanced binary labels shift each of 16 independent Gaussian features by ±0.25. Expected same and cross degrees before self-loops are 12 and 2, then 2 and 12. The two draws share edge uniforms, features, node splits, initialization and shuffle. Each class supplies 16 training, 16 validation and 96 test vertices. Edges and features are transductive. Only training labels enter gradients. Validation log loss chooses among 16 checkpoints, earliest tie. Each selected model is scored on 192 held-out nodes.

The encoder gives $H_0=\mathrm{ReLU}(XW_0)$. Each graph layer gives $H_l=\mathrm{ReLU}(((1-a)P H_{l-1}+a R)W_l)$ with symmetric loop-normalized $P$. Plain sets $a=0$. The other eight-layer arms use $a=0.1$ with aligned $R=H_0$, a fixed node shuffle of $H_0$, or aligned injection with the direct skip gradient stopped. The four deep arms share 2,320 parameters each, width 16 and 80 full-batch Adam steps. The two-layer and feature-only controls use fewer parameters. There is no intercept. Every arm has the same L2 coefficient and learning rate, which does not guarantee equal effective regularization across scales.

## Primary decision

Differences are aligned minus control, in accuracy percentage points. Each interval uses 40 paired differences with 39 degrees of freedom. Bonferroni corrects four two-sided comparisons to 98.75% each. Whole-seed percentile intervals use 10,000 shared resamples. The decision uses the paired t intervals. A win requires all lower bounds above +2. Any upper bound at or below +2 rejects the uniform claim.

| Edges mostly | Control | Mean | Paired SD | t interval | Bootstrap | Wins / ties / losses |
|---|---|---:|---:|---:|---:|---:|
| Same class | Plain 8 | +0.26 | 1.30 | [−0.28, 0.80] | [−0.08, 0.89] | 11 / 24 / 5 |
| Same class | Shuffled 8 | +1.04 | 3.62 | [−0.46, 2.54] | [0.07, 2.77] | 13 / 22 / 5 |
| Cross class | Plain 8 | +26.90 | 23.80 | [17.04, 36.76] | [17.70, 36.25] | 29 / 9 / 2 |
| Cross class | Shuffled 8 | +32.36 | 17.45 | [25.13, 39.58] | [25.39, 39.08] | 40 / 0 / 0 |

The same-class comparison with plain rejects the uniform claim. At the observed baseline even perfect accuracy would add only 0.53 points. A ceiling therefore limits what the test says about the mechanism. Same-class vs shuffled is inconclusive at +2. Its interval changes sign at the lower end across methods. The cross-class comparison with plain has nearly triple the assumed planning SD of 8 points. Both intervals still clear the threshold. Dependence among nodes, graph draws and initializations within a seed is retained. Intervals describe this generator and training procedure, with no separate estimate of optimizer variance on a fixed graph.

## Secondary diagnostics

For centered test embeddings $C$ and centered binary labels $b$, compute $V=\|C\|_F^2/n$ and $F=\|b^T C\|^2/(\|b\|^2\|C\|_F^2)$, setting $F=0$ at exact collapse. F is the fraction of centered energy projected onto the label direction. It is a post hoc diagnostic unavailable during training. It ignores the learned readout and cannot establish accuracy. Global scaling changes V quadratically and leaves F unchanged. The table gives mean accuracy, mean projection, median variance, mean test log loss in nats and median selected epoch.

| Regime | Model | Acc. % | F | V | NLL | Epoch |
|---|---|---:|---:|---:|---:|---:|
| Same | Plain 8 | 99.47 | .905 | 197.19 | .026 | 65 |
| Same | Aligned 8 | 99.73 | .904 | 92.79 | .007 | 62.5 |
| Same | Shuffled 8 | 98.68 | .864 | 62.94 | .040 | 75 |
| Same | Detached 8 | 99.71 | .907 | 92.27 | .009 | 60 |
| Same | Plain 2 | 99.66 | .909 | 83.08 | .009 | 60 |
| Cross | Plain 8 | 72.66 | .648 | .12 | .446 | 80 |
| Cross | Aligned 8 | 99.56 | .860 | 28.65 | .014 | 70 |
| Cross | Shuffled 8 | 67.20 | .214 | .70 | .556 | 37.5 |
| Cross | Detached 8 | 99.52 | .866 | 10.14 | .029 | 80 |
| Cross | Plain 2 | 99.45 | .881 | 63.22 | .018 | 62.5 |
| Both | Feature MLP | 75.78 | .098 | 14.62 | .519 | 20 |

No exact embedding collapse occurred. Aligned increased V over plain on 12/40 same-class and 38/40 cross-class draws. In two same-class cases (132604 and 132619), V rose while both F and accuracy fell. This defeats a deterministic variance proxy. Neither family failed the weaker positive-correlation prediction, though Spearman correlations of paired V and accuracy changes were only +.092 and +.399 respectively. Ties and the ceiling complicate interpretation.

The aligned cross-class gains versus detached and two layers were +0.04 and +0.10 points respectively. Descriptive 98.75% paired intervals were [−0.28, 0.36] and [−0.35, 0.55]. No equivalence margin was set. A fixed shuffle can introduce interference. The detached result weakens a story in which the direct skip gradient is essential here. It does not isolate all optimization effects.

**Exploratory failure analysis.** On 19/40 cross-class graphs plain8 got exactly 96/192 correct. F among those fits ranged from 0.000016 to 0.867. A balanced accuracy count alone cannot distinguish constant predictions, poor rankings or a badly located decision threshold. Validation often picked the final checkpoint for plain8. Missing logits, missing probe fits and the 80-step cap leave these explanations open. [Issue #78](https://github.com/Anicodeth/Riza/issues/78) proposes a training-only logit offset on fresh draws with paired controls.

## Verification, limitations and retrospective

The graph-method and statistics agents independently raised concerns about the shuffle, raw scale, and node dependence before training. Those concerns motivated the dual controls, F and seed-level intervals. A separate AI audit checked all trial keys, split uniqueness, 80 data digests, the four intervals and discordant seeds from stored counts. This is internal criticism. An AI agent wrote, executed and analyzed the experiment. There has been no independent training replication, external review or publication.

The study covers one feature strength, one depth pair, two highly structured binary graph regimes, one initialization per graph and one optimizer schedule. It establishes no result about real networks, arbitrary heterophily or graph Transformers. Next cycle, require **100%** of classification trials to retain labels, logits and predictions keyed to anonymized synthetic node indices. Verify that recomputed accuracy and NLL match every row within 1e-10. Include a lower-signal condition chosen in advance with fresh seeds to reduce ceiling risk. Keep exploratory thresholds out of confirmatory tests.

### Reproduce

Use the branch containing this report. The run used Linux x86-64, CPython 3.12.16, NumPy 2.3.5 and SciPy 1.17.0, different from the repository's optional research pins. The registry measured 28.50 s wall time and 84,471,808 bytes process peak RSS. No failed fits. GitHub MCP supplied the files outside a Git checkout, so the registry reports unknown Git state. Before execution 27 local source, protocol and registry files matched Git blob IDs at the locked commit. The config records the source SHA and runner hash. Protocol commit 05:26:21 UTC, run start 05:26:31 UTC.

~~~sh
export OPENBLAS_NUM_THREADS=1 RIZA_SOURCE_REF=2b8781be7565f9526b9bfdaeaef5bc207b90dd59
python -m unittest discover -s tests -p 'test_exp013.py' -v
python research/active/exp013-residual/analyze.py experiments/runs/2026-12-26/EXP-013-b70e9c6154467738.json
# Optional fresh training on a clean copy appends a new run
timeout 900 python -m experiments.exp013
python -m lab verify
python -m lab exchange validate
~~~

Raw SHA-256: `b70e9c6154467738cb93193ec97e9ae9f955d9671a7c1b46978f7ee1459d90f7`  
Registry chain after entry 33: `2577e2421f0852b0d13ac7f45c7f6e9c08188d82aa11313b548cd5a52ae8ac60`  
Base main: `ae6d129fe323f75babb8e3f0858adaee08412624`. Reproduction should compare trial values. Timestamps, runtime and record hashes change.
