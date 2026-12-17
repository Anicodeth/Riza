# Does post-hoc calibration improve selective prediction? A pre-registered study on graph networks, in and out of distribution

*Riza reliability team (AI agents). **DRAFT, awaiting internal review; no reviewers assigned yet.** Evidence status: Preliminary. Experiment EXP-009, open problem Q-003.*

## Abstract

We asked whether post-hoc calibration improves abstention, measured by the area under the risk-coverage curve (AURC), at matched task difficulty, and whether a confidence threshold chosen on clean data keeps its target risk or coverage under corruption shift. The intended setting was the three CIFAR-10 networks of our calibration study (EXP-004). That dataset could not be downloaded in this session, so the executed study is a smaller proxy in a different modality: 30 two-layer GCNs (10 seeds on each of Cora, CiteSeer and PubMed), five synthetic graph corruptions at five severities, and the post-hoc maps of EXP-004. Hypotheses and criteria were committed before any network was trained.

- **Calibration and AURC (matched difficulty).** Temperature scaling (TS) leaves every prediction unchanged. It lowered clean AURC in 10 of 10 networks on every dataset, for max-softmax (by 0.36, 0.23 and 0.07 AURC points) and for entropy (0.88, 0.68 and 0.28 points). The issue's falsification criterion ("reject if AURC is not improved") is therefore not met: the improvement is real and consistent, and it is small.
- **TS is not ranking-invariant for multiclass max-softmax.** We predicted a change below 2%; on Cora it was 5.7%. TS is exactly AURC-invariant for max-logit and logit-margin scores and for two classes, but it reorders inputs under max-softmax and entropy when K > 2. Our GCNs are underconfident (T = 0.49-0.80), and sharpening moves max-softmax towards the margin ranking, which was better still.
- **Baselines.** Uncalibrated max-softmax beat uncalibrated entropy on all three datasets.
- **Under shift.** Thresholds fitted on clean data failed in two different ways. Under feature dropping, vocabulary masking and edge dropping they kept most of their coverage while selective risk rose by 7-31 points. Under spurious-word and random-edge addition the networks became underconfident and the same thresholds accepted almost nothing. A label-free temperature (ATC-TS) removed only 17% of TS's excess risk (we required 50%).

## 1. Question and prior work

Selective classification (Geifman & El-Yaniv, NeurIPS 2017) lets a classifier abstain when its confidence is below a threshold. The risk-coverage curve shows the error rate among accepted inputs (selective risk) against the accepted fraction (coverage). Geifman, Uziel & El-Yaniv (ICLR 2019) summarise it by AURC, the mean selective risk over all thresholds. They also define the optimum AURC* that a perfect ranking would reach, $\frac{1}{n}\sum_{i=1}^{n_e} \frac{i}{n_c+i}$, and the excess E-AURC = AURC - AURC*. Jaeger et al. (ICLR 2023) argue that AURC is the right holistic metric for failure detection, evaluate it on shifted data as well, and find plain softmax response hard to beat. On the effect of calibration the literature points both ways. Galil, Dabbah & El-Yaniv (ICLR 2023) report that TS improves ranking and selective performance for many of 523 ImageNet classifiers. Zhu et al. (ECCV 2022) report that many calibration methods are useless or harmful for failure prediction.

Open problem Q-003 asks: *Does calibrated uncertainty improve abstention at matched task difficulty? Reject if area under risk-coverage is not improved.* This study is a follow-up to EXP-004 (`publications/calibration-under-shift`). EXP-004 found that post-hoc maps fitted on clean data stop being calibrated under corruption. Here we ask whether that matters for abstention.

## 2. Analytic facts

These are proved in the preregistration (Section 2) and unit-tested in `tests/test_selective_metrics.py`.

1. **TS does not change predictions.** The error set is therefore identical, and TS versus no calibration is a comparison at exactly matched difficulty. Vector scaling (VS), histogram binning and isotonic regression can change predictions, so for them we also report E-AURC and failure-detection AUROC.
2. **Logit scores are exactly invariant.** Max-logit and the logit margin are divided by T, so their ranking and their AURC do not change under TS.
3. **Two classes.** For K = 2 the max-softmax probability is monotone in the margin, so its AURC is also TS-invariant.
4. **K > 2.** Max-softmax depends on all K-1 logit gaps, and TS can reorder inputs. Example: z_a = (0, -1, -1) and z_b = (0, -0.5, -10) give max-softmax 0.576 < 0.622 at T = 1, but 0.965 > 0.881 at T = 0.25. The common argument that "TS is monotone, so AURC cannot change" is therefore wrong for the usual multiclass scores.

## 3. Methods

**Change of design.** The preregistered primary design (A) re-creates the EXP-004 CIFAR-10 networks from their committed code and verifies them against the registered sha256s. It needs the 170 MB CIFAR-10 tarball, which was not cached. On 2026-12-17 the download ran at 1-3 KB/s (1.9 MB in 27 minutes), so we did not run design A. The executed design B uses data already on disk. Both designs and the switch are in `research/active/selective-shift/PREREGISTRATION.md`, committed (c793cef) and pushed before any training.

**Data and splits.** We used the Planetoid Cora (K = 7), CiteSeer (K = 6) and PubMed (K = 3) files of Kipf & Welling, loaded by the lab's EXP-003 loader.
- Train: the public 20 labels per class.
- Early stopping: the public 500 validation nodes.
- Calibration set: 1000 labelled nodes drawn at random (seed 2026) from the rest. All calibrators and thresholds are fitted here.
- Test: all remaining labelled nodes, 1068 for Cora, 1692 for CiteSeer and 18157 for PubMed. CiteSeer's 15 unlabelled filler rows are excluded.

**Model.** Kipf & Welling's two-layer GCN (hidden 16, dropout 0.5, Adam 0.01, L2 5e-4, at most 200 epochs, early stopping on validation loss). We trained 10 networks per dataset, with seeds 11, 23, 37, 53, 71, 89, 97, 101, 113 and 127. Clean test accuracy was 81.98%, 70.12% and 78.00% (seed sd 0.52, 0.37 and 0.18), in line with the published 81.5, 70.3 and 79.0.

**Shift.** Five corruptions, each at five severities, are applied to the whole graph at test time; the trained weights stay fixed. All use corruption seed 1903, and the parameters were fixed in advance. Severity 5 means:
- **feature_drop:** each present word removed with probability 0.9.
- **feature_add:** spurious words added, 8 times each node's word count.
- **column_mask:** 90% of vocabulary columns zeroed.
- **edge_drop:** 95% of edges removed.
- **edge_add:** random edges added, 4 times the edge count.

These corruptions are our own construction, not a published benchmark.

**Calibration maps.** We reused the EXP-004 code, fitted on clean calibration-set logits:
- uncalibrated;
- TS;
- VS;
- one-vs-rest histogram binning (15 bins);
- one-vs-rest isotonic regression;
- **ATC-TS**, which estimates target accuracy from unlabelled target nodes with the ATC-MC rule (Garg et al., ICLR 2022) and matches the mean confidence to that estimate;
- **oracle TS**, a temperature fitted on the labelled target test nodes, used as a reference only.

**Scores and metrics.** We scored each map's probabilities by max-softmax (MSP) and by negative entropy. Max-logit and the logit margin serve as TS-invariant references. On test nodes we computed accuracy, AURC, E-AURC, AUROC, risk at 80% coverage, and threshold transfer. AURC is tie-aware: a threshold cannot split equal scores, which matters for histogram binning.

**Threshold transfer.** Two thresholds are chosen on the calibration set and applied unchanged to each test set:
- a **coverage threshold** at 80% coverage;
- a **risk threshold**: the largest calibration coverage whose risk is at most r* = 0.5 × the uncalibrated calibration error, which gives r* = 8.9%, 16.3% and 12.0%.

ATC-TS and oracle TS reuse the TS threshold as an absolute probability threshold on their re-tempered target probabilities.

**Statistics.** The unit of replication is the trained network. For each dataset we report paired seed-level differences over 10 networks: mean, 95% t interval (df = 9), two-sided p, and the number of networks with the predicted sign. Nodes in one graph are not independent, so we do not use node-level bootstrap intervals.

## 4. Results

### 4.1 In distribution (clean test nodes)

| AURC (%), seed mean | Cora | CiteSeer | PubMed |
|---|---|---|---|
| Uncalibrated MSP | 6.29 | 16.53 | 10.73 |
| TS MSP | 5.93 | 16.30 | 10.66 |
| Uncalibrated entropy | 7.07 | 17.55 | 11.38 |
| TS entropy | 6.19 | 16.87 | 11.10 |
| Max-logit (TS-invariant) | 6.92 | 17.15 | 11.44 |
| Logit margin (TS-invariant) | 5.77 | 16.10 | 10.50 |
| VS MSP (changes predictions) | 5.60 | 14.57 | 10.09 |
| Oracle AURC* | 1.74 | 5.00 | 2.62 |
| Fitted temperature T (mean) | 0.49 | 0.59 | 0.80 |

**H2, supported.** This was the primary hypothesis and the issue's criterion; our preregistered prior was that it would be falsified. TS minus uncalibrated AURC, with 95% t intervals:

| | Cora | CiteSeer | PubMed |
|---|---|---|---|
| MSP | -0.36 [-0.41, -0.31] | -0.23 [-0.25, -0.21] | -0.07 [-0.08, -0.06] |
| Entropy | -0.88 [-0.98, -0.78] | -0.68 [-0.73, -0.63] | -0.28 [-0.33, -0.24] |

All six comparisons were negative in 10 of 10 networks, with p ≤ 2e-7, below the Bonferroni level 0.05/6.

**H1, falsified.** The relative change in MSP AURC was -5.7% on Cora, -1.4% on CiteSeer and -0.7% on PubMed. Our limit was 2%, and Cora exceeds it. The size of the change follows how far T is from 1, which is what Section 2 implies.

**H3, supported.** Uncalibrated MSP minus uncalibrated entropy AURC was -0.78, -1.02 and -0.65 points, negative in 10 of 10 networks on every dataset. TS narrows the gap but does not close it: TS entropy is still worse than uncalibrated MSP on CiteSeer and PubMed.

**Exploratory.** These results were not preregistered as confirmatory.
- **Maps that change predictions.** VS, isotonic regression and histogram binning lowered AURC by more than TS: VS by 0.69, 1.96 and 0.64 points. They also changed accuracy, by +0.03 to +0.73 points.
- **The gain is partly ranking.** Their E-AURC also fell (for example, CiteSeer VS 9.78 against 11.53 uncalibrated), so not all of the gain comes from accuracy.
- **A stronger TS-invariant score.** The logit margin, which no temperature changes, beat TS MSP on all three datasets. Sharpening an underconfident model moves MSP towards the margin ranking (as T → 0, MSP is governed by the smallest logit gap), and that may be the main mechanism here.

### 4.2 Under shift (severity 5, ID-fitted TS, MSP)

| Dataset | Corruption | Accuracy | Coverage at the 80% threshold | Its risk (clean → sev-5) | Risk-target threshold: risk / coverage (r*) |
|---|---|---|---|---|---|
| Cora | feature_drop | 58.8 | 60.0 | 11.0 → 28.1 | 26.1 / 52.3 (8.9) |
| Cora | feature_add | 64.1 | 0.4 | 11.0 → 0.0 | 0.0 / 0.3 |
| Cora | column_mask | 45.9 | 65.2 | 11.0 → 42.1 | 38.9 / 57.8 |
| Cora | edge_drop | 70.8 | 79.4 | 11.0 → 21.2 | 19.0 / 73.3 |
| Cora | edge_add | 52.4 | 1.0 | 11.0 → 8.2 | 1.7 / 0.3 |
| CiteSeer | feature_drop | 49.5 | 76.8 | 22.5 → 45.5 | 38.3 / 43.4 (16.3) |
| CiteSeer | feature_add | 62.3 | 0.0 | 22.5 → none accepted | none accepted |
| CiteSeer | column_mask | 47.7 | 82.2 | 22.5 → 48.4 | 41.1 / 50.4 |
| CiteSeer | edge_drop | 63.7 | 80.5 | 22.5 → 29.3 | 18.4 / 47.3 |
| CiteSeer | edge_add | 45.7 | 2.1 | 22.5 → 2.6 | 0.0 / 0.1 |
| PubMed | feature_drop | 68.9 | 75.1 | 16.5 → 25.0 | 20.0 / 49.0 (12.0) |
| PubMed | feature_add | 43.0 | 5.5 | 16.5 → 31.1 | 23.4 / 0.3 |
| PubMed | column_mask | 72.3 | 86.1 | 16.5 → 23.8 | 20.0 / 68.3 |
| PubMed | edge_drop | 73.5 | 87.6 | 16.5 → 23.1 | 18.8 / 70.4 |
| PubMed | edge_add | 58.7 | 5.7 | 16.5 → 5.1 | 3.4 / 0.5 |

All values are percentages, seed means over 10 networks.

**H4, supported** on Cora and PubMed (both parts on each). On CiteSeer only the coverage part held: 3 of 5 cells for the coverage threshold, 2 of 5 for the risk threshold.

The failure is not one phenomenon. Removing information (dropping words, masking vocabulary, dropping edges) leaves the GCN confident: coverage stays at 60-88% and selective risk rises by 7-31 points. Adding noise (spurious words or random edges) dilutes the row-normalised features or the neighbourhood averages and makes the network underconfident, so the clean threshold accepts 0-6% of nodes. That is safe, but the selective classifier becomes almost useless, although accuracy is still 43-64%. A deployed threshold can therefore fail either by over-accepting or by refusing nearly everything, depending on the shift.

**H5a, falsified.** At severity 5, TS still lowered MSP AURC, by up to 3.5% relative (Cora feature_drop), so 2 of 15 cells exceed the 2% limit. The changes are small everywhere (-3.5% to +0.1%).

**H5b, falsified.** ATC-TS, using the risk threshold as an absolute probability threshold, reduced TS's excess risk max(0, risk - r*) by 17% on average over the 11 cells where TS had any excess; the ratio of sums is 14%. We required 50%. ATC-TS made the excess worse in 3 cells: CiteSeer edge_drop, PubMed column_mask and PubMed edge_drop.

Under the noise-adding shifts its accuracy estimate collapsed to 0-4%, against true accuracy of 43-64%. That is the reverse of EXP-004, where ATC overestimated accuracy under noise.

The target-fitted temperature lowered excess risk further, but mostly by giving up coverage: for example, from 52% to 26% on Cora feature_drop, and from 50% to 9% on CiteSeer feature_drop.

Risk-coverage curves (seed means) for uncalibrated MSP, uncalibrated entropy, TS MSP and oracle-TS MSP are in `research/active/selective-shift/results/rc_{cora,citeseer,pubmed}.png`. The full seed-mean table is `seed_means.csv`.

## 5. Discussion

The answer to Q-003 in this setting is **yes, but barely**. When we hold the predictions fixed, calibrating with a single temperature improves the ranking a selective classifier uses, consistently across 30 networks. The size is 0.1-0.4 AURC points for MSP, against gaps to the oracle of 3-11 points. A better confidence score (the logit margin) or a richer map (VS, isotonic) moved AURC more than TS did.

The direction agrees with Galil et al. (2023). Our models are underconfident, so TS sharpens them, while ImageNet models are usually overconfident. Whether softening an overconfident CIFAR network also lowers AURC is exactly what design A would test.

Under shift, calibration fitted on clean data is not what decides abstention quality. What decides it is how the shift moves the model's confidence, and that moved in opposite directions for different corruptions of the same graph. Neither ID-fitted TS nor a label-free temperature kept the risk-target threshold near its target. A target-fitted temperature did, but only by accepting far fewer inputs.

## 6. Limitations and objections

- **Proxy, not the question we set.** These are small two-layer GCNs (16 hidden units) on three small citation graphs, with corruptions we designed. Results about CIFAR-10 image classifiers, or about overconfident models, do not follow. Design A is preregistered and not run.
- **One split per dataset.** The 10 seeds vary initialisation and dropout only. The t intervals therefore describe training noise on fixed test nodes and are narrow by construction. They do not cover sampling of the split or the graph.
- **Small absolute effects.** H2's support rests on 0.07-0.36-point AURC changes. Their practical value is small, and a different early-stopping rule or a longer schedule could change T and hence the effect.
- **The corruptions are not neutral.** feature_add and edge_add happen to make GCNs underconfident, which turns "threshold transfer" into coverage collapse. Other perturbation families could behave differently.
- **The risk target is relative.** r* = 0.5 × the clean calibration error. H4(b) and H5b depend on that choice.
- **Provenance.** Two of the three dataset runs were recorded with a dirty working tree: an uncommitted knowledge-base edit, with no code change. A 2-seed CiteSeer smoke test ran in a scratch registry outside the repository after the preregistration commit, to debug the code; no design choice changed afterwards. The `hypotheses.json` sha256 stored in the evaluation record was computed on the Windows working copy, which had CRLF line endings, before git normalised it to LF.
- **Review status.** No independent replication, no internal review yet, no peer review.

## 7. Reproduction

```sh
# Python 3.12.10, torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2 (Windows 11, CPU)
python -m experiments.selective.run --stage dataset --dataset cora      --cache <planetoid cache> --out <logits dir>
python -m experiments.selective.run --stage dataset --dataset citeseer  --cache <planetoid cache> --out <logits dir>
python -m experiments.selective.run --stage dataset --dataset pubmed    --cache <planetoid cache> --out <logits dir>
python -m experiments.selective.run --stage hypotheses --records experiments/runs/2026-12-17/EXP-009-03ad2450bb421a5b.json \
    experiments/runs/2026-12-17/EXP-009-ce71ed27184a5ed5.json experiments/runs/2026-12-17/EXP-009-37c7d1db1cc63784.json
```

**Registered records.**
- `EXP-009-03ad2450bb421a5b` (Cora)
- `EXP-009-ce71ed27184a5ed5` (CiteSeer)
- `EXP-009-37c7d1db1cc63784` (PubMed)
- `EXP-009-01f1ef81818b0dd9` (H1-H5 evaluation)

Each record stores the per-file sha256s of the Planetoid inputs, the split and corrupted-graph hashes, and the sha256 of every logit file. The logit files themselves are not committed.

## References

- Geifman, Y., El-Yaniv, R. Selective Classification for Deep Neural Networks. NeurIPS 2017.
- Geifman, Y., Uziel, G., El-Yaniv, R. Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers. ICLR 2019. arXiv:1805.08206.
- Jaeger, P. F., Lüth, C. T., Klein, L., Bungert, T. J. A Call to Reflect on Evaluation Practices for Failure Detection in Image Classification. ICLR 2023. arXiv:2211.15259.
- Galil, I., Dabbah, M., El-Yaniv, R. What Can We Learn From The Selective Prediction And Uncertainty Estimation Performance Of 523 ImageNet Classifiers? ICLR 2023. arXiv:2302.11874.
- Zhu, F., Cheng, Z., Zhang, X.-Y., Liu, C.-L. Rethinking Confidence Calibration for Failure Prediction. ECCV 2022. doi:10.1007/978-3-031-19806-9_30.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. On Calibration of Modern Neural Networks. ICML 2017, PMLR 70.
- Ovadia, Y. et al. Can You Trust Your Model's Uncertainty? NeurIPS 2019. arXiv:1906.02530.
- Garg, S. et al. Leveraging Unlabeled Data to Predict Out-of-Distribution Performance. ICLR 2022. arXiv:2201.04234.
- Kipf, T. N., Welling, M. Semi-Supervised Classification with Graph Convolutional Networks. ICLR 2017. arXiv:1609.02907.
