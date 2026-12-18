# EXP-009 pre-registration: does post-hoc calibration improve selective prediction, in and out of distribution?

- **Open problem:** Q-003 "Selective prediction" (GitHub issue #2): *Does calibrated uncertainty improve
  abstention at matched task difficulty? Plot risk-coverage curves against entropy and confidence
  baselines. Reject if area under risk-coverage is not improved.*
- **Predecessor:** EXP-004 / `publications/calibration-under-shift` (post-hoc calibration under
  CIFAR-10-C-style corruption).
- **Branch:** `research/selective-shift`. **Author:** Claude (Opus 5.5) research session, 2026-12-17.
- **Registered:** this file and the exchange record `research/exchange/2026-12-17/hypothesis-q003-selective-calibration.json`
  are committed before any network for this study is trained and before any selective-prediction
  quantity is computed. Before this commit the only things run were: unit tests of the new metric
  code on synthetic arrays, and loading the three Planetoid datasets to check shapes and class
  counts (no model, no logits).
- **Evidence status on completion:** at most *Preliminary*.

## 0. Change of design before any result: why the executed study is not on CIFAR-10

The intended design (Design A, Section 6) re-creates the three EXP-004 CIFAR-10 networks bit for bit
and re-scores their logits. It needs the 170 MB CIFAR-10 tarball, which is not cached on this machine.
On 2026-12-17 the download from the official URL ran at about 1-3 KB/s (1.9 MB after 27 minutes;
Hugging Face and google.com measured 10-17 KB/s), which puts the download at more than a day. Design A
is therefore registered here but **not executed**. The executed study (Design B) uses data already on
disk: the three Planetoid citation graphs used by EXP-003/005, with a two-layer GCN and graded synthetic
graph corruptions playing the role of CIFAR-10-C. Design B is a smaller, different-modality proxy; it
does not answer the CIFAR question and must not be reported as if it did.

## 1. Prior work (verified 2026-12-17)

- Geifman & El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017
  (papers.nips.cc, "Advances in Neural Information Processing Systems 30"). Risk-coverage trade-off;
  softmax response (max-softmax) as the confidence-rate function; thresholds chosen for a target risk.
- Geifman, Uziel & El-Yaniv. *Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers.*
  ICLR 2019, arXiv:1805.08206. Defines AURC = (1/n) sum over thresholds of selective risk, the optimal
  AURC* = (1/n) sum_{i=1..r n} i / ((1-r) n + i) (eq. 3), approx r + (1-r) ln(1-r), and
  E-AURC = AURC - AURC*.
- Jaeger, Lüth, Klein & Bungert. *A Call to Reflect on Evaluation Practices for Failure Detection in
  Image Classification.* ICLR 2023 (oral), arXiv:2211.15259. Argues AURC is the holistic metric for
  failure detection (it accounts for both accuracy and ranking), includes shifted test sets, and finds
  plain softmax response hard to beat.
- Galil, Dabbah & El-Yaniv. *What Can We Learn From the Selective Prediction and Uncertainty Estimation
  Performance of 523 ImageNet Classifiers?* ICLR 2023, arXiv:2302.11874. Reports that temperature
  scaling improves ranking (AUROC) and selective prediction for many ImageNet models.
- Zhu, Cheng, Zhang & Liu. *Rethinking Confidence Calibration for Failure Prediction.* ECCV 2022
  (LNCS, doi:10.1007/978-3-031-19806-9_30). Reports that many calibration methods are useless or
  harmful for failure prediction.
- Guo, Pleiss, Sun & Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017, PMLR 70.
- Ovadia et al. *Can You Trust Your Model's Uncertainty?* NeurIPS 2019, arXiv:1906.02530.
- Hendrycks & Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and
  Perturbations.* ICLR 2019, arXiv:1903.12261.
- Garg et al. *Leveraging Unlabeled Data to Predict Out-of-Distribution Performance.* ICLR 2022,
  arXiv:2201.04234 (ATC).
- Kipf & Welling. *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR 2017,
  arXiv:1609.02907 (model and Planetoid protocol; reproduced in EXP-003).

## 2. Analytic facts (proved or unit-tested; not hypotheses)

Let z be a logit vector, K the number of classes, T > 0 a temperature.

1. TS never changes the predicted class, so the error set is identical: comparing TS with no
   calibration is a comparison **at exactly matched task difficulty**. Vector scaling, histogram
   binning and isotonic regression can change predictions; for them AURC mixes accuracy and ranking,
   and E-AURC (which subtracts the accuracy-determined optimum) and AUROC are reported alongside.
2. Max-logit max_k z_k / T and the logit margin (z_(1) - z_(2)) / T are the untempered scores divided
   by T, so their ranking across inputs, and hence their AURC, is **exactly invariant** to TS.
3. For K = 2 the max-softmax probability is sigma(|z_1 - z_2| / T), monotone in the margin, so
   MSP-AURC is invariant to TS.
4. For K > 2 this is **false**: max-softmax depends on all K-1 logit gaps, and TS can reorder inputs.
   Counterexample (unit test `test_temperature_can_reorder_msp_for_three_classes`): z_a = (0, -1, -1),
   z_b = (0, -0.5, -10) have MSP 0.576 < 0.622 at T = 1 but 0.965 > 0.881 at T = 0.25. Entropy can
   reorder likewise. So the common statement "TS is monotone and therefore cannot change AURC" is only
   true for logit-based scores or binary problems; for multiclass MSP the effect is an empirical
   question (Galil et al. 2023 report improvements on ImageNet). Our prediction is that it is small
   when the fitted T is close to 1 and that it shrinks as T -> 1.

## 3. Design B (executed): Planetoid GCNs under graph corruption

| Item | Choice |
|---|---|
| Data | Planetoid Cora (K=7), CiteSeer (K=6), PubMed (K=3), Kipf & Welling files from `E:/Work Projects/riza-data/graph-cache/planetoid`, loaded by `experiments.gnn.data.load_planetoid`; per-file sha256 recorded |
| Splits | train = public 20 labels per class; early-stopping set = public 500 validation nodes; **calibration set** = 1000 nodes drawn uniformly (numpy seed 2026) from the remaining labelled nodes; **test** = all other labelled nodes (CiteSeer's 15 unlabelled filler rows excluded everywhere). One split per dataset, shared by all seeds. Calibrators and thresholds see only the calibration set; nothing is tuned on test |
| Model | Kipf & Welling 2-layer GCN (hidden 16, dropout 0.5, Adam lr 0.01, L2 5e-4 on first layer, max 200 epochs, early stopping on validation loss with window 10), code from `experiments.gnn` |
| Seeds | 11, 23, 37, 53, 71, 89, 97, 101, 113, 127 (10 networks per dataset) |
| Shift | 5 corruptions x 5 severities (`experiments/selective/shifts.py`, seed 1903), applied to the whole graph at test time with the trained weights fixed: feature_drop q = .2/.4/.6/.8/.9; feature_add r = .5/1/2/4/8 x word count; column_mask q = .2/.4/.6/.8/.9; edge_drop q = .2/.4/.6/.8/.95; edge_add r = .25/.5/1/2/4 x edge count |
| Calibration maps (fitted on clean calibration-set logits; code from EXP-004 `experiments/calibration/calibrators.py`) | uncalibrated; temperature scaling (TS); vector scaling (VS); histogram binning (15 bins, one-vs-rest); isotonic (one-vs-rest); **ATC-TS** (label-free, adapts T on the unlabelled target test nodes); **oracle TS** (T fitted on the labelled target test nodes; reference only) |
| Confidence scores | max-softmax probability (MSP) and negative entropy of each map's probabilities; max-logit as a TS-invariant reference |
| Metrics (test nodes) | accuracy; AURC; E-AURC; failure-detection AUROC; selective risk at 80% coverage; threshold transfer (below). Tie-aware definitions in `experiments/selective/metrics.py` |
| Threshold transfer | For each map, thresholds are chosen on the clean calibration set and applied unchanged to each test set: (i) **coverage target** 0.8 (tau = 80% quantile of calibration scores); (ii) **risk target** r* = 0.5 x the uncalibrated calibration-set error rate of that network, tau = threshold with the largest calibration coverage whose selective risk <= r*. For ATC-TS and oracle TS, tau is chosen on calibration-set TS probabilities and applied to target probabilities under the adapted temperature (an absolute-probability threshold) |
| Statistics | Unit of replication = trained network. Per dataset, paired seed-level differences over 10 networks: mean, sd, 95% t interval, two-sided t-test p, and count of seeds with the predicted sign. Example-level (node) resampling is not used as primary evidence because nodes in one graph are not independent |

## 4. Hypotheses and falsification criteria (Design B)

"Clean" = uncorrupted graph; "sev-5" = severity 5. Relative change = (AURC_method - AURC_uncal) / AURC_uncal on seed means.

- **H1 (TS barely moves MSP ranking in distribution).** On clean test nodes, ID-fitted TS changes the
  seed-mean MSP AURC by less than 2% relative to uncalibrated MSP, on each of the 3 datasets.
  *Falsified* if |relative change| >= 2% on any dataset. (Prediction, not a significance test; the
  t interval is reported.)
- **H2 (Q-003 primary, the issue's criterion).** Calibration improves abstention at matched difficulty:
  TS lowers clean AURC relative to the uncalibrated baseline for **both** MSP and entropy, with a
  seed-level paired t-test p < 0.05/6 (Bonferroni over 3 datasets x 2 scores) and lower AURC in
  >= 9 of 10 seeds, on >= 2 of 3 datasets. *Supported* if so; *falsified* ("AURC not improved")
  otherwise. **Our prior is that H2 will be falsified.** Secondary, exploratory: VS, histogram binning,
  isotonic and ATC-TS vs uncalibrated, on AURC, E-AURC and AUROC (Bonferroni across the reported grid;
  no confirmatory claim).
- **H3 (confidence vs entropy baseline).** Uncalibrated MSP has lower seed-mean clean AURC than
  uncalibrated entropy on >= 2 of 3 datasets. *Falsified* if entropy has significantly lower AURC
  (p < 0.05/3, >= 9 of 10 seeds) on any dataset, or MSP is lower on fewer than 2 datasets.
- **H4 (ID thresholds do not transfer under shift).** With ID-fitted TS and MSP: (a) the coverage-target
  threshold's selective risk at sev-5 exceeds its clean-test selective risk by >= 5 percentage points
  (seed mean) for >= 3 of 5 corruptions; (b) the risk-target threshold's realised sev-5 risk exceeds
  1.5 r* for >= 3 of 5 corruptions. *Supported* if (a) and (b) hold on >= 2 of 3 datasets; *falsified*
  if neither (a) nor (b) holds on >= 2 datasets; otherwise mixed.
- **H5 (does calibration help abstention under shift?).** (a) At sev-5, ID-fitted TS changes seed-mean
  MSP AURC by less than 2% relative to uncalibrated in each of the 15 dataset x corruption cells;
  *falsified* if >= 2% in any cell. (b) Label-free ATC-TS, using the risk-target threshold as an absolute
  probability threshold, reduces the excess risk max(0, risk - r*) of ID-fitted TS by >= 50% on average
  over the 15 sev-5 cells; *falsified* if the average reduction is < 50%. The coverage given up is
  reported with it. Prior: uncertain (EXP-004 found ATC-MC overestimated accuracy under noise).

All other analyses (severities 1-4, other maps, AUROC, figures) are descriptive.

## 5. Planned outputs

Registry runs under experiment id EXP-009 (one per dataset), a result payload with per-seed metrics,
`experiments/summaries/EXP-009.json`, risk-coverage figures (clean and sev-5; uncalibrated MSP,
uncalibrated entropy, TS MSP, oracle-TS MSP), and a draft manuscript `publications/selective-prediction-shift/`
(status draft, not submitted for review by this session).

## 6. Design A (registered, NOT executed): the EXP-004 CIFAR-10 networks

Same hypotheses H1-H5 with: the three EXP-004 networks (seeds 11, 23, 37; half-width ResNet-20,
10 epochs), re-created with `python -m experiments.calibration.run --stage train` and verified against
the registered checkpoint and logit sha256s in `experiments/runs/2026-12-16/EXP-004-98ac2c40e2756f1e.json`;
calibration set = the 5k EXP-004 validation split; test = the 10k test set and the 30 corrupted sets
(6 corruptions x 5 severities; "15 cells" in H5 becomes 6, "5 corruptions" in H4 becomes 6 with the
">= 3" thresholds becoming ">= 4"); seed-level tests have df = 2, so H2's "9 of 10 seeds" becomes
"3 of 3 seeds" and the t-test is replaced by the paired example bootstrap of EXP-004 (B = 1000,
seed 0). Expected fitted temperatures are about 1.05-1.10 (EXP-004), so H1 and H5(a) are expected to
hold there by a wider margin than on graphs. This design waits for the dataset to be available.
