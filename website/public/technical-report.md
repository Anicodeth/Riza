# Initial mechanism probes in confidence calibration and graph diffusion
**Riza Open Research Lab | Technical report 001 | 16 December 2026 | Preliminary**

## Abstract
We independently implement two simplified mechanisms inspired by primary literature: temperature scaling and repeated graph diffusion. Across five seeds, calibration lowers mean held-out synthetic negative log likelihood (NLL), without changing binary classification accuracy. On a synthetic cycle graph, an initial-feature residual retains more initial scalar feature variance than plain propagation at large depths. These results validate code and mechanism behavior within the stated synthetic settings. They do not reproduce the original papers' reported neural-network benchmarks, constitute a novel scientific result, or establish broad transfer.

## Related work
Guo et al. (ICML 2017) study confidence calibration and propose single-parameter temperature scaling [1]. Oono and Suzuki (ICLR 2020) examine the expressive limitations of repeated neural graph propagation under conditions tied to graph spectra [2]. Our probes are deliberately narrower than both studies.

## Experimental design
Calibration: generate latent scores from a normal distribution, simulate binary labels using the logistic function, multiply observed logits by 2.5 to create overconfidence, select temperature by minimum NLL on 1,200 validation samples, and evaluate 2,400 independent IID samples plus 2,400 conditional-shift samples per seed. The shift reduces the latent-label logit coefficient to 0.45. Use seeds 11, 23, 37, 53, 71; test seeds are offset by 10,000 or 20,000. The synthetic setting builds in the mechanism; it tests implementation rather than broad empirical generalization.

Graph diffusion: apply the linear operator x' = (1−α)Px + αx0 to random scalar features on a cycle of 40 nodes with self loops, where P averages each node and its two neighbors. Compare α = 0 and α = 0.15 over depth 0–64 with the same initial signal per seed. Use population variance relative to depth zero; report seed mean and sample SD. No learned weights or graph labels are used.

## Results
| Metric | Raw | Temperature scaled |
|---|---:|---:|
| IID NLL | 0.67215 ± 0.02581 | 0.52852 ± 0.00999 |
| IID ECE (10 bins) | 0.13683 ± 0.00773 | 0.01699 ± 0.00715 |
| IID accuracy | 0.72975 | 0.72975 |
| Shifted NLL | 1.08896 ± 0.03682 | 0.68948 ± 0.01648 |
| Shifted ECE | 0.23448 ± 0.01383 | 0.09919 ± 0.01596 |

Mean ± sample standard deviation across five seeds, not confidence intervals. Temperature scaling improves these selected metrics but retains substantially larger calibration error under the shift than IID. Classification accuracy stays constant because positive temperature cannot reverse a binary logit's sign.

At depth 64, plain diffusion retained 0.01803 ± 0.01476 initial variance; the residual retained 0.17515 ± 0.04909. The difference does not establish preserved class information or better GNN accuracy.

## Theoretical interpretation
For symmetric row-stochastic cycle propagation, the constant eigenmode remains unchanged, and nonconstant modes with eigenvalues of magnitude below one decay geometrically under repeated multiplication by P. Initial residual injection changes the recurrence; in the eigenbasis a nonconstant mode with eigenvalue λ has limiting multiplier α/[1−(1−α)λ] for α>0 under the stated regular-graph assumptions. This explains retention without requiring new learned representations.

## Limitations and future work
Synthetic data, small sample of random seeds, preselected mechanisms, no neural training, a single regular topology, and no independently executed external replication. Expand to trained model calibration with locked splits, heterogeneous graph topology, trainable GNNs, fair matched budgets, uncertainty under stronger shift, and independent replication.

## Reproducibility
Run `python -m lab run --day 2026-12-16 --output ./reproduction` and compare raw results/configurations under `experiments/runs/` and artifact hashes in the journal. Provenance hashes may differ if run dates, commits or environments differ. Compare scientific metrics separately.

## References
[1] C. Guo et al., On Calibration of Modern Neural Networks, ICML, 2017. https://proceedings.mlr.press/v70/guo17a.html

[2] K. Oono and T. Suzuki, Graph Neural Networks Exponentially Lose Expressive Power for Node Classification, ICLR, 2020. https://openreview.net/pdf?id=S1ldO2EFPr
