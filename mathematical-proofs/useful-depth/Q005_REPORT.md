# Q-005 (issue #6): does the spectral gap predict feature-variance loss?

**Status:** Preliminary (registered run, internal analysis, no independent review).
**Artifact:** `experiments/runs/2026-12-16/EXP-006.q005-1348f4b6dda8505a.json` (registry status `completed`).
Two earlier attempts are kept as superseded records, both status `partial`:
* `EXP-006.q005-1b657566140170fe.json`: the noise moment was computed as tr/n − ‖Â^L𝟙‖²/n², which cancels catastrophically.
* `EXP-006.q005-d91229bd26ac1169.json`: the λ = 1 weight carried ~1e-16 rounding, so the floor was not exactly 0 on regular graphs.

In both, R1's "failure" was a numerical artifact of my own evaluation. The protocol was not changed. Only the evaluation of the exact formula was fixed. Code: `numerical/q005_variance.py`, with the protocol in its docstring, pre-registered before the first run.

## Protocol
* **Graphs and operator.** n ≈ 400 graphs from 7 families (cycle, torus grid, open grid, random 3- and 10-regular, Erdős–Rényi with d̄ = 6, Barabási–Albert with m = 3). Random families use 3 seeds, for 15 graphs in total. Propagation uses the GCN operator Â (symmetric, self-loops).
* **Quantity.** V_L = E Var_n(Â^L g)/E Var_n(g) for white noise, at L ∈ {1, 2, 4, 8, 16, 32, 64}, from 2000 Monte Carlo draws.
* **R1 (lab):** V_L = N_{2L}·n/(n−1), with N_{2L} = (1/n)Σ_k λ_k^{2L}(1−c_k²). It is falsified if MC disagrees by more than 4 SE.
* **R2 (folklore, spectral gap):** V_L ≈ λ★^{2L}, with λ★ = max non-trivial |λ|. It is rejected for a graph if the |log10| error exceeds 0.5 at any L ≥ 8.
* **R3 (lab, degree floor):** V_L → (1/n)Σ_C(1−c_C²)·n/(n−1). This is nonzero on irregular graphs and 0 on regular ones.

## Results
| Family | λ★ | κ | R1 (max abs z) | R2 log10 error at L=8 / L=64 | Asymptotic slope ratio (L=32–64) / gap slope | V₆₄ / floor |
|---|---|---|---|---|---|---|
| cycle 400 | 0.9999 | 0 | 1.91 | 0.93 / 1.39 | 69 (not yet asymptotic) | regular |
| torus 20×20 | 0.9804 | 0 | 3.82 | 1.52 / 1.97 | 1.15 | regular |
| open grid 20×20 | 0.9948 | 0.002 | 0.86 | 1.51 / 2.14 | 2.16 | 692 (not converged) |
| random 3-regular (3 seeds) | 0.953–0.957 | 0 | ≤ 2.89 | 1.32–1.35 / 2.25–2.37 | 1.23–1.28 | regular |
| random 10-regular (3 seeds) | 0.614–0.631 | 0 | ≤ 2.21 | 1.63–1.75 / 2.40–2.58 | 1.01–1.02 | regular |
| Erdős–Rényi d̄=6 (3 seeds) | 0.775–0.807 | 0.027–0.031 | ≤ 1.87 | 1.54–1.68 / 7.79–10.04 | 0 (floor) | 1.0000 |
| Barabási–Albert m=3 (3 seeds) | 0.752–0.767 | 0.091–0.096 | ≤ 1.82 | 1.29–1.39 / 11.14–12.19 | 0 (floor) | 1.0000 |

## Answer to the question
* The exact relation R1 holds in all 15 graphs. It is an identity, so this mainly validates the code; see THEORY Prop. C.
* The spectral gap alone (R2) **fails in every family**. It is off by 1 to 1.75 orders of magnitude already at L = 8.
* The gap gives the asymptotic decay **rate** only on regular graphs, and only once L is past the mixing scale: the slope ratio is 1.01 on 10-regular expanders and 1.15 to 1.28 on the torus and 3-regular graphs. On the cycle (mixing time ~n²) it is irrelevant at L ≤ 64.
* The gap never gives the **level**: it misses the factor (multiplicity/n), about 2.3 to 2.6 orders on regular graphs at L = 64.
* On irregular graphs the gap is wrong in kind. Variance loss **stops at the degree floor κ/n** (V₆₄/floor = 1.0000 on every Erdős–Rényi and Barabási–Albert graph), while the gap predicts continued decay.

**Falsification criterion of the issue** ("reject if the proposed relation fails under controlled graph families"): the gap-only relation is rejected. The lab's spectral relation (R1, with the R3 floor) survives every family tested.

## Limitations
* White-noise propagation only (no labels, no training), at n ≈ 400.
* One operator: symmetric normalization with self-loops. The random-walk operator D̃⁻¹Ã has a constant stationary vector, so its floor behaves differently (THEORY Prop. C(v)).
* L ≤ 64, so slowly mixing graphs (the cycle, the open grid) are pre-asymptotic.
* 3 seeds per random family.
* No independent review yet. Per the issue's deliverables, it should be requested before this is treated as settled.
