---
name: model-architecture-design
description: Design or modify a model architecture around an explicit inductive-bias hypothesis, with parameter and FLOP matching against baselines, initialization and scaling sanity checks, and built-in ablation switches.
version: 1.0.0
---
# Model Architecture Design

## Objective
Produce architectures whose comparison with baselines isolates the proposed mechanism rather than
differences in capacity, compute, initialization or tuning effort.

## Inputs
- A `Hypothesis` stating which inductive bias should help, on which data, and why.
- Baseline architectures from the literature with their reported configurations.
- A compute budget (parameters, training FLOPs, wall time, memory).

## Outputs
- An architecture specification: layer list, tensor shapes, parameter count, forward FLOPs per
  example, memory estimate, initialization scheme, normalization and residual placement.
- A configuration in which every novel component can be disabled by a flag (ablation hooks),
  yielding the baseline when all flags are off where possible.
- A budget-matching table (parameters, FLOPs, tuning trials) for proposed model and baselines.
- Sanity-check results logged through `lab/registry.py`.

## Method
1. State the inductive bias explicitly (equivariance, locality, recurrence, sparsity, residual
   memory of the input) and the data property it exploits; list where it should not help, as a
   negative control.
2. Start from the strongest baseline and add one mechanism at a time.
3. Match budgets: parameter count within 5% and forward FLOPs within 10% of the main baseline, or
   report results along a parameter/FLOP sweep. Count FLOPs analytically (multiply-adds per layer)
   and cross-check with a profiler when available.
4. Initialization: use variance-preserving schemes (Glorot for tanh/linear, He for ReLU), scale
   residual branches (for example zero-initialized last layer or 1/sqrt(depth)) and verify
   activation and gradient norms are within an order of magnitude across layers at initialization.
5. Sanity checks before full runs: overfit a batch of 32 to near-zero loss; loss at initialization
   matches the theoretical value (ln C for C-class softmax); output invariant or equivariant as
   designed under the relevant transformation; gradient check on a small instance.
6. Scaling sanity: run at 3 or more widths or depths; the trend should be monotone or explained.
   For graph models, plot representation variance or Dirichlet energy against depth (R-002).
7. Ablation hooks: each component has a flag and is listed for `ablation-studies`.
8. Record parameter count, FLOPs and config in the registry run (`config=`).

## Tools and references
- PyTorch or JAX in research environments (`requirements-research.txt`); stdlib for analytic FLOP counts.
- He et al., Delving deep into rectifiers (ICCV 2015); Glorot and Bengio (AISTATS 2010);
  Kaplan et al., Scaling laws for neural language models (2020) for scaling sanity.
- Companion skills: `ablation-studies`, `benchmark-evaluation`, `research-engineering`.

## Example
R-002 successor to EXP-002: compare a GCN, a GCN with 0.15 initial-residual connections and a GAT
at depths 2, 4, 8, 16, 32 on a fixed node-classification split. Hidden width is chosen per model so
parameter counts match within 5% at each depth; the residual flag reduces the model exactly to the
GCN when off. Before training, the initial-residual model's activation variance at depth 32 is
checked against the analytic prediction from EXP-002's linear diffusion fixed point; a mismatch is
investigated before any accuracy comparison.

## Evaluation criteria
- Parameter counts within 5% and forward FLOPs within 10% of the matched baseline, or a sweep is reported.
- 100% of novel components have an ablation flag; with all flags off the model reproduces the
  baseline's output on a fixed input to within 1e-6.
- Overfit-one-batch and initial-loss checks pass (2 of 2) before any full training run.
- Activation norm ratio between first and last layer at initialization is between 0.1 and 10.
- Scaling runs at 3 or more sizes are logged in the registry before claims about the mechanism.

## Known failure modes
- Gains explained by extra parameters, compute or tuning rather than the inductive bias.
- Baselines implemented below their published accuracy (weak-baseline effect).
- Initialization or normalization differences confounding the architectural change.
- Components that cannot be removed cleanly, preventing ablation.
- Missing or unverifiable evidence and overclaiming. Mark blockers instead of filling gaps.

## Version history
- 1.0.0 (2026-12-16): initial version.
