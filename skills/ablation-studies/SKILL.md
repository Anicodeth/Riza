---
name: ablation-studies
description: Isolate which components of a method cause an observed effect, using one-factor-at-a-time or factorial designs at matched compute, with seed-level uncertainty and explicit interaction reporting.
version: 1.0.0
---
# Ablation Studies

## Objective
Isolate mechanisms. Attribute an observed improvement to specific components, and test whether those components act independently or interact, under controlled and resource-matched conditions.

## Inputs
- A baseline configuration and a full-method configuration, both already registered.
- An intervention list: each component that can be removed, replaced or varied, with its "off" setting defined (removal, a neutral substitute, or a matched-capacity replacement).
- Compute budget and the primary metric with its direction.

## Outputs
- A design table listing every configuration run (factor levels), registered with `registry.run`.
- An effects table: main effect of each factor with uncertainty across seeds, and interaction terms where the design allows.
- A short conclusion stating which components are necessary, sufficient or redundant within the tested range.

## Method
1. Choose the design:
   - One-factor-at-a-time (OFAT): remove each component from the full model (leave-one-out) or add each to the baseline (add-one-in). Cheap (k+1 configurations) but blind to interactions and anchored at one point.
   - Full factorial 2^k: every on/off combination; estimates all main effects and interactions. Feasible for k at most about 4 or 5.
   - Fractional factorial (2^(k-p), resolution IV or higher) when k is large; main effects remain unaliased with two-factor interactions.
   Prefer factorial whenever leave-one-out and add-one-in disagree, which is direct evidence of interaction.
2. Match resources. Removing a component often removes parameters or FLOPs; compensate (e.g. widen layers) or report capacity alongside results so "the component helps" is not confused with "more capacity helps". Keep training steps, tuning trials and data identical across cells.
3. Define the "off" setting carefully. Replacing attention with identity differs from replacing it with mean pooling; state which and why.
4. Run at least 3 seeds per cell (lab default 5). Use the same seed set across cells so comparisons are paired.
5. Estimate effects. For a 2^k design, the main effect of factor A is the mean over cells with A on minus the mean with A off; the AB interaction is half the difference between A's effect with B on and A's effect with B off. Report bootstrap CIs over seeds (see statistical-analysis) and correct for multiple comparisons when testing many effects.
6. Report interactions explicitly, including null ones with their CI width, and flag any reversal of sign.
7. Record every cell, including diverged or failed runs (`run.note_failure` or status failed), in the registry.

## Tools and references
- `lab/registry.py` (one run per cell; `config` holds factor levels), `python -m lab verify`.
- Montgomery, "Design and Analysis of Experiments" (factorial and fractional factorial designs).
- Meyes et al., "Ablation Studies in Artificial Neural Networks", arXiv 2019.

## Example
EXP-002 (R-002, oono2020) compares plain diffusion with a 0.15 initial residual on a 40-node cycle. A factorial follow-up crosses residual strength {0, 0.15}, self-loop weight {1/3, 0.5} and graph type {cycle, irregular}: 2^3 = 8 cells times 5 seeds, primary metric variance ratio at depth 64. If the residual's effect is large on the cycle but near zero on irregular graphs, that interaction, not the main effect, is the reportable finding.

## Evaluation criteria
- Every cell in the design table has at least 3 seeds and a registry record; 0 cells silently dropped.
- Parameter count and training steps reported for every cell; differences above 10% are compensated or explicitly flagged.
- Main effects reported with 95% CIs; at least one interaction estimate reported whenever 2 or more factors were varied jointly.
- Seed sets identical across cells (paired design), verifiable from registry `seeds` fields.

## Known failure modes
- Attributing gains to a component when the gain comes from extra capacity or compute.
- Inferring additivity from OFAT results alone.
- Non-neutral "off" settings that break the model and exaggerate a component's importance.
- Cherry-picking ablations that support the story; report all planned cells.
- Unrecorded methodological changes between cells (different tuning, different data order).

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added OFAT vs factorial guidance, matched-compute rules, interaction estimation and measurable criteria.
