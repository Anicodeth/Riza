---
name: mathematical-reasoning
description: Develop, check and challenge informal derivations and bounds by fixing definitions and assumptions, testing limiting cases and searching for counterexamples; use before claiming any mathematical result or before formalization.
version: 1.0.0
---
# Mathematical Reasoning

## Objective
Produce derivations whose every step is justified under explicitly stated assumptions, or a
concrete counterexample showing the claim fails. Distinguish heuristic arguments from proofs and
label each accordingly.

## Inputs
- Definitions, notation and assumptions (domains, measurability, boundedness, independence).
- The claim to derive or test, with its source (paper ID and theorem number, or lab hypothesis ID).

## Outputs
- A written derivation with numbered steps, each citing the rule, lemma or assumption it uses,
  or a minimal counterexample with verification code or hand computation.
- A status label for the result: heuristic, proof sketch, informal proof, or ready for
  `theorem-proving`.
- A `ResearchNote` listing assumptions used and any assumption found to be necessary.

## Method
1. State domains and assumptions; write every quantifier explicitly (for all / there exists,
   and their order).
2. Check dimensional and type consistency of every expression.
3. Test limiting and degenerate cases: zero, infinity, single node, constant input, identity
   operators, n = 1, temperature T -> 0 and T -> infinity.
4. Check each implication; mark any step that uses an unstated assumption (interchange of limit
   and expectation, convexity, spectral gap, independence).
5. Search for counterexamples numerically before investing in a proof: small random instances,
   adversarial constructions, boundary parameters.
6. For bounds, check tightness on at least one instance and compare against simulation.
7. Have the argument reviewed independently (`adversarial-review`) before relying on it.

## Tools and references
- Python stdlib or NumPy for numeric sanity checks; SymPy for symbolic simplification where useful.
- `theorem-proving` and `formal-proof-verification` for machine-checked versions.
- Polya, How to Solve It; Lakatos, Proofs and Refutations (counterexample-driven refinement).

## Example
R-002 / EXP-002: claim that plain diffusion on the 40-node cycle with self loops drives feature
variance to 0. The operator P = (S + I)/3, with S the cycle shift plus its inverse, is symmetric
and doubly stochastic; its eigenvalues are (1 + 2 cos(2 pi k / 40)) / 3, so all non-constant modes
have magnitude strictly below 1 and the variance (energy orthogonal to the constant vector) decays
geometrically at rate at most |lambda_2|^(2t). Limiting check: for an even cycle the mode k = 20 has
eigenvalue -1/3, not -1, so there is no oscillating non-decaying mode (it would exist without self
loops on a bipartite cycle; that is the counterexample showing self loops are a necessary assumption).
With initial residual weight s = 0.15 the fixed point x* = s (I - (1 - s) P)^-1 x0 retains
non-constant energy, consistent with the EXP-002 series.

## Evaluation criteria
- 100% of derivation steps cite an assumption, definition or named lemma.
- At least 3 limiting or degenerate cases checked and recorded for each result.
- A numeric counterexample search of at least 1000 random small instances is run before a claim is
  promoted beyond proof sketch, with 0 violations found.
- Every result carries exactly one status label; 0 heuristic arguments labeled as proofs.
- Independent review finds 0 unstated assumptions in steps marked justified.

## Known failure modes
- Hidden interchange of limits, sums and expectations without justification.
- Quantifier order errors (uniform vs pointwise statements).
- Bounds that are vacuous at realistic parameter values.
- Proving a statement about a simplified model and transferring it to trained networks.
- Missing or unverifiable evidence and overclaiming. Mark blockers instead of filling gaps.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added quantifier discipline,
  counterexample search thresholds and a worked spectral example for EXP-002.
