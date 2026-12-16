---
name: theorem-proving
description: Take an informal mathematical claim to a machine-checkable Lean 4 proof through counterexample search, a proof sketch, lemma decomposition and incremental formalization against Mathlib.
version: 1.0.0
---
# Theorem Proving

## Objective
Produce a proof of a precisely stated theorem, first informally and then in Lean 4, such that the
formal statement provably matches the intended informal claim. The output of this skill is the
input to `formal-proof-verification`; this skill never itself grants Formally verified status.

## Inputs
- An informal claim with definitions and assumptions, typically from `mathematical-reasoning`.
- The source (paper ID and theorem number, or Hypothesis artifact ID).
- A pinned Lean 4 toolchain and Mathlib revision for the project directory under
  `mathematical-proofs/<topic>/`.

## Outputs
- An informal proof with a dependency graph of lemmas.
- A Lean 4 project: `lean-toolchain`, `lakefile.lean` or `lakefile.toml`, `lake-manifest.json`,
  and source files containing the formal statement and proof.
- A statement-alignment note mapping each hypothesis and conclusion of the Lean theorem to the
  informal statement, including any strengthened assumptions.
- A list of remaining `sorry` placeholders, if any, as a progress record (never a final result).

## Method
1. Counterexample search first: test the claim on small finite instances and random numeric cases
   (see `mathematical-reasoning`). A failed search is weak evidence; a found counterexample ends
   the attempt or narrows the statement.
2. Write a proof sketch: the main idea in 5 to 15 lines, naming each needed lemma.
3. Decompose into lemmas, each small enough to state in one Lean declaration. Order them as a DAG;
   identify which exist in Mathlib (search with `exact?`, `apply?`, Loogle, Mathlib docs).
4. Formalize the statement before the proof. Review the formal statement independently: wrong
   quantifiers, coercions (Nat vs Real subtraction, division by zero conventions) and implicit
   typeclass assumptions are the most common mismatches.
5. Prove lemmas bottom up with `sorry` placeholders at the frontier; build with `lake build` after
   every lemma.
6. Prefer structured proofs (`have`, `calc`, `obtain`) over long tactic scripts for reviewability;
   use automation (`simp`, `linarith`, `nlinarith`, `positivity`, `aesop`) on leaves.
7. When stuck for more than a fixed budget on a lemma, revisit the informal proof; the gap is often
   mathematical, not technical.
8. Hand off to `formal-proof-verification` with the commit hash.

## Tools and references
- Lean 4, Lake, Mathlib; `exact?`, `apply?`, `rw?`, Loogle, Mathlib documentation.
- Mathematics in Lean (Avigad and Massot), Theorem Proving in Lean 4.
- Companion skills: `mathematical-reasoning`, `formal-proof-verification`, `adversarial-review`.

## Example
R-002: formalize "for a symmetric doubly stochastic matrix P on a finite type with spectral radius
on the orthogonal complement of constants below 1, the deviation of P^t x from its mean tends to 0".
Sketch: decompose x into mean and orthogonal parts; P preserves both; bound the norm of the
orthogonal part by rho^t. Lemmas: (1) P fixes constants, (2) P preserves the zero-mean subspace,
(3) operator-norm bound on that subspace, (4) geometric sequence tends to 0 (in Mathlib as
`tendsto_pow_atTop_nhds_zero_of_lt_one`). The alignment note records that the Lean version assumes
the spectral bound as a hypothesis rather than deriving it for the cycle graph.

## Evaluation criteria
- A counterexample search record (instance count and parameter ranges) exists before formalization.
- 100% of lemmas in the informal DAG correspond to named Lean declarations.
- The statement-alignment note covers 100% of hypotheses and conclusions and is reviewed by a second
  agent or human before handoff.
- `lake build` exits 0 on the handoff commit; the number of `sorry` occurrences at handoff is 0.
- Time-to-first-formal-statement and remaining-sorry count are reported per session for tracking.

## Known failure modes
- Proving a formal statement that is weaker or different from the intended claim.
- Vacuous theorems from contradictory hypotheses (check that hypotheses are jointly satisfiable
  by constructing an example).
- Natural-number subtraction and real division conventions silently changing meaning.
- Unpinned Mathlib causing proofs to break on rebuild.
- Missing or unverifiable evidence and overclaiming. Mark blockers instead of filling gaps.

## Version history
- 1.0.0 (2026-12-16): initial version.
