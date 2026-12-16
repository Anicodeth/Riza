---
name: formal-proof-verification
description: Independently confirm that a formal proof checks from a clean, pinned environment with no sorry, admit or unexpected axioms, and that its statement matches the claimed result, before any claim is labeled Formally verified.
version: 1.0.0
---
# Formal Proof Verification

## Objective
Decide, reproducibly and independently of the author, whether a candidate formal proof establishes
the stated claim. Only a passing verification record allows the evidence status Formally verified
(which `lab/models.py` `Claim.validate` requires a `formal_certificate` for).

## Inputs
- A formal specification and candidate proof: a Lean 4 project directory and the commit hash.
- The informal claim and the statement-alignment note from `theorem-proving`.
- The expected axiom set (for Lean with Mathlib: `propext`, `Classical.choice`, `Quot.sound`).

## Outputs
- A checked proof artifact: build log, toolchain and dependency versions, `#print axioms` output,
  and the SHA-256 of the source files, recorded as an experiment-registry run or attached to a
  `ReviewFinding` exchange artifact with verdict CONFIRMED, REFUTED or UNCLEAR.
- Or a failure log stating the exact failing declaration and error.

## Method
1. Use a specified proof assistant and version. Confirm `lean-toolchain` pins an exact Lean release
   and `lake-manifest.json` pins every dependency (Mathlib) to a commit. Unpinned dependencies fail
   verification.
2. Build in a clean environment: fresh clone at the given commit, empty `.lake` directory (fetching
   Mathlib build cache with `lake exe cache get` is permitted), then `lake build`. Any error fails.
3. Scan sources for `sorry`, `admit`, `axiom`, `unsafe`, `implemented_by`, `@[extern]`,
   `native_decide` and `set_option debug.skipKernelTC`; each occurrence is listed and justified or fails.
4. Run `#print axioms <main_theorem>` for every claimed theorem; the output must be a subset of the
   expected axiom set. `sorryAx` in the output is an automatic failure.
5. Check statement alignment: read the Lean statement independently of the author's note and confirm
   it implies the informal claim. Check that hypotheses are satisfiable (an instance exists).
6. Record versions, hashes and outputs. Never label as Formally verified without a successful
   independent build by someone other than the proof author.

## Tools and references
- Lean 4, Lake, Mathlib cache; `#print axioms`; `lean4checker` for re-checking compiled environments.
- `lab/models.py` (`Claim` with `formal_certificate`), `lab/artifacts.py` (`ReviewFinding`).
- Lean 4 reference manual on axioms and the kernel.

## Example
A proof under `mathematical-proofs/<topic>/` of the diffusion-decay lemma for R-002 is cloned at the
handoff commit; `lake build` succeeds; grep finds 0 `sorry`; `#print axioms diffusion_decay`
reports `[propext, Classical.choice, Quot.sound]`. The reviewer notes that the spectral bound is
assumed, not derived, so the `ReviewFinding` verdict is CONFIRMED for the conditional statement
only, and the claim text is narrowed accordingly before its status changes.

## Evaluation criteria
- Clean-environment `lake build` exit code is 0 (pass/fail).
- Count of `sorry`/`admit`/new `axiom` declarations in the verified closure is 0.
- `#print axioms` output for 100% of claimed theorems is a subset of the expected axiom set.
- 100% of verifications are performed by an agent or person other than the proof author.
- The verification record contains toolchain version, Mathlib commit and source SHA-256 (3 of 3 fields).

## Known failure modes
- Verifying only the leaf file while an imported file contains `sorry`.
- Custom `axiom` declarations that make the theorem trivially true.
- Statement drift: correct proof of a different statement.
- Cached build artifacts masking a failing proof; always start from an empty build directory.
- Missing or unverifiable evidence and overclaiming. Mark blockers instead of filling gaps.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added pinned toolchain checks, clean
  build, `#print axioms`, forbidden-construct scan and independent-verifier requirement.
