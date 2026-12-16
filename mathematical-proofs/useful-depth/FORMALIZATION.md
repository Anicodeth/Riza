# Formalization status

**Nothing in this program is "Formally verified".** On 2026-12-16 `lean --version` returned `lean: command not found` in the build environment. Following the lab rule, no Lean/Mathlib install was attempted beyond that check. Below are (1) Lean 4 statement skeletons that a contributor can try to prove, and (2) what was checked instead, with exact or high-precision arithmetic. Those checks are *evidence on instances*, not proofs.

## 1. Lean 4 statement skeletons (unchecked; never compiled)

The skeletons target Mathlib's `Matrix`, `Matrix.IsHermitian`, `Real.log` and `Real.exp`. Names are indicative. They have **not** been type-checked, so the first task for anyone picking this up is to make them compile.

```lean
import Mathlib

open Matrix BigOperators

variable {n : Type*} [Fintype n] [DecidableEq n] [Nonempty n]

/-- centering projector P = I - (1/|n|) 11ᵀ -/
noncomputable def centering : Matrix n n ℝ :=
  1 - (Fintype.card n : ℝ)⁻¹ • (fun _ _ => (1 : ℝ))

/-- Lemma 1 (Fisher / correlation ratio), stated for real vectors y ∈ {0,1}^n, z. -/
theorem fisher_eq_corr_ratio (y : n → ℝ) (hy : ∀ i, y i = 0 ∨ y i = 1)
    (z : n → ℝ) (h0 : ∃ i, y i = 0) (h1 : ∃ i, y i = 1) (hW : withinVar y z ≠ 0) :
    let R2 := (covN y z)^2 / (varN y * varN z)
    R2 / (1 - R2) = (piN y * (1 - piN y)) * (classGap y z)^2 / withinVar y z := by
  sorry

/-- Lemma 2 + Theorem A in matrix form (no eigendecomposition needed):
    for symmetric B, f = μ • P y, the ratio-of-expectations J equals the master formula. -/
theorem master_formula (B : Matrix n n ℝ) (hB : B.IsSymm) (y : n → ℝ) (μ σ2 : ℝ)
    (hμ : μ ≠ 0) (hσ : 0 < σ2) (L : ℕ) (hden : masterDen B y μ σ2 L ≠ 0) :
    J_def B y (μ • (centering.mulVec y)) σ2 L
      = (M B y L)^2 / (M B y (2*L) - (M B y L)^2 - (Gc B y L)^2 + N B (2*L) / S2 y μ σ2) := by
  sorry

/-- Prop C(iii): with self-loops, I + Â is positive definite (eigenvalues of Â > -1). -/
theorem augmented_normalized_gt_neg_one (A : Matrix n n ℝ) (hA : A.IsSymm)
    (h01 : ∀ i j, A i j = 0 ∨ A i j = 1) (hdiag : ∀ i, A i i = 0) :
    (1 + augNormAdj A).PosDef := by
  sorry

/-- Prop D: the closed form is the unique minimiser of h(L) = α a r^{2L} λ^{-2L} + β λ^{-2L}. -/
theorem useful_depth_closed_form (α a β r λ : ℝ) (hα : 0 < α) (ha : 0 < a) (hβ : 0 < β)
    (hr : 0 < r) (hrl : r < λ) (hl : λ < 1) :
    let h : ℝ → ℝ := fun L => (α * a * r^(2*L) + β) / λ^(2*L)   -- rpow
    let Lstar := Real.log (α * a * Real.log (λ / r) / (β * Real.log (1 / λ))) / (2 * Real.log (1 / r))
    StrictConvexOn ℝ Set.univ h ∧ deriv h Lstar = 0 := by
  sorry
```

Suggested proof route. `master_formula` is pure algebra once Lemma 2 is available as two expectation identities. The cleanest approach is to *define* J by the closed-form expectation expressions of Lemma 2 (traces), which avoids measure theory, and then prove the identity by `ring_nf`/`field_simp` after unfolding. `augmented_normalized_gt_neg_one` reduces to positive semidefiniteness of the signless Laplacian D + A (sum of rank-one PSD terms (e_i + e_j)(e_i + e_j)ᵀ over edges). `useful_depth_closed_form` is one-variable calculus with `Real.exp`/`Real.log`.

## 2. What was actually checked (`numerical/verify_identities.py`, stdlib only)

| Identity | Method | Instances | Result |
|---|---|---|---|
| Lemma 1 | `fractions.Fraction`, exact | 200 random binary labels and rational z | all equal |
| Theorem A (definition-level ratio == master formula) | `Fraction`, exact; random symmetric rational B (incl. the regular cycle Â=(A+I)/3); L ≤ 3 | 240 | all equal |
| Prop. C(i) dispersion ≥ 0, N ≥ 0 | `Fraction`, exact | 60 × 4 depths | holds |
| Corollary A1(a) J₀ = S²n/(n−1) | `Fraction`, exact | 60 | holds |
| Prop. D stationarity h′(L★) = 0, h″ > 0 | `decimal`, 60 digits | 4 parameter sets | worst relative h′ = 9.4e−59 |
| Spectral form = matrix form (M, M₂, G, N) | float64, random CSBM | test suite | agree to 1e−10 |
| Theorem A vs Monte Carlo (ratio of means) | float64, 4000 draws | test suite, L ≤ 2 | within 5% |

Why the exact checks are meaningful but limited. Theorem A is an *identity in B*. Checking it with exact arithmetic on random symmetric matrices tests the whole algebraic chain (Lemma 2, then signal, dispersion and noise terms) with no rounding. It is still checking instances, not a proof: a mistake that only appears for n > 7 or L > 3 would be missed. A regression in the code is caught by `tests/test_useful_depth.py`.
