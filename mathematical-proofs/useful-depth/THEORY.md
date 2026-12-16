# A spectral theory of useful depth for linear message passing

**Program:** workstream E, "useful depth". **Lab status:** Preliminary. The authoring agent checked the derivations below, and so did exact-rational and float tests (see `FORMALIZATION.md`). They have **not** been independently reviewed or formally verified. **Prior art:** see `PRIOR_ART.md`. Wu et al. (ICLR 2023) and related work have already answered the CSBM optimal-depth question. This document covers the variant that is still open: an exact *fixed-graph* spectral formula, used as a depth predictor on real graphs.

Legend used throughout:

* **[Std]**: standard or elementary result, cited where a citation exists.
* **[Lab]**: derived here. Elementary but not found in the literature we searched. Novelty is unverified.
* **[Heur]**: heuristic, not a theorem.

---

## 1. Setting and assumptions

* **A1 (graph).** G is a finite, simple, undirected graph on n nodes with adjacency A. Write Ã = A + I and D̃ = diag(Ã1). The propagation operator is the symmetric augmented normalized adjacency Â = D̃^{-1/2} Ã D̃^{-1/2}, as in GCN and SGC (Kipf & Welling 2017; Wu et al. 2019). Its eigen-decomposition is Â = Σ_k λ_k u_k u_kᵀ with orthonormal u_k.
* **A2 (scalar feature model).** x = f + σ g, where f ∈ ℝⁿ is deterministic, g ~ N(0, I_n) and σ > 0. For a d-dimensional CSBM with features X = 𝟙-class means + σG, projecting onto the class-mean difference μ gives exactly this model with ‖μ‖ in place of the mean gap. That is the optimal linear direction when the noise is isotropic, so A2 loses nothing for the *oracle* readout. It does not model estimating that direction from finite data (see §6.7).
* **A3 (labels).** y ∈ {0,1}ⁿ with class fraction π = 𝟙ᵀy/n ∈ (0,1). Multi-class tasks are reduced one-vs-rest (§4).
* **A4 (readout).** Affine readouts of the propagated scalar z_L = Â^L x. Because the readout is affine, the global node-mean of z_L is irrelevant, so we work with the centering projector P = I − 𝟙𝟙ᵀ/n.
* **A5 (deterministic graph).** Everything is conditional on the realized graph. Randomness comes only from g. CSBM graph randomness enters only in §5 (heuristics).

Empirical node moments: Cov_n(a,b) = (1/n) aᵀPb and Var_n(a) = Cov_n(a,a).

## 2. Definitions

* **Fisher ratio at depth L.** With expectations over g (ratio of expectations):
  C_L := E Cov_n(y, z_L), V_L := E Var_n(z_L), R²_L := C_L² / (Var_n(y) V_L), J_L := R²_L / (1 − R²_L).
* **Label spectral measure (label spectral energy profile).** With y_c := Py and ψ_k := ⟨u_k, y_c⟩:
  ρ_k := ψ_k² / ‖y_c‖² (a probability vector on the eigenvalues), M_L := Σ_k ρ_k λ_k^L (its L-th moment), Var_ρ(λ^L) := M_{2L} − M_L².
* **Degree coefficients.** c_k := ⟨u_k, 𝟙⟩/√n. Then Σ_k c_k² = 1 and |c_k| ≤ 1.
* **Trivial-direction cross moment.** G_L := Σ_k λ_k^L c_k ψ_k / ‖y_c‖ = 𝟙ᵀÂ^L y_c / (√n ‖y_c‖).
* **Noise moment.** N_{2L} := (1/n) tr(Â^L P Â^L) = (1/n) Σ_k λ_k^{2L} (1 − c_k²).
* **Effective SNR.** S² := π(1−π) μ²/σ² when f = μ y_c.
* **Degree-heterogeneity index.** For a connected component C, define c_C² := (Σ_{i∈C} √d̃_i)² / (n Σ_{i∈C} d̃_i). Then κ := 1 − c_C² for a connected graph (C = V), which equals 1 − (mean √d̃)²/(mean d̃). It is ≥ 0, with equality iff the graph is regular (Jensen). For a regular connected graph c_C² = (n√d̃)²/(n·nd̃) = 1. Note c_C² = ⟨u_C, 𝟙⟩²/n for the unit vector u_C ∝ D̃^{1/2}𝟙_C. *(Corrected 2026-12-16: an earlier version had κ := 1 − n c_C², which is negative on regular graphs. The code always used 1 − c_C².)*
* **Useful depth** L★ := argmax_{L≥0} J_L (or argmax of predicted accuracy). **Depth of no return** L₀ := min{L > 0 : J_L < J_0}.

## 3. Results

### Lemma 1 [Std] (Fisher ratio and correlation ratio for binary labels)
For binary y and any z ∈ ℝⁿ, let m₁, m₀ be the class means and W = (1/n)[Σ_{y_i=1}(z_i−m₁)² + Σ_{y_i=0}(z_i−m₀)²] the pooled within-class variance. Then R²/(1−R²) = π(1−π)(m₁−m₀)²/W, where R² = Cov_n(y,z)²/(Var_n(y)Var_n(z)).

*Proof.* Var_n(y) = π(1−π) and Cov_n(y,z) = π(1−π)(m₁−m₀). The law of total variance gives Var_n(z) = π(1−π)(m₁−m₀)² + W. Hence R² = π(1−π)(m₁−m₀)²/(π(1−π)(m₁−m₀)² + W) and R²/(1−R²) = π(1−π)(m₁−m₀)²/W. ∎ This is Fisher's correlation ratio for a two-level factor. It is checked exactly on 200 random rational instances in `verify_identities.py`.

For two equal-variance Gaussian classes with π = 1/2, the Bayes accuracy is Φ(|m₁−m₀|/(2√W)) = Φ(√J). We call Φ(√J_L) the *Gaussian-equivalent accuracy*. It is only a heuristic for graphs, because the node values are a mixture (Dalle & Thiran 2024; see Theorem B).

**Remark (ratio of expectations).** J_L uses E[Cov]² and E[Var]. Writing Δ for the realized class-mean gap, Lemma 1 gives J_L = π(1−π)(EΔ)²/(E W + π(1−π)Var_g Δ) with Var_g Δ = σ²‖Â^L y_c‖²/(n π(1−π))² = O(σ²/n). So J_L differs from the noise-averaged between/within ratio by an explicit O(1/n) term. It does **not** equal E[J] when the noise has few effective degrees of freedom (Remark 4.3).

### Lemma 2 [Std] (noise expectations)
For symmetric B: E_g Cov_n(y, B(f+σg)) = (1/n) y_cᵀ B f, and E_g Var_n(B(f+σg)) = (1/n) fᵀBPBf + (σ²/n) tr(BPB).

*Proof.* Linearity and E g = 0 give the first. For the second, (1/n)E‖PB(f+σg)‖² = (1/n)‖PBf‖² + (σ²/n)E gᵀBPPBg, and E gᵀMg = tr M with P² = P. ∎

### Theorem A [Lab] (master formula)
Under A1 to A5 with f = μ y_c:

  **J_L = M_L² / ( Var_ρ(λ^L) − G_L² + N_{2L}/S² ).**

*Proof.* Apply Lemma 2 with B = Â^L.
(i) C_L = (μ/n) y_cᵀÂ^L y_c = (μ/n)‖y_c‖² M_L = μπ(1−π) M_L, since ‖y_c‖² = nπ(1−π) and y_cᵀÂ^L y_c = Σ_k λ_k^L ψ_k².
(ii) Let v = Â^L y_c. Then (1/n)‖PÂ^L f‖² = (μ²/n)(‖v‖² − (𝟙ᵀv)²/n). Here ‖v‖² = Σ λ_k^{2L} ψ_k² = ‖y_c‖² M_{2L}, and (𝟙ᵀv)²/n = ‖y_c‖² G_L² by the definition of G_L. So the signal variance is μ²π(1−π)(M_{2L} − G_L²).
(iii) The noise variance is (σ²/n) tr(Â^L P Â^L) = σ² N_{2L}, because tr(Â^L P Â^L) = tr(Â^{2L}) − (1/n)𝟙ᵀÂ^{2L}𝟙 = Σ_k λ_k^{2L} − Σ_k λ_k^{2L}⟨u_k,𝟙⟩²/n = Σ_k λ_k^{2L}(1 − c_k²).
(iv) Var_n(y)V_L − C_L² = π(1−π)[μ²π(1−π)(M_{2L}−G_L²) + σ²N_{2L}] − μ²π²(1−π)² M_L². Dividing C_L² by this and then dividing numerator and denominator by μ²π²(1−π)² gives the claim. ∎

Exact rational check: the definition-level ratio equals the master formula on 240 random instances, with symmetric rational B (which includes regular-graph Â) and L ≤ 3 (`verify_identities.check_theorem_A`). The spectral and matrix forms agree to 1e-10 on random CSBM graphs (`tests/test_useful_depth.py`).

Reading the formula. The three terms are:
* **signal** M_L, the label energy surviving L steps;
* **structural dispersion** Var_ρ(λ^L) − G_L², the mixing harm: label energy spread over several eigenvalues makes same-class nodes disagree after propagation;
* **feature noise** N_{2L}/S², the denoising benefit.

The spectral gap enters only through these measures. What matters is *where the label energy sits*, not just λ₂.

### Corollary A1 [Lab] (sanity cases)
(a) J₀ = S²·n/(n−1), the raw-feature Fisher ratio. (Check: M₀ = 1, Var_ρ(1) = 0, G₀ = 𝟙ᵀy_c/(√n‖y_c‖) = 0, N₀ = (n−1)/n.)
(b) *Noise-free features* (S → ∞): J_L = M_L²/(Var_ρ(λ^L) − G_L²) and J₀ = ∞. Propagation never helps a noise-free feature unless ρ sits on one eigenvalue. Useful depth exists **only** through denoising, which agrees with Keriven (2022) and Wu et al. (2023).
(c) *Eigenvector labels.* If y_c is an eigenvector with eigenvalue λ★, then ρ = δ_{λ★}, Var_ρ = 0 and G_L = λ★^L 𝟙ᵀy_c/(√n‖y_c‖) = 0. So J_L = S² λ★^{2L} / N_{2L}. (Exact check on the 6-cycle with an alternating label: M_L = (−1/3)^L, dispersion 0.)

### Proposition C [Lab] (signs, monotonicity, limits)
(i) Var_ρ(λ^L) − G_L² ≥ 0. It equals the within-class variance of the noiseless propagated label divided by π(1−π), and is checked exactly in `verify_identities`.
(ii) N_{2L} is non-increasing in L. Each weight 1 − c_k² ≥ 0 and λ_k^{2L} is non-increasing because |λ_k| ≤ 1.
(iii) [Std] With self-loops, every eigenvalue of Â is > −1. Proof: I + Â = D̃^{-1/2}(D̃ + Ã)D̃^{-1/2} and D̃ + Ã = (D + A) + 2I, where D + A is the PSD signless Laplacian, so I + Â ≻ 0. The eigenvalue 1 has multiplicity equal to the number of components, with eigenspace spanned by D̃^{1/2}𝟙_C. (Compare Wu et al. 2019, Thm 1, on spectrum shrinkage by self-loops.)
(iv) [Lab] **Degree floor.** As L → ∞, N_{2L} → N_∞ = (1/n) Σ_C (1 − c_C²). For a connected graph this is κ/n, which is zero iff the graph is regular. Also M_L → ρ₁ (the label's energy on the degree-stationary vector u₁ ∝ D̃^{1/2}𝟙), and for a connected graph

  J_∞ = ρ₁² / ( ρ₁(κ − ρ₁) + κ/(nS²) ),

  which with (i) implies **ρ₁ ≤ κ**: the label's energy on the stationary direction is bounded by the degree heterogeneity.
(v) [Lab] **Mechanism of linear oversmoothing for symmetric Â with a trained intercept.** The noise on u₁ never decays. After centering, it is constant across nodes only if the graph is regular. Otherwise it is a degree-shaped nuisance √d̃_i − mean, with total variance κ/n. Meanwhile the class signal on non-trivial modes decays like λ^L. On a regular graph the floor vanishes. That is **necessary but not sufficient** for a positive plateau. By Proposition E below, J_L stays bounded away from 0 only if the label has energy on the *dominant* non-constant modes. In other words, the label's slowest-decaying mode must decay no faster than the noise's slowest. If label energy sits on both ±Λ, the two masses must also differ. The self-looped 6-cycle with an alternating label is a regular graph on which J_L → 0 (Counterexample E.1). *(Corrected 2026-12-16 after PR #31 review: an earlier version claimed a positive plateau on every regular graph.)* Wang et al. (2024) and Chen et al. (2026) obtain the same split between plateau and degradation by explicitly removing that direction. Wu et al. (2023) use D⁻¹A, whose stationary direction *is* constant. Their σ²/N variance floor (Lemma 3) is the variance of a global shift, which a trained intercept removes. The two analyses therefore put the floor in different places, and the choice of operator matters.

**Empirical check of Prop. C (Q-005, issue #6; `Q005_REPORT.md`).** Across 15 graphs in 7 families, V_L = N_{2L}·n/(n−1) matched 2000-draw Monte Carlo (max |z| 3.82). The spectral-gap-only rate λ★^{2L} was rejected in every family. It captures the asymptotic slope only on regular graphs past the mixing scale (slope ratio 1.01 on 10-regular expanders), never the level, and on irregular graphs it misses the degree floor entirely (V₆₄/floor = 1.0000).

### Proposition E [Lab] (when does J_L plateau on a regular graph?)
Let G be connected and regular, with self-loops. Then u₁ = 𝟙/√n, c₁ = 1, c_k = 0 for k ≥ 2, and κ = 0. Also ρ₁ = 0 and G_L = 0, since y_c ⊥ 𝟙. Theorem A becomes

  J_L = M_L² / (M_{2L} − M_L² + N_{2L}/S²), with N_{2L} = (1/n) Σ_{k≥2} λ_k^{2L}.

Define:
* Λ := max_{k≥2} |λ_k| < 1, the slowest non-constant decay of the noise, which has m_N := #{k ≥ 2 : |λ_k| = Λ} modes;
* ℓ := max{|λ_k| : ρ_k > 0}, the label's slowest decay;
* ρ₊ and ρ₋, the label mass on the eigenvalues +Λ and −Λ.

Then:
(a) If ℓ < Λ, then J_L ≤ (n S²/m_N)(ℓ/Λ)^{2L} → 0. Propagation eventually destroys the signal, even with κ = 0.
(b) If ℓ = Λ, then along even L, J_L → (ρ₊+ρ₋)² / ((ρ₊+ρ₋)(1−ρ₊−ρ₋) + m_N/(nS²)) > 0. Along odd L, J_L → (ρ₊−ρ₋)² / ((ρ₊+ρ₋) − (ρ₊−ρ₋)² + m_N/(nS²)). So lim inf J_L > 0 **iff** ρ₊ ≠ ρ₋. In particular, if the label mass on |λ| = Λ has one sign (e.g. homophilous labels on the top eigenvalue λ₂ = Λ), then J_L → ρ★²/(ρ★(1−ρ★) + m_N/(nS²)) > 0 with ρ★ = ρ₊ + ρ₋.

*Proof.* (a) The denominator is ≥ N_{2L}/S² ≥ m_N Λ^{2L}/(nS²), because the dispersion is ≥ 0 (Prop. C(i)). The numerator is M_L² ≤ (Σρ_k|λ_k|^L)² ≤ ℓ^{2L}.
(b) Write M_L = (ρ₊ + (−1)^L ρ₋)Λ^L + O(ℓ'^L) and M_{2L} = (ρ₊+ρ₋)Λ^{2L} + O(ℓ'^{2L}), where ℓ' < Λ is the next label decay, and N_{2L} = (m_N/n)Λ^{2L}(1 + o(1)). Dividing numerator and denominator by Λ^{2L} and letting L → ∞ along each parity gives the two limits. The odd-L limit is 0 iff ρ₊ = ρ₋. The even-L limit is positive because ρ₊+ρ₋ > 0 when ℓ = Λ. ∎

**Counterexample E.1 (regular graph, J_L → 0).** Take the self-looped 6-cycle Â = (A+I)/3. Its spectrum is 1, 2/3 (twice), 0 (twice) and −1/3. Let y = (1,0,1,0,1,0). Then y_c is the −1/3 eigenvector, so ℓ = 1/3 < Λ = 2/3 and m_N = 2. Theorem A gives exactly, for L ≥ 1, J_L = (1/9)^L S² / ((2(4/9)^L + (1/9)^L)/6) = **6S²/(2·4^L + 1) → 0**. This is checked exactly with `Fraction` in `tests/test_useful_depth.py`, together with the positive case y = (1,1,1,0,0,0), whose label sits on Λ = 2/3 with one sign and plateaus at the (b) limit. The lesson: regularity removes the degree floor, but noise on modes slower than the label's still wins.

### Theorem B [Std, elementary; cf. Dalle & Thiran 2024, Thm 2] (exact node-wise accuracy)
Let w_L = PÂ^L x. Each coordinate w_{L,i} ~ N(m_i, v_i) with m = PÂ^L f and v_i = σ²‖(PÂ^L)_{i,:}‖². In spectral form, v_i = σ²[Σ_k λ_k^{2L}U_{ik}² − (2/√n)Σ_k λ_k^{2L}U_{ik} c_k + (1/n)Σ_k λ_k^{2L}c_k²]. (Check: at L = 0 this gives σ²(1 − 2/n + 1/n) = σ²(1 − 1/n), the squared row norm of P. An earlier version omitted the 1/n on the last term; the code was correct.) For any *fixed* threshold t and orientation s ∈ {±1}:

  E_g[accuracy] = (1/n) Σ_i Φ( s·(2y_i − 1)(m_i − t)/√v_i ).

*Proof.* A linear image of a Gaussian vector is Gaussian, and accuracy is the average of per-node indicator expectations. ∎
The predictor max_{t,s} of this quantity (the "node-exact" predictor) is exact for non-adaptive readouts. A readout trained on the same noisy draw is adaptive, so this is neither an upper nor a lower bound for it, only an approximation (§6.5).

### Proposition D [Lab] (closed-form useful depth under a two-scale ansatz)
**Ansatz.** For L ≥ 1, with 0 < r < λ_s < 1, a > 0, ε ∈ [0,1):
M_L = (1−ε)λ_s^L, dispersion Var_ρ(λ^L) − G_L² = ε(1−ε)λ_s^{2L} + ε a r^{2L}, and N_{2L} = a r^{2L} + κ/n.
In words: a fraction 1−ε of the label energy sits on one outlier eigenvalue λ_s, and the rest plus the noise sit in a bulk whose even moments decay like a r^{2L}, above a floor κ/n. Then

  J_L = (1−ε)² / (ε(1−ε) + h(L)), with h(L) = (α a r^{2L} + β) λ_s^{−2L}, α = ε + 1/S², β = κ/(nS²),

and the continuous maximiser of J is

  **L★ = [ log(a n/κ) + log(1 + εS²) + log( log(λ_s/r) / log(1/λ_s) ) ] / ( 2 log(1/r) ),**

clipped at 0. The integer optimum is ⌊L★⌋ or ⌈L★⌉.

*Proof.* Substitute the ansatz into Theorem A and divide by λ_s^{2L}. J is a decreasing function of h. Write h(L) = αa e^{2L log(r/λ_s)} + β e^{2L log(1/λ_s)}. The first exponent is negative (r < λ_s) and the second positive. Each term is convex in L, so h is strictly convex and has a unique stationary point when β > 0. Setting h′ = 0 gives αa r^{2L} log(λ_s/r) = β log(1/λ_s), so r^{2L} = β log(1/λ_s) / (αa log(λ_s/r)). Taking logs and using α/β = n(1+εS²)/κ gives the formula. If the stationary point is negative, the minimiser on [0,∞) is 0, and convexity gives the integer statement. ∎ Stationarity and convexity are checked at 60 decimal digits (`verify_identities.check_prop_D`). The code uses a = 1.

Consequences (all [Lab], under the ansatz):
* (D1) **Logarithmic size dependence.** ∂L★/∂log n = 1/(2 log(1/r)). For dense CSBM, r ≈ 2/√d̄, so L★ ≈ log n / log(d̄/4). With d̄ ≍ log n this is Θ(log n / log log n), the rate of Wu et al. (2023, Thm 2). This is a **consistency check, not a new result**.
* (D2) **Regular graphs** (κ = 0): L★ = ∞ (plateau) *under the ansatz*, which assumes r < λ_s, i.e. the label's outlier mode decays more slowly than the noise bulk. Without that assumption, a regular graph can still degrade (Proposition E(a), Counterexample E.1). Larger κ gives shallower useful depth.
* (D3) If λ_s ≤ r (label outlier inside the bulk, e.g. below the Kesten–Stigum-type threshold): L★ = 0.
* (D4) **Weak SNR dependence.** S² enters only through log(1+εS²). If the label is an exact eigenvector (ε = 0), L★ does not depend on S² at all.
* (D5) The ansatz is an asymptotic simplification. For a semicircle bulk the moments decay like R^{2L}L^{−3/2}, not R^{2L}, and at small L N₂ ≈ 1/(d̄+1) ≪ R². Taking r = R_edge therefore *overestimates* L★. EXP-006 confirms this (§7).

## 4. Real-graph reduction (multi-class, real features) [Lab]
For class c (one-vs-rest): set w_c = mean(X | c) − mean(X | ¬c) (oracle, using all labels), x_c = X w_c, f = the class-conditional mean of x_c, and e = x_c − f. Four predictors of the depth curve, each aggregated as the prior-weighted mean of R²_c = J_c/(1+J_c):
* **white**: Theorem A with S² estimated from (f, e) and white noise;
* **colored**: noise term replaced by the realized residual's spectral profile (1/n)‖PÂ^L e‖² (cross terms dropped);
* **realized**: the exact R² of (y_c, Â^L x_c), a model-free reference;
* **gap-only**: label assumed to be the λ₂ eigenvector of the largest connected component: J = S²λ₂^{2L}/N_{2L}.

These are *oracle diagnostics* (they use all labels). Turning them into deployable predictors that use training labels only is hypothesis H4 in `PROGRAM.md`.

## 5. Mean-field heuristics for the CSBM [Heur]
Take a two-block CSBM with expected degree d̄ and γ = (p−q)/(p+q), and Â with self-loops. Approximate Â ≈ (A + I)/(d̄+1):
* bulk: a semicircle centred at c₀ = 1/(d̄+1) with radius R₀ = 2√d̄/(d̄+1), so R_edge = c₀ + R₀;
* spike θ = d̄γ/(d̄+1) and noise scale s_w = √d̄/(d̄+1);
* BBP/Benaych-Georges–Nadakuditi outlier: λ_s = c₀ + θ + s_w²/θ, with eigenvector defect ε = s_w²/θ² = 1/(d̄γ²) when d̄γ² > 1 (Kesten–Stigum-type threshold; Decelle et al. 2011), and ε = 1 otherwise;
* floor κ from Poisson(d̄) degrees.

These are standard results for *dense Wigner-type* matrices, applied heuristically to *sparse, degree-normalized* graphs. That transfer is unproven and fails visibly at d̄ = 6 (§7).

## 6. Regimes where the predictor must fail (counterexamples)
1. **Heterophily (p < q).** Label energy sits on negative eigenvalues, and M_L alternates in sign. Theorem A stays exact because it uses λ^{2L} and squares. *Correction made during adversarial review:* a first draft claimed that self-loops compress the negative spectrum enough to force L★ = 0. That is false for dense graphs. The self-loop shift is only c₀ = 1/(d̄+1). For d̄ = 20 and γ = −0.6, the outlier is λ_s ≈ −0.6 with |λ_s| > R_edge, so useful depth exists. In EXP-006 the empirical L★ there is 4, and the node-exact predictor matches it. L★ = 0 is predicted only when |λ_s| ≤ R_edge (weak heterophily or sparse graphs). The gap-only predictor looks at λ₂ > 0, the wrong end of the spectrum, so any agreement it shows is coincidental. Prop. D applies with |λ_s| in place of λ_s.
2. **Disconnected graphs.** λ = 1 has multiplicity equal to the number of components (Cora has 78 and Citeseer 438 in the Planetoid files). The spectral gap of the whole graph is 0. Label energy that is constant per component (as √d̃ profiles) never decays, J_L can increase forever, and Prop. D is invalid (λ_s = 1). The gap-only predictor must fall back to the largest component, which is arbitrary.
3. **Bipartite components without self-loops.** λ = −1 exists, λ^L oscillates with parity, and the floor includes −1 modes. J_L and L★ depend on parity, and Prop. D is invalid. Self-loops remove this case (Prop. C(iii)).
4. **Colored (graph-smooth) feature noise.** Real residuals are not white: bag-of-words noise is itself smooth on citation graphs (NT & Maehara 2019). The white predictor then misjudges denoising. Use the colored variant.
5. **Low-rank floor noise / heavy-tailed node heterogeneity.** The floor noise has only one degree of freedom per component, and degree heterogeneity makes node values a heavy-tailed mixture. Pooled-variance J can then badly *underestimate* accuracy at depth (seen at d̄ = 6). Theorem B (node-exact) fixes this for 1-D readouts.
6. **Uncentered features.** Â^L𝟙 is not constant for the symmetric operator, so a feature mean offset injects a degree-shaped nuisance. Theorem A assumes f = μy_c. The general matrix form (`general_J_curve`) handles offsets.
7. **Estimation error.** With d-dimensional features and few labels, the learned readout differs from the oracle direction. The theory ignores this. It matters on the public Planetoid split (20 labels per class).
8. **Nonlinear GCNs.** Weight matrices and nonlinearities change the effective operator (Oono & Suzuki 2020; Cai & Wang 2020). Nothing here applies directly. That is EXP-005's territory.

## 7. Numerical status (EXP-006, summarized)
Artifact `experiments/runs/2026-12-16/EXP-006-98fa1d125915d00a.json`, a registry record. It supersedes `EXP-006-8b691fd437fcde2b.json` and `EXP-006-cd8f0766075662a1.json`, both kept; see `ADVERSARIAL_REVIEW.md` §D. Full tables and caveats are in `ADVERSARIAL_REVIEW.md`.

* **CSBM, 24 cells.** Best-depth hit rate within the one-SE set, using a cluster-by-graph SE (exact argmax matches in parentheses): node-exact (Thm B) 24/24 (19), exact J (Thm A) 20/24 (16), mean-field (§5) 15/24 (12), gap-only 7/24 (3), closed form (Prop. D) 2/24 (2). The closed form overestimates systematically (D5).
* **Accuracy-curve MAE.** Node-exact median 0.011; Gaussian-equivalent median 0.027. Each MAE has a graph-bootstrap CI.
* **Planetoid, oracle diagnostics.** The white label-spectral predictor matched the observed best linear-SGC depth on Cora, Citeseer and Pubmed (3/3). Gap-only missed all three, predicting 24 to 64. Caveats: there are three variants and only white hits 3/3, the choice was post hoc, and all predictors use oracle labels.

## 8. Standard vs lab-derived

| Item | Status |
|---|---|
| Lemma 1, Lemma 2, Prop. C(iii), Theorem B | [Std] / elementary |
| Theorem A (master formula in label-spectral-measure form) | [Lab]; elementary; exact-rational checked |
| Prop. C(i),(ii),(iv),(v): dispersion sign, monotone noise, degree floor κ/n, ρ₁ ≤ κ, mechanism comparison | [Lab] |
| Prop. E (plateau iff the label reaches the dominant non-constant modes, on regular graphs) and Counterexample E.1 | [Lab]; E.1 exact-rational checked |
| Prop. D closed form and D1 to D5 | [Lab]; D1's rate is Wu et al.'s |
| §5 mean-field inputs | [Heur], built from BBP / Benaych-Georges–Nadakuditi / Kesten–Stigum-type results |
| CSBM optimal depth, O(log N/log log N) | Wu et al. 2023 (not ours) |

## References (each page opened on 2026-12-16)
Wu, Chen, Wang, Jadbabaie, ICLR 2023, arXiv:2212.10701 · Keriven, NeurIPS 2022, arXiv:2205.12156 · Dalle & Thiran, LoG 2024, PMLR 269 · Wang, Baranwal, Fountoulakis, NeurIPS 2024, arXiv:2405.13987 · Chen, Li, Qin, Hou, TMLR 2026, arXiv:2606.23572 · Oono & Suzuki, ICLR 2020, arXiv:1905.10947 · Cai & Wang 2020, arXiv:2006.13318 · Rusch, Bronstein, Mishra 2023, arXiv:2303.10993 · Topping et al., ICLR 2022, arXiv:2111.14522 · Wu et al. (SGC), ICML 2019, arXiv:1902.07153 · NT & Maehara 2019, arXiv:1905.09550 · Manir & Oates 2025, arXiv:2508.12993 · Baik, Ben Arous, Péché 2005, arXiv:math/0403022 · Benaych-Georges & Nadakuditi 2011, arXiv:0910.2120 · Decelle, Krzakala, Moore, Zdeborová 2011, arXiv:1109.3041.
