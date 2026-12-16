# Where the label lives in the spectrum: an exact fixed-graph theory of useful depth for linear message passing

*Riza Open Research Lab, theory workstream E. Status: in review (internal). Evidence status: Preliminary.*

## Abstract

Message passing replaces each node's features with an average over its neighbours. A few rounds remove noise. Too many blur the classes together. So how many rounds help a node classifier before they start to hurt? For linear SGC-style propagation $\hat A^L X$ on the contextual stochastic block model (CSBM), Wu et al. (2023) and Keriven (2022) have already answered this with rates and bounds. We do not re-derive their answer. We study a different quantity on a *fixed* graph: $J_L$, the exact noise-expected Fisher ratio of a propagated scalar feature. It measures how well the feature separates the two classes after $L$ rounds.

Theorem 1 shows that $J_L$ depends on the graph only through three spectral quantities:
- the moments of the **label spectral measure** $\rho$ (where the centered label vector puts its energy among the eigenvectors of $\hat A$),
- a degree-weighted **noise moment**,
- a cross term with the stationary direction.

For the symmetric operator with a trained intercept, the noise moment tends to a **degree-heterogeneity floor** $\kappa/n$. The floor is zero exactly on regular graphs (Proposition 2), and it is one of the terms that eventually makes propagation hurt. Removing it is not enough on its own. $J_L$ plateaus only when the label has energy on the dominant non-constant modes (Proposition 5), and a regular 6-cycle is a counterexample. We also give an elementary exact formula for node-wise accuracy (Theorem 3) and a closed-form useful depth under a two-scale ansatz (Proposition 4).

We tested these predictions on 24 CSBM settings. The node-exact predictor puts the best depth inside the one-standard-error set of a trained readout in 24/24 cells and matches it exactly in 19/24. It uses the true graph and labels, so part of that agreement is built in. Predictors that see only $(n,\bar d,\gamma,s)$ do much worse: the mean-field predictor scores 15/24 and the closed form 2/24.

On Cora, Citeseer and Pubmed, an oracle label-spectral predictor picked the best linear SGC depth in all three cases. A rule based only on the spectral gap predicted 24 to 64 layers; the observed optima were 2 to 3. This real-graph result is post hoc. It is one of three variants, it uses all labels, and it covers only three datasets. We report it as preliminary.

## 1. Introduction

Deep message-passing networks lose node-level information as depth grows. This is called oversmoothing: representations approach a low-dimensional invariant subspace at a rate set by the graph spectrum (Oono & Suzuki, 2020; Cai & Wang, 2020; see the survey by Rusch, Bronstein & Mishra, 2023). That asymptotic statement does not say *how many* rounds help. Keriven (2022) proved that a finite number of mean-aggregation steps can beat both zero steps and infinitely many. Wu, Chen, Wang & Jadbabaie (2023) quantified the trade-off on the two-block CSBM. Propagation has a desirable *denoising* effect and an undesirable *mixing* effect, and they derived an optimal depth of $O(\log N/\log\log N)$ for dense graphs.

Practitioners often choose depth with a rule of thumb based on the spectral gap: well-connected graphs smooth faster, so they need fewer layers. On real graphs the gap is a poor guide. Citation graphs have many connected components, so their global gap is zero, and the eigenvector at the gap need not carry the labels. So we ask: **which spectral object actually sets the useful depth of linear propagation on a given graph?**

Contributions. All results are elementary and derived by the lab. We have not checked novelty beyond the searches listed in `PRIOR_ART.md`.
1. An exact fixed-graph identity (Theorem 1). For $x=\mu Py+\sigma g$, the noise-expected Fisher ratio of $\hat A^Lx$ is $J_L = M_L^2/(\mathrm{Var}_\rho(\lambda^L)-G_L^2+N_{2L}/S^2)$. The formula splits into signal, structural dispersion (mixing) and feature noise (denoising), all written in terms of the label spectral measure $\rho$.
2. A degree-heterogeneity floor $\kappa/n$ and the inequality $\rho_1\le\kappa$ (Proposition 2). With a plateau criterion (Proposition 5), they explain when the symmetric operator with a trained intercept degrades at depth. On regular graphs the floor vanishes, and $J_L$ plateaus iff the label reaches the slowest-decaying non-constant modes.
3. A closed-form useful depth under an explicit ansatz (Proposition 4). It reproduces the known $\log n$ scaling as a consistency check and predicts that the SNR matters only weakly. In our experiments it is badly calibrated, and we say so.
4. Two tests: a pre-specified CSBM test and a post-hoc real-graph test. Each comes with a self-review that lists which agreements are partly guaranteed by construction.

## 2. Related work

All sources below were opened on 2026-12-16.
* **Oversmoothing theory.** Oono & Suzuki (ICLR 2020, arXiv:1905.10947): exponential approach to an invariant subspace. Cai & Wang (2020, arXiv:2006.13318): a Dirichlet-energy formulation. Rusch, Bronstein & Mishra (2023, arXiv:2303.10993): a survey and an axiomatic definition.
* **Finite useful depth.** Keriven (NeurIPS 2022, arXiv:2205.12156): existence results on latent-space graphs. Wu, Chen, Wang & Jadbabaie (ICLR 2023, arXiv:2212.10701): the CSBM non-asymptotic analysis with mixing rate $((p-q)/(p+q))^n$, walk-counting variance bounds, and real-graph *measurements* (not predictions) of both effects. This is the closest prior work. Dalle & Thiran (LoG 2024, PMLR 269): given the graph, a linearized GCN's embeddings are Gaussian mixtures, which yields numerical accuracy estimators. Our Theorem 3 uses the same observation.
* **Removing the stationary direction.** Wang, Baranwal & Fountoulakis (NeurIPS 2024, arXiv:2405.13987) and Chen, Li, Qin & Hou (TMLR 2026, arXiv:2606.23572) prove that corrected convolutions saturate instead of degrading. Proposition 2 locates the same direction as the cause in our setting.
* **Shallow convolutions on CSBMs.** Baranwal, Fountoulakis & Jagannath (ICML 2021, arXiv:2102.06966; ICLR 2023, arXiv:2204.09297).
* **Linear models and spectral filters.** SGC (Wu et al., ICML 2019, arXiv:1902.07153). NT & Maehara (2019, arXiv:1905.09550), who argue that benchmark features are informative and graphs mainly denoise.
* **Spectral predictors of GCN performance.** Manir & Oates (2025, arXiv:2508.12993) use the Fiedler value empirically.
* **Random-matrix ingredients of our mean-field heuristic.** Baik, Ben Arous & Péché (arXiv:math/0403022); Benaych-Georges & Nadakuditi (arXiv:0910.2120); Decelle, Krzakala, Moore & Zdeborová (arXiv:1109.3041).

## 3. Theory

**Setting.** $G$ is a finite simple undirected graph. $\tilde A=A+I$, $\tilde D=\mathrm{diag}(\tilde A\mathbf 1)$, and $\hat A=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}=\sum_k\lambda_k u_ku_k^\top$. Labels are $y\in\{0,1\}^n$ with class fraction $\pi$. $P=I-\mathbf 1\mathbf 1^\top/n$ and $y_c=Py$. Features follow $x=f+\sigma g$ with $g\sim\mathcal N(0,I_n)$; Theorems 1 and 3 hold conditional on the graph. Node moments are $\mathrm{Cov}_n(a,b)=\tfrac1n a^\top Pb$. Define:

$$\rho_k=\frac{\langle u_k,y_c\rangle^2}{\|y_c\|^2},\quad M_L=\sum_k\rho_k\lambda_k^L,\quad c_k=\frac{\langle u_k,\mathbf 1\rangle}{\sqrt n},\quad G_L=\frac{\mathbf 1^\top\hat A^Ly_c}{\sqrt n\,\|y_c\|},\quad N_{2L}=\frac1n\sum_k\lambda_k^{2L}(1-c_k^2).$$

The Fisher ratio at depth $L$ is $J_L=C_L^2/(\mathrm{Var}_n(y)V_L-C_L^2)$, where $C_L=\mathbb E\,\mathrm{Cov}_n(y,\hat A^Lx)$ and $V_L=\mathbb E\,\mathrm{Var}_n(\hat A^Lx)$. For a binary label, $J$ equals the between-class to pooled-within-class variance ratio $\pi(1-\pi)\Delta^2/W$ (Fisher's correlation ratio).

**Theorem 1 (master formula).** If $f=\mu y_c$ and $S^2=\pi(1-\pi)\mu^2/\sigma^2$, then
$$J_L=\frac{M_L^2}{\mathrm{Var}_\rho(\lambda^L)-G_L^2+N_{2L}/S^2},\qquad \mathrm{Var}_\rho(\lambda^L)=M_{2L}-M_L^2 .$$

*Proof sketch.* Linearity and $\mathbb E\,g^\top Bg=\mathrm{tr}\,B$ give the following.
- $C_L=\mu\pi(1-\pi)M_L$.
- The signal variance is $\mu^2\pi(1-\pi)(M_{2L}-G_L^2)$, using $\|\hat A^Ly_c\|^2=\|y_c\|^2M_{2L}$ and $(\mathbf 1^\top\hat A^Ly_c)^2/n^2=\pi(1-\pi)G_L^2$.
- The noise variance is $\sigma^2N_{2L}$, since $\mathrm{tr}(\hat A^LP\hat A^L)=\sum_k\lambda_k^{2L}(1-c_k^2)$.

Substituting and dividing by $\mu^2\pi^2(1-\pi)^2$ gives the result. The full proof is in `THEORY.md`. We checked the identity with exact rational arithmetic on 240 random symmetric-matrix instances. $\square$

Each term has a direct reading:
- **signal** $M_L$: label energy that survives $L$ steps;
- **structural dispersion** $\mathrm{Var}_\rho(\lambda^L)-G_L^2\ge 0$: mixing harm, which appears when label energy is spread over several eigenvalues;
- **feature noise** $N_{2L}/S^2$: the denoising benefit, non-increasing in $L$.

The spectral gap enters only through $\rho$ and the noise moment. At $L=0$ the formula gives $J_0=S^2n/(n-1)$. With noise-free features ($S\to\infty$) we get $J_0=\infty$, so propagation helps only by denoising.

**Proposition 2 (degree floor).** With self-loops, every eigenvalue of $\hat A$ exceeds $-1$, because $I+\hat A=\tilde D^{-1/2}(D+A+2I)\tilde D^{-1/2}\succ0$. Hence
$$N_{2L}\;\longrightarrow\;N_\infty=\frac1n\sum_{C}\bigl(1-c_C^2\bigr),\qquad c_C^2=\frac{\bigl(\sum_{i\in C}\sqrt{\tilde d_i}\bigr)^2}{n\sum_{i\in C}\tilde d_i},$$
with one term per connected component $C$. For a connected graph, $N_\infty=\kappa/n$ with $\kappa=1-(\overline{\sqrt{\tilde d}})^2/\overline{\tilde d}\ge0$, and $\kappa=0$ iff the graph is regular. Furthermore $M_L\to\rho_1$, and
$$J_\infty=\frac{\rho_1^2}{\rho_1(\kappa-\rho_1)+\kappa/(nS^2)},\qquad\text{so}\qquad \rho_1\le\kappa .$$

The noise along the stationary vector $u_1\propto\tilde D^{1/2}\mathbf 1$ never decays. After centering, it follows the degrees instead of being constant. For this operator with a trained intercept, that is how linear oversmoothing happens. On a regular graph the floor vanishes, but that alone does not give a plateau (Proposition 5). Corrected convolutions avoid the floor by removing this direction explicitly, which matches our account (Wang et al., 2024; Chen et al., 2026). Wu et al. (2023) analyze $D^{-1}A$, whose stationary direction is constant. Their $\sigma^2/N$ variance floor is the variance of a global shift, and a trained intercept absorbs it.

**Proposition 5 (plateau criterion on regular graphs).** Let $G$ be connected and regular, with self-loops, so $\kappa=0$ and $G_L=0$. Define $\Lambda=\max_{k\ge2}|\lambda_k|$ with multiplicity $m_N$, $\ell=\max\{|\lambda_k|:\rho_k>0\}$, and $\rho_\pm$ the label mass on $\pm\Lambda$.
- If $\ell<\Lambda$, then $J_L\le (nS^2/m_N)(\ell/\Lambda)^{2L}\to0$.
- If $\ell=\Lambda$, then $J_L$ converges along even and odd $L$ to $(\rho_+\pm\rho_-)^2/\bigl((\rho_++\rho_-)-(\rho_+\pm\rho_-)^2+m_N/(nS^2)\bigr)$. So $\liminf J_L>0$ iff $\rho_+\neq\rho_-$.

*Counterexample.* On the self-looped 6-cycle with alternating labels, $y_c$ is the $-1/3$ eigenvector while the noise also occupies the two $2/3$ modes. Then $J_L=6S^2/(2\cdot4^L+1)\to0$ (checked exactly). *Proof:* the dispersion is $\ge0$ and $N_{2L}\ge m_N\Lambda^{2L}/n$; then expand $M_L$ and $M_{2L}$ around their $\Lambda^L$ terms along each parity (see `THEORY.md`, Prop. E). $\square$

**Theorem 3 (node-exact accuracy; elementary, cf. Dalle & Thiran 2024).** Each coordinate of $P\hat A^Lx$ is Gaussian with mean $m_i=(P\hat A^Lf)_i$ and variance
$$v_i=\sigma^2\Bigl[\sum_k\lambda_k^{2L}U_{ik}^2-\tfrac{2}{\sqrt n}\sum_k\lambda_k^{2L}U_{ik}c_k+\tfrac1n\sum_k\lambda_k^{2L}c_k^2\Bigr].$$
At $L=0$ this equals $\sigma^2(1-1/n)$. So for a fixed threshold $t$ and orientation $s$, the expected accuracy is $\frac1n\sum_i\Phi\bigl(s(2y_i-1)(m_i-t)/\sqrt{v_i}\bigr)$. $\square$

**Proposition 4 (closed-form useful depth, two-scale ansatz).** Assume, for $L\ge1$, $M_L=(1-\varepsilon)\lambda_s^L$, dispersion $\varepsilon(1-\varepsilon)\lambda_s^{2L}+\varepsilon a r^{2L}$ and $N_{2L}=ar^{2L}+\kappa/n$, with $0<r<\lambda_s<1$. Then $J_L$ is a decreasing function of the strictly convex $h(L)=(\alpha a r^{2L}+\beta)\lambda_s^{-2L}$, with $\alpha=\varepsilon+S^{-2}$ and $\beta=\kappa/(nS^2)$. Its maximizer is
$$L^\star=\frac{\log(an/\kappa)+\log(1+\varepsilon S^2)+\log\bigl(\log(\lambda_s/r)/\log(1/\lambda_s)\bigr)}{2\log(1/r)} .$$

Consequences:
- $L^\star$ grows like $\log n/(2\log(1/r))$. For dense CSBMs, $r\approx2/\sqrt{\bar d}$, which recovers Wu et al.'s $\log N/\log\log N$ rate. Since the rate is built into the ansatz, this is a consistency check, not independent evidence.
- $S^2$ enters only through $\log(1+\varepsilon S^2)$.
- $L^\star=\infty$ if $\kappa=0$, and $L^\star=0$ if $\lambda_s\le r$. The first case holds only under the ansatz, which assumes that the label's mode $\lambda_s$ decays more slowly than the noise bulk $r$ (compare Proposition 5).

We checked the derivative condition and convexity at 60 decimal digits. The semicircle bulk's moments decay like $R^{2L}L^{-3/2}$, so setting $r$ to the bulk edge overestimates $L^\star$.

**Where the predictor must fail.**
- Disconnected graphs: $\lambda=1$ has multiplicity equal to the number of components, so the global gap is 0.
- Bipartite components without self-loops: $\lambda=-1$, so $J_L$ depends on the parity of $L$.
- Coloured (graph-smooth) feature noise.
- Uncentered features: $\hat A^L\mathbf 1$ is not constant, which adds a degree-shaped nuisance.
- Estimation of the readout direction from few labels.
- Nonlinear networks.
- Heterophily: Theorem 1 handles it, because it uses $\lambda^{2L}$. An early draft claimed that self-loops force $L^\star=0$ under heterophily. That claim was wrong for dense graphs, and we have corrected it.

## 4. Numerical results (EXP-006)

The registered artifact is `experiments/runs/2026-12-16/EXP-006-98fa1d125915d00a.json`. It was recorded in the lab registry (status completed, clean tree). It supersedes two earlier artifacts: one used an iid standard error, and the other used an incomplete readout search for Theorem 3. Neither change moved any grid-cell prediction.

**CSBM.** The grid is $n\in\{500,2000\}$, $\bar d\in\{6,20\}$, $\gamma=(p-q)/(p+q)\in\{0.3,0.6\}$ and $s\in\{0.5,1,2\}$, giving 24 cells. Each cell has 6 graphs with 6 feature draws per graph, depths $L=0,\dots,32$, and a 1-D logistic readout trained on half the nodes. The one-SE sets use a cluster-by-graph SE.

| Best-depth predictor | Inputs | Hit within one-SE set | Exact match |
|---|---|---|---|
| Node-exact (Thm 3) | graph, labels, SNR | 24/24 | 19/24 |
| Exact $J$ (Thm 1) | graph, labels, SNR | 20/24 | 16/24 |
| Mean-field | $n,\bar d,\gamma,s$ | 15/24 | 12/24 |
| Spectral gap only | graph, SNR | 7/24 | 3/24 |
| Closed form (Prop. 4) | $n,\bar d,\gamma,s$ | 2/24 | 2/24 |

We also scored whole accuracy curves, using the mean absolute error of the mean curve over $L$ and taking the median over cells. The node-exact prediction scores 0.011 and the Gaussian proxy $\Phi(\sqrt{J})$ scores 0.027. Each MAE has a graph-bootstrap CI. The proxy is too pessimistic on sparse, degree-heterogeneous graphs. With $\bar d=6$ and $\gamma=0.6$, the trained readout peaks at $L=6$ to $11$, while $\arg\max J$ is $4$ to $5$. On those graphs node values are heavy-tailed mixtures, and the floor noise has few degrees of freedom.

**Planetoid.** The model is linear SGC: multinomial logistic regression on $\hat A^LX$ for $L\in\{0,\dots,6,8,\dots,64\}$, over five random 60/20/20 splits. The theory curves are one-vs-rest along the class-mean-difference direction and use all labels, so they are oracle diagnostics.

| Dataset | Observed $L^\star$ (one-SE set) | Label-spectral (white noise) | Gap only | Spearman with observed curve (label / gap) |
|---|---|---|---|---|
| Cora | 3 (2 to 5) | 4 | 24 | 0.95 / −0.44 |
| Citeseer | 2 (2 to 3) | 2 | 24 | 0.98 / −0.50 |
| Pubmed | 2 (2) | 2 | 64 | 0.73 / −0.99 |

The two other label-spectral variants (realized residual, coloured residual) hit 2/3 and 1/3.

## 5. Adversarial self-review (summary)

The same agent wrote this review after switching roles, so it is not an independent review. The full text is in `ADVERSARIAL_REVIEW.md`.
1. The Monte Carlo check of Theorem 1 is close to tautological, because the theorem is an identity. The exact-rational check is the one that means something.
2. The CSBM node-exact agreement is partly guaranteed by construction. The predictors that are truly a priori are weak (mean-field 15/24, closed form 2/24).
3. On Planetoid, we did not pre-register a primary variant. The variant that hit 3/3 is the least faithful one, so the forking-paths risk is real.
4. The gap-only rule is our own construction, not a published method.
5. We adopted the feature scaling and the node-exact predictor after seeing pilot results.
6. The disconnected and bipartite counterexample cells saturate at 100% accuracy, so they test little.
7. We corrected two formula normalizations during review; the code was correct throughout. The provenance hashes were first computed over CRLF bytes. This is documented and fixed for future runs.

## 6. Limitations

- Linear propagation only, and a scalar oracle readout direction.
- Binary one-vs-rest reduction for multi-class tasks.
- Oracle labels on the real graphs.
- Three real datasets.
- Six graphs per CSBM cell.
- The mean-field heuristic transfers dense random-matrix results to sparse normalized graphs without proof.
- No formal verification (Lean was not available; statement skeletons are in `FORMALIZATION.md`).
- No independent review.

The next tests are in `PROGRAM.md`: a pre-registered ten-dataset comparison, a deployable predictor estimated from 20 labels per class, and Lean proofs.

## 7. Reproducibility

Code is in `mathematical-proofs/useful-depth/numerical/`:
- `usefuldepth.py` (theory),
- `verify_identities.py` (exact checks, standard library only),
- `planetoid_loader.py` (restricted unpickler),
- `exp006.py` (experiment, run inside `lab.registry`).

Tests are in `tests/test_useful_depth.py`. The master seed is 20261216, the Planetoid split seeds are 1000 to 1004, and the torch seed is 0. The Planetoid raw files come from `kimiyoung/planetoid`, and their sha256 hashes are recorded in the registry record. Reproduce with:

```
python mathematical-proofs/useful-depth/numerical/verify_identities.py
python mathematical-proofs/useful-depth/numerical/exp006.py --planetoid data-cache/planetoid
python -m lab verify
```

The run takes about 50 minutes on a shared CPU with 2 threads.
