"""Tests for mathematical-proofs/useful-depth (stdlib parts always run; numpy parts skip if absent)."""
import io
import math
import pickle
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

NUM = Path(__file__).resolve().parents[1] / "mathematical-proofs" / "useful-depth" / "numerical"
sys.path.insert(0, str(NUM))
import usefuldepth as ud  # noqa: E402
import verify_identities as vi  # noqa: E402
import planetoid_loader as pl  # noqa: E402

try:
    import numpy as np  # noqa: F401
    import scipy  # noqa: F401
    HAVE_NUMPY = True
except Exception:  # pragma: no cover
    HAVE_NUMPY = False


class ExactIdentityTests(unittest.TestCase):
    def test_lemma1_between_within(self):
        self.assertTrue(vi.check_lemma1(40, random.Random(1)))

    def test_theorem_A_matches_definition_exactly(self):
        self.assertGreater(vi.check_theorem_A(12, random.Random(2)), 0)

    def test_structural_dispersion_nonnegative(self):
        self.assertTrue(vi.check_dispersion_nonneg(12, random.Random(3)))

    def test_J0_is_raw_fisher_ratio(self):
        self.assertTrue(vi.check_L0(12, random.Random(4)))

    def test_prop_D_stationary_and_convex(self):
        worst = vi.check_prop_D([(2000, 0.0125, 0.7, 0.45, 0.1, 1.0), (500, 0.04, 0.6, 0.5, 0.3, 4.0)])
        self.assertLess(float(worst), 1e-45)

    def test_eigenvector_label_on_regular_cycle(self):
        # n-cycle with self-loops: B=(A+I)/3; y=[1,0,1,0,...] is the lambda=-1/3 eigvec after centering
        n = 6
        B = vi.regular_cycle_with_loops(n)
        y = [1, 0] * (n // 2)
        for L in range(4):
            M, M2, Gsq, N, pi = ud.master_terms_exact(B, y, L)
            self.assertEqual(M, Fraction(-1, 3) ** L)
            self.assertEqual(M2 - M * M - Gsq, 0)       # no structural dispersion


class PlateauTests(unittest.TestCase):
    """THEORY Prop. E / Counterexample E.1: kappa = 0 does not by itself give a plateau."""

    def test_six_cycle_alternating_label_decays_exactly(self):
        B = vi.regular_cycle_with_loops(6)
        y = [1, 0, 1, 0, 1, 0]
        mu, sigma2 = Fraction(3, 2), Fraction(1)
        S2 = Fraction(1, 4) * mu * mu / sigma2
        for L in range(1, 5):
            J = ud.fisher_from_master_exact(B, y, mu, sigma2, L)
            self.assertEqual(J, 6 * S2 / (2 * 4 ** L + 1))
            self.assertEqual(J, ud.fisher_from_definition(B, y, [mu * (Fraction(v) - Fraction(1, 2)) for v in y], sigma2, L))
            self.assertLessEqual(J, 6 * S2 / 2 * Fraction(1, 4) ** L)       # Prop. E(a) bound n S^2/m_N (l/Lambda)^{2L}

    @unittest.skipUnless(HAVE_NUMPY, "numpy/scipy not installed")
    def test_six_cycle_half_label_plateaus_at_prop_E_limit(self):
        import numpy as np
        import scipy.sparse as sp
        n = 6
        A = sp.csr_matrix(([1.0] * (2 * n), (list(range(n)) * 2, [(i + 1) % n for i in range(n)] + [(i - 1) % n for i in range(n)])), shape=(n, n))
        Ah = ud.normalized_adjacency(A)
        y = np.array([1, 1, 1, 0, 0, 0])
        lam, U = np.linalg.eigh(Ah.toarray())
        yc = y - y.mean()
        rho = (U.T @ yc) ** 2 / (yc @ yc)
        Lam = 2 / 3
        on = np.isclose(np.abs(lam), Lam)
        rho_star, m_N = float(rho[on & (lam > 0)].sum()), int(on.sum())
        self.assertGreater(rho_star, 0.5)
        S2 = 0.25
        limit = rho_star ** 2 / (rho_star * (1 - rho_star) + m_N / (n * S2))
        # L=20: next label decay is (1/3)/(2/3) per step, so the limit is reached to ~1e-6; larger L would
        # hit cancellation in N_2L = tr/n - ||A^L 1||^2/n^2 (both ~1/6 here), see ADVERSARIAL_REVIEW 17.
        J = ud.exact_J_curve(Ah, y, S2, [20])["J"][0]
        self.assertAlmostEqual(J, limit, places=5)


class ClosedFormTests(unittest.TestCase):
    def test_conventions(self):
        self.assertEqual(ud.closed_form_Lstar(1000, 0.01, 0.4, 0.5, 0.1, 1.0), 0.0)     # lam_s <= r
        self.assertTrue(math.isinf(ud.closed_form_Lstar(1000, 0.0, 0.7, 0.5, 0.1, 1.0)))  # regular: no floor
        self.assertTrue(math.isinf(ud.closed_form_Lstar(1000, 0.01, 1.0, 0.5, 0.1, 1.0)))
        with self.assertRaises(ValueError):
            ud.closed_form_Lstar(1000, 0.01, 0.7, 1.0, 0.1, 1.0)

    def test_log_n_scaling(self):
        a = ud.closed_form_Lstar(10 ** 3, 0.01, 0.7, 0.4, 0.1, 1.0)
        b = ud.closed_form_Lstar(10 ** 6, 0.01, 0.7, 0.4, 0.1, 1.0)
        self.assertAlmostEqual(b - a, math.log(10 ** 3) / (2 * math.log(1 / 0.4)), places=9)

    def test_minimises_reduced_h(self):
        n, kappa, lam, r, eps, S2 = 2000, 0.0125, 0.7, 0.45, 0.1, 1.0
        L = ud.closed_form_Lstar(n, kappa, lam, r, eps, S2)
        alpha, beta = 1 / S2 + eps, kappa / (n * S2)
        h = lambda t: ud.reduced_h(t, alpha, beta, lam, r)  # noqa: E731
        self.assertLess(h(L), h(L - 0.25)); self.assertLess(h(L), h(L + 0.25))

    def test_master_J_noise_free_L0_infinite(self):
        self.assertTrue(math.isinf(ud.master_J(1.0, 1.0, 0.0, 1.0, float("inf"))))


class RestrictedUnpicklerTests(unittest.TestCase):
    def test_blocks_arbitrary_globals(self):
        class Evil:
            def __reduce__(self):
                return (print, ("pwned",))
        blob = pickle.dumps(Evil())
        with self.assertRaises(pickle.UnpicklingError):
            pl.RestrictedUnpickler(io.BytesIO(blob), encoding="latin1").load()

    def test_allows_defaultdict(self):
        from collections import defaultdict
        d = defaultdict(list); d[1].append(2)
        out = pl.RestrictedUnpickler(io.BytesIO(pickle.dumps(d, protocol=2)), encoding="latin1").load()
        self.assertEqual(out[1], [2])


@unittest.skipUnless(HAVE_NUMPY, "numpy/scipy not installed")
class NumericTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.rng = np.random.default_rng(0)
        A, y, p, q = ud.sample_csbm(120, 8, 0.5, self.rng)
        self.A, self.y = A, y
        self.Ah = ud.normalized_adjacency(A)

    def test_spectrum_in_range(self):
        lam = self.np.linalg.eigvalsh(self.Ah.toarray())
        self.assertLessEqual(lam.max(), 1 + 1e-10)
        self.assertGreater(lam.min(), -1)

    def test_spectral_form_equals_matrix_form(self):
        np = self.np
        n = self.Ah.shape[0]
        lam, U = np.linalg.eigh(self.Ah.toarray())
        yc = self.y - self.y.mean()
        psi = U.T @ yc; c = U.T @ np.ones(n) / math.sqrt(n)
        rho = psi ** 2 / (yc @ yc)
        Ls = [0, 1, 2, 5, 9]
        M, M2, G = ud.label_moments(self.Ah, self.y, Ls)
        tr = ud.trace_powers(self.Ah, Ls, mode="eig")
        for i, L in enumerate(Ls):
            self.assertAlmostEqual(M[i], float(np.sum(rho * lam ** L)), places=10)
            self.assertAlmostEqual(M2[i], float(np.sum(rho * lam ** (2 * L))), places=10)
            self.assertAlmostEqual(G[i], float(np.sum(lam ** L * c * psi)) / math.sqrt(yc @ yc), places=10)
            N = tr["tr2L_over_n"][i] - tr["one_term"][i]
            self.assertAlmostEqual(N, float(np.sum(lam ** (2 * L) * (1 - c ** 2))) / n, places=10)

    def test_master_equals_general_form(self):
        np = self.np
        Ls = [0, 1, 3, 6]
        s, S2 = 1.3, 0.25 * 1.3 ** 2  # balanced classes
        a = ud.exact_J_curve(self.Ah, self.y, S2, Ls)["J"]
        b = ud.general_J_curve(self.Ah, self.y, s * (self.y - self.y.mean()), 1.0, Ls)["J"]
        self.assertTrue(np.allclose(a, b, rtol=1e-9))

    def test_hutchinson_close_to_exact(self):
        np = self.np
        Ls = [1, 3]
        ex = ud.trace_powers(self.Ah, Ls, mode="eig")["tr2L_over_n"]
        hu = ud.trace_powers(self.Ah, Ls, mode="hutch", probes=400, seed=3)["tr2L_over_n"]
        self.assertTrue(np.allclose(ex, hu, rtol=0.15))

    def test_monte_carlo_ratio_of_means_small(self):
        """Theorem A vs a small Monte Carlo (ratio of means), L in {0,1,2}."""
        np = self.np
        n = self.Ah.shape[0]
        s = 1.0; S2 = 0.25
        Ls = [0, 1, 2]
        J = ud.exact_J_curve(self.Ah, self.y, S2, Ls)["J"]
        yc = self.y - self.y.mean(); var_y = yc @ yc / n
        X = s * yc[:, None] + self.rng.standard_normal((n, 4000))
        for i, L in enumerate(Ls):
            Z = X
            for _ in range(L):
                Z = self.Ah @ Z
            Zc = Z - Z.mean(axis=0)
            cov = (yc @ Zc / n).mean(); var = (np.sum(Zc * Zc, axis=0) / n).mean()
            Jmc = cov ** 2 / (var_y * var - cov ** 2)
            self.assertLess(abs(Jmc - J[i]) / J[i], 0.05)

    def test_node_moments_match_monte_carlo(self):
        """Theorem B ingredients: per-node mean/variance of P Â^L x vs 3000 draws."""
        np = self.np
        n = self.Ah.shape[0]
        lam, U = np.linalg.eigh(self.Ah.toarray())
        f = 0.7 * self.y.astype(float) + 0.3          # uncentered on purpose
        L = 3
        m, v = ud.node_moments(lam, U, f, 1.5, L)
        X = f[:, None] + math.sqrt(1.5) * self.rng.standard_normal((n, 3000))
        for _ in range(L):
            X = self.Ah @ X
        X = X - X.mean(axis=0)
        self.assertLess(np.max(np.abs(X.mean(axis=1) - m)), 0.05)
        self.assertLess(np.max(np.abs(X.var(axis=1) / v - 1)), 0.15)

    def test_degree_floor_is_limit_of_noise_moment(self):
        """THEORY Prop. C(iv): N_2L -> (1/n) sum_C (1 - c_C^2); kappa = 1 - c^2 for connected graphs."""
        np = self.np
        import scipy.sparse.csgraph as csgraph
        n = self.Ah.shape[0]
        lam = np.linalg.eigvalsh(self.Ah.toarray())
        Nf, K = ud.degree_floor(self.A)
        self.assertEqual(K, csgraph.connected_components(self.A, directed=False)[0])
        tr = ud.trace_powers(self.Ah, [400], mode="eig")
        N_large = tr["tr2L_over_n"][0] - tr["one_term"][0]
        self.assertAlmostEqual(N_large, Nf, places=9)
        if K == 1:
            deg = np.asarray(self.A.sum(axis=1)).ravel() + 1
            kappa = 1 - np.mean(np.sqrt(deg)) ** 2 / np.mean(deg)
            self.assertAlmostEqual(Nf, kappa / n, places=12)

    def test_degree_floor_zero_on_regular_graph(self):
        import scipy.sparse as sp
        n = 10
        rows = list(range(n)) + list(range(n)); cols = [(i + 1) % n for i in range(n)] + [(i - 1) % n for i in range(n)]
        A = sp.csr_matrix(([1.0] * (2 * n), (rows, cols)), shape=(n, n))
        Nf, K = ud.degree_floor(A)
        self.assertEqual(K, 1)
        self.assertAlmostEqual(Nf, 0.0, places=14)

    def test_theorem_B_spectral_variance_formula(self):
        """THEORY Theorem B spectral form with c_k = <u_k,1>/sqrt(n) (incl. the 1/n on the last term)."""
        np = self.np
        n = self.Ah.shape[0]
        lam, U = np.linalg.eigh(self.Ah.toarray())
        c = U.T @ np.ones(n) / math.sqrt(n)
        for L in (0, 1, 4):
            l2 = lam ** (2 * L)
            v_formula = (U * U) @ l2 - (2 / math.sqrt(n)) * (U @ (l2 * c)) + np.sum(l2 * c * c) / n
            _, v_code = ud.node_moments(lam, U, np.zeros(n), 1.0, L)
            B = np.linalg.matrix_power(self.Ah.toarray(), L)
            PB = B - B.mean(axis=0, keepdims=True)
            v_def = np.sum(PB * PB, axis=1)
            self.assertTrue(np.allclose(v_formula, v_def, atol=1e-10))
            self.assertTrue(np.allclose(v_code, v_def, atol=1e-10))
        v0 = (U * U) @ np.ones(n) - (2 / math.sqrt(n)) * (U @ c) + np.sum(c * c) / n
        self.assertTrue(np.allclose(v0, 1 - 1 / n))     # row norm of P at L = 0

    def test_best_fixed_readout_includes_constants_and_wide_thresholds(self):
        """Codex example: L=0, nine 0-labels, one 1-label, f=0.1*(y-mean), sigma2=1 -> >= 0.9 (constant)."""
        np = self.np
        import scipy.sparse as sp
        n = 10
        A = sp.csr_matrix(([1.0] * (2 * n), (list(range(n)) * 2, [(i + 1) % n for i in range(n)] + [(i - 1) % n for i in range(n)])), shape=(n, n))
        lam, U = np.linalg.eigh(ud.normalized_adjacency(A).toarray())
        y = np.array([0] * 9 + [1])
        acc = ud.node_exact_accuracy(lam, U, 0.1 * (y - y.mean()), y, 1.0, [0, 2])
        self.assertTrue(np.all(acc >= 0.9 - 1e-12))
        # an optimum outside the range of node means is found: one shifted node, huge variances elsewhere
        m = np.array([0.0, 0.0, 0.0, 5.0]); sd = np.array([1.0, 1.0, 1.0, 0.1]); yy = np.array([0, 0, 0, 1])
        best, t, _ = ud.best_fixed_readout(m, sd, yy)
        self.assertGreater(best, 0.9)

    def test_noise_moment_spectral_matches_and_avoids_cancellation(self):
        np = self.np
        import scipy.sparse as sp
        lam, U = np.linalg.eigh(self.Ah.toarray())
        tr = ud.trace_powers(self.Ah, [1, 3], mode="eig")
        self.assertTrue(np.allclose(ud.noise_moment_spectral(lam, U, [1, 3]), tr["tr2L_over_n"] - tr["one_term"], atol=1e-12))
        n = 12   # regular cycle: N_2L at L=60 is ~ (2/3)^120 / n >= 0, far below rounding of the old formula
        A = sp.csr_matrix(([1.0] * (2 * n), (list(range(n)) * 2, [(i + 1) % n for i in range(n)] + [(i - 1) % n for i in range(n)])), shape=(n, n))
        lam, U = np.linalg.eigh(ud.normalized_adjacency(A).toarray())
        N = ud.noise_moment_spectral(lam, U, [60], floor=0.0)[0]
        lam_nt = np.sort(np.abs(lam))[::-1][1]
        self.assertGreater(N, 0)
        self.assertLess(N, 2 * lam_nt ** 120)
        Nf, _ = ud.degree_floor(self.A)                  # irregular graph: analytic floor == eigenvector floor
        lam2, U2 = np.linalg.eigh(self.Ah.toarray())
        self.assertAlmostEqual(ud.noise_moment_spectral(lam2, U2, [200], floor=Nf)[0],
                               ud.noise_moment_spectral(lam2, U2, [200])[0], places=12)

    def test_noise_moment_keeps_slowly_mixing_modes(self):
        """Regression (Codex): a 1,200-node self-looped cycle has decaying modes within 1e-5 of 1."""
        np = self.np
        import scipy.sparse as sp
        n = 1200
        A = sp.csr_matrix(([1.0] * (2 * n), (list(range(n)) * 2, [(i + 1) % n for i in range(n)] + [(i - 1) % n for i in range(n)])), shape=(n, n))
        Ah = ud.normalized_adjacency(A)
        lam, U = np.linalg.eigh(Ah.toarray())
        self.assertTrue(np.any((lam < 1) & (lam > 1 - 1e-5)))            # the trap exists
        N = ud.noise_moment_spectral(lam, U, [64], floor=0.0)[0]
        tr = ud.trace_powers(Ah, [64], mode="eig")                          # large value: no cancellation issue here
        self.assertAlmostEqual(N, tr["tr2L_over_n"][0] - tr["one_term"][0], places=9)
        self.assertAlmostEqual(N, 0.04229018, places=6)

    def test_mean_field_reduces_to_S2_at_L0(self):
        mf = ud.mean_field_J(2000, 20, 0.6, 0.25, [0, 1])
        self.assertAlmostEqual(mf["J"][0], 0.25 / (1 + 1e-12), places=2)
        self.assertGreater(mf["J"][1], mf["J"][0])


LOOP = Path(__file__).resolve().parents[1] / "mathematical-proofs" / "useful-depth" / "loop"


@unittest.skipUnless(HAVE_NUMPY, "numpy/scipy not installed")
class RecursiveLoopTests(unittest.TestCase):
    """The loop's evaluation, diagnosis and design logic on synthetic cells (no experiment run)."""

    def setUp(self):
        sys.path.insert(0, str(LOOP))
        import recursive_loop as rl
        self.rl = rl

    def cell(self, dbar, gamma, emp, preds, hits):
        return {"n": 1000, "dbar": dbar, "gamma": gamma, "feature_snr_s": 1.0, "Lstar_empirical": emp,
                "Lstar_predicted": preds, "Lstar_hit_within_one_se": hits,
                "Lstar_exact_match": {k: preds[k] == emp for k in preds}}

    def synthetic(self):
        cells = []
        for i, d in enumerate([4, 6, 8, 12, 16, 20]):
            emp = 5
            mf = emp + (20 - d) // 2                 # mean-field error shrinks with dbar
            cells.append(self.cell(d, 0.5, emp, {"mean_field": mf, "closed_form": "inf", "node_exact_accuracy": emp, "gap_only": 30},
                                   {"mean_field": mf == emp, "node_exact_accuracy": True, "gap_only": False}))
        return cells

    def test_misses_skip_infinite_predictions(self):
        self.assertEqual(self.rl.misses(self.synthetic(), "closed_form"), [])

    def test_diagnose_finds_factor_and_skips_tested_pairs(self):
        cells = self.synthetic()
        d = self.rl.diagnose(cells)
        self.assertEqual((d["predictor"], d["factor"]), ("mean_field", "dbar"))
        self.assertLess(d["assoc"]["dbar"], 0)
        self.assertIsNone(self.rl.diagnose(cells, frozenset({("mean_field", "dbar")})))

    def test_design_sweeps_unseen_values_and_bounds_size(self):
        cells = self.synthetic()
        grid = self.rl.design_sweep(self.rl.diagnose(cells), cells, 1)
        self.assertLessEqual(len(grid), 6)
        self.assertTrue(all(g["dbar"] not in {4, 6, 8, 12, 16, 20} for g in grid))

    def test_evaluation_never_proposes_above_preliminary(self):
        cells = self.synthetic()
        recs = [({"path": "x", "sha256": "0" * 64}, {"csbm": {"cells": cells}})]
        hyps = [{"id": "H2", "status": "Hypothesis", "check": {"kind": "csbm_hit_rate", "predictor": "node_exact_accuracy",
                                                                "min_rate": 0.8, "beats": "gap_only"}},
                {"id": "Hm", "status": "Preliminary", "check": {"kind": "csbm_hit_rate", "predictor": "mean_field", "min_rate": 0.8}}]
        ev = {e["id"]: e for e in self.rl.evaluate_hypotheses(recs, hyps)}
        self.assertEqual(ev["H2"]["verdict"], "supported")
        self.assertEqual(ev["H2"]["proposed_status"], "Preliminary")
        self.assertEqual(ev["Hm"]["verdict"], "falsified")
        self.assertTrue(ev["Hm"]["proposed_status"].startswith("Hypothesis"))

    def test_judge_auto(self):
        cells = self.synthetic()
        diag = self.rl.diagnose(cells)
        prop = {"diagnosis": {k: v for k, v in diag.items() if k != "rows"}, "auto_hypothesis": {"id": "UD-AUTO-T"}}
        out = self.rl.judge_auto(prop, cells)
        self.assertEqual(out["verdict"], "supported")
        self.assertEqual(out["H2_out_of_sample"]["node_exact_hit"], 6)
        # regression (Codex P1): the sweep branch must keep the yield dictionary intact
        self.assertIsInstance(out["yield"], dict)
        self.assertIn("yield", out["yield"])
        self.assertEqual(len(out["dL_by_factor"]), 6)

    def test_screen_is_recorded_in_registry_with_all_candidates(self):
        """Regression (Codex P1): screening runs inside its own registry context, candidates attached."""
        import json, tempfile
        cells = self.synthetic()
        old = self.rl.REGISTRY_ROOT
        with tempfile.TemporaryDirectory() as tmp:
            try:
                self.rl.REGISTRY_ROOT = Path(tmp)
                p, grid, info = self.rl.design_screen(cells, 99, n_pick=2, n_screen=60,
                                                      candidates=[(6, 0.6, 1.0), (10, 0.6, 1.0), (10, 0.9, 1.0)])
            finally:
                self.rl.REGISTRY_ROOT = old
            rec = info["screen_record"]
            data = json.loads((Path(tmp) / rec["path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["experiment_id"], "EXP-006.loop99-screen")
            self.assertEqual(data["status"], "completed")
            self.assertEqual(len(data["result"]["all_candidates"]), 3)
            self.assertEqual(len(grid), 2)
            self.assertNotIn("all_candidates", info)


if __name__ == "__main__":
    unittest.main()
