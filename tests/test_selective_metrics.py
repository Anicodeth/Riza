"""Tests for experiments/selective/metrics.py (EXP-009).

The closed-form cases use the pure-Python reference functions and run without numpy (CI).
The numpy implementations are checked against them when numpy is installed.
"""
import importlib.util
import math
import random
import unittest

from experiments.selective import metrics as m

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class ClosedFormTests(unittest.TestCase):
    def test_worst_ranking_single_error(self):
        # error ranked first: risks 1, 1/2, 1/3, 1/4 -> AURC = (1 + 1/2 + 1/3 + 1/4) / 4
        scores, errors = [4, 3, 2, 1], [1, 0, 0, 0]
        self.assertAlmostEqual(m.aurc_ref(scores, errors), (1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)

    def test_perfect_ranking_equals_optimum(self):
        scores, errors = [5, 4, 3, 2, 1], [0, 0, 0, 1, 1]
        # risks 0, 0, 0, 1/4, 2/5
        self.assertAlmostEqual(m.aurc_ref(scores, errors), (1 / 4 + 2 / 5) / 5)
        self.assertAlmostEqual(m.aurc_optimal(2, 5), (1 / 4 + 2 / 5) / 5)

    def test_optimal_single_error(self):
        self.assertAlmostEqual(m.aurc_optimal(1, 4), 1 / 4 / 4)
        self.assertEqual(m.aurc_optimal(0, 10), 0.0)
        # all wrong: risk 1 everywhere
        self.assertAlmostEqual(m.aurc_optimal(7, 7), 1.0)

    def test_optimal_matches_large_n_approximation(self):
        n, r = 20000, 0.2
        exact = m.aurc_optimal(int(n * r), n)
        self.assertAlmostEqual(exact, m.aurc_optimal_approx(r), places=4)

    def test_all_ties_gives_error_rate(self):
        scores, errors = [0.7] * 10, [1, 0, 0, 1, 0, 0, 0, 0, 1, 0]
        self.assertAlmostEqual(m.aurc_ref(scores, errors), 0.3)
        cov, risk = m.rc_curve_ref(scores, errors)
        self.assertEqual(cov, [1.0])
        self.assertAlmostEqual(risk[0], 0.3)

    def test_partial_ties(self):
        # groups by score: {3: [0, 1]}, {1: [0]} -> group risks 1/2 (cov 2/3), 1/3 (cov 1)
        scores, errors = [3, 3, 1], [0, 1, 0]
        self.assertAlmostEqual(m.aurc_ref(scores, errors), 2 / 3 * 1 / 2 + 1 / 3 * 1 / 3)

    def test_auroc_closed_forms(self):
        self.assertEqual(m.auroc_ref([3, 2, 1], [0, 0, 1]), 1.0)
        self.assertEqual(m.auroc_ref([1, 2, 3], [0, 0, 1]), 0.0)
        self.assertEqual(m.auroc_ref([1, 1, 1], [0, 1, 0]), 0.5)
        self.assertTrue(math.isnan(m.auroc_ref([1, 2], [0, 0])))

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            m.aurc_ref([], [])
        with self.assertRaises(ValueError):
            m.aurc_optimal(3, 2)

    def test_temperature_can_reorder_msp_for_three_classes(self):
        # Max-softmax is not a monotone function of a temperature-independent score when K > 2:
        # input a has two runners-up 1 logit behind, b has one runner-up 0.5 behind.
        a, b = [0.0, -1.0, -1.0], [0.0, -0.5, -10.0]

        def msp(z, t):
            e = [math.exp((v - max(z)) / t) for v in z]
            return max(e) / sum(e)

        self.assertLess(msp(a, 1.0), msp(b, 1.0))
        self.assertGreater(msp(a, 0.25), msp(b, 0.25))
        # ... whereas max logit and the logit margin scale by 1/T and keep their order.
        self.assertEqual(max(a) - sorted(a)[-2] > max(b) - sorted(b)[-2], (max(a) - sorted(a)[-2]) / 0.25 > (max(b) - sorted(b)[-2]) / 0.25)

    def test_binary_msp_is_temperature_invariant(self):
        rng = random.Random(0)
        zs = [[rng.gauss(0, 2), rng.gauss(0, 2)] for _ in range(200)]

        def msp(z, t):
            d = abs(z[0] - z[1]) / t
            return 1 / (1 + math.exp(-d))

        for t in (0.3, 3.0):
            order1 = sorted(range(200), key=lambda i: msp(zs[i], 1.0))
            order_t = sorted(range(200), key=lambda i: msp(zs[i], t))
            self.assertEqual(order1, order_t)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class NumpyAgreementTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.np = np

    def test_matches_reference_on_random_and_tied_data(self):
        np = self.np
        rng = np.random.default_rng(1)
        for trial in range(30):
            n = int(rng.integers(1, 60))
            s = rng.integers(0, 6, n).astype(float) if trial % 2 else rng.normal(size=n)
            e = (rng.random(n) < 0.3).astype(float)
            self.assertAlmostEqual(m.aurc(s, e), m.aurc_ref(s.tolist(), e.tolist()), places=12)
            cov, risk, _ = m.rc_curve(s, e)
            cr, rr = m.rc_curve_ref(s.tolist(), e.tolist())
            np.testing.assert_allclose(cov, cr)
            np.testing.assert_allclose(risk, rr)
            a, b = m.auroc(s, e), m.auroc_ref(s.tolist(), e.tolist())
            if math.isnan(b):
                self.assertTrue(math.isnan(a))
            else:
                self.assertAlmostEqual(a, b, places=12)

    def test_e_aurc_zero_for_oracle_ranking(self):
        np = self.np
        e = np.array([0, 1, 0, 0, 1, 0, 0, 0], dtype=float)
        self.assertAlmostEqual(m.e_aurc(1 - e + np.arange(8) * 1e-3, e), 0.0)

    def test_thresholds(self):
        np = self.np
        s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        e = np.array([0, 0, 1, 0, 1])
        tau = m.threshold_for_coverage(s, 0.6)
        self.assertEqual(tau, 0.7)
        self.assertEqual(m.selective_at(s, e, tau), {"coverage": 0.6, "risk": 1 / 3, "accepted": 3})
        # risks along the curve: 0, 0, 1/3, 1/4, 2/5 -> largest coverage with risk <= 0.25 is 0.8
        self.assertEqual(m.threshold_for_risk(s, e, 0.25), 0.6)
        self.assertEqual(m.threshold_for_risk(s, np.ones(5), 0.1), float("inf"))
        self.assertIsNone(m.selective_at(s, e, float("inf"))["risk"])
        self.assertAlmostEqual(m.risk_at_coverage(s, e, 0.4), 0.0)

    def test_temperature_invariance_of_logit_scores(self):
        np = self.np
        rng = np.random.default_rng(2)
        z = rng.normal(size=(500, 10)) * 3
        err = (rng.random(500) < 0.25).astype(float)
        for t in (0.5, 2.0, 7.0):
            self.assertAlmostEqual(m.aurc(m.max_logit(z / t), err), m.aurc(m.max_logit(z), err), places=12)
            self.assertAlmostEqual(m.aurc(m.logit_margin(z / t), err), m.aurc(m.logit_margin(z), err), places=12)

    def test_scores(self):
        np = self.np
        p = np.array([[0.5, 0.5], [1.0, 0.0]])
        np.testing.assert_allclose(m.msp(p), [0.5, 1.0])
        np.testing.assert_allclose(m.neg_entropy(p), [math.log(0.5), 0.0], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
