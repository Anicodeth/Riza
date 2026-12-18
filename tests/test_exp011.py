import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None


@unittest.skipIf(np is None, "optional research dependencies")
class PenaltyTest(unittest.TestCase):
    def test_diagonal_equals_standardized(self):
        from experiments import exp011 as e
        rng = np.random.default_rng(13)
        x = rng.normal(size=(64, 8))*10**np.linspace(-1, 1, 8)
        tr, te = np.arange(32), np.arange(32, 64)
        y = rng.choice([-1., 1.], 32)
        np.testing.assert_allclose(e.fit(x, y, tr, te, "raw-diag")[0],
                                   e.fit(x, y, tr, te, "std-unit")[0], atol=1e-8, rtol=0)
        self.assertFalse(np.allclose(e.fit(x, y, tr, te, "raw-unit")[0],
                                     e.fit(x, y, tr, te, "raw-diag")[0]))

    def test_free_intercept_and_translation(self):
        from experiments import exp011 as e
        rng = np.random.default_rng(14)
        x = rng.normal(size=(64, 8))
        tr, te = np.arange(32), np.arange(32, 64)
        y = rng.choice([-1., 1.], 32)
        a = np.column_stack((np.ones(64), x))
        free = a[te] @ np.linalg.solve(a[tr].T@a[tr]+np.diag([0]+[1]*8), a[tr].T@y)
        np.testing.assert_allclose(free, e.fit(x, y, tr, te, "raw-unit")[0], atol=1e-10)
        for arm in ["raw-unit", "raw-meanvar", "raw-diag", "std-unit"]:
            np.testing.assert_allclose(e.fit(x+3.7, y, tr, te, arm)[0], e.fit(x, y, tr, te, arm)[0], atol=1e-10)

    def test_meanvar_is_scalar(self):
        from experiments import exp011 as e
        rng = np.random.default_rng(15)
        x = rng.normal(size=(64, 8))*2.5
        tr, te = np.arange(32), np.arange(32, 64)
        y = rng.choice([-1., 1.], 32)
        _, h, a = e.fit(x, y, tr, te, "raw-meanvar")
        np.testing.assert_allclose(np.diag(h-a.T@a), np.full(8, x[tr].var(0).mean()))

    def test_no_hidden_labels(self):
        from experiments import exp011 as e

        class Run:
            def note_failure(self, *a, **k):
                raise AssertionError(a)
        p, x, y, ids, second = e.draw(803, "B")
        blocks = [x]
        for _ in e.K[1:]:
            blocks.append(p @ blocks[-1])
        one = e.condition(blocks, y, ids, second, Run(), 803, "B", "iso")
        flipped = y.copy()
        flipped[ids[32:]] *= -1
        two = e.condition(blocks, flipped, ids, second, Run(), 803, "B", "iso")
        self.assertEqual(one["frozen"], two["frozen"])
        self.assertEqual(one["cv_depth"], two["cv_depth"])


if __name__ == "__main__":
    unittest.main()
