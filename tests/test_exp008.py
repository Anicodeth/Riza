import itertools
import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None


@unittest.skipIf(np is None, "research extras required")
class SelectorTest(unittest.TestCase):
    def test_label_isolation(self):
        from experiments import exp008 as e
        for family in e.FAMILIES:
            p, y, z, ids, folds, _ = e.draw(902, family)
            self.assertFalse(set(ids[:32]) & set(ids[32:]))
            m = e.moments(p, ids[:32])
            first = e.locked(p, z, ids, folds, m, y)
            y[ids[32:]] *= -1
            second = e.locked(p, z, ids, folds, m, y)
            for a, b in zip(first, second):
                np.testing.assert_array_equal(a, b)

    def test_estimator(self):
        from experiments import exp008 as e
        p = np.array([[.6, .4, 0], [.4, .3, .3], [0, .3, .7]])
        y = np.array([1, -1, -1])
        estimates = []
        for tr in itertools.combinations(range(3), 2):
            sub = p[np.ix_(tr, tr)]
            estimates.append(e.signed(sub, p.trace(), y[list(tr)], 3))
        self.assertAlmostEqual(np.mean(estimates), y @ p @ y / 3)

    def test_constant_class(self):
        from experiments import exp008 as e
        self.assertEqual(e.ridge(np.ones((4, 2)), -np.ones(3),
                                 [0, 1, 2], [3])[0], -1)
