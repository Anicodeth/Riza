import unittest

try:
    import numpy as np
    import scipy
    import torch
except ImportError:
    np = None


@unittest.skipIf(np is None, "optional research dependencies")
class DisagreementTest(unittest.TestCase):
    def test_bayes_posterior(self):
        from experiments import exp012 as e
        x = np.random.default_rng(3).standard_normal((50, 8))*2
        mu = 2*np.eye(3, 8)
        dens = np.exp(-((x[:, None]-mu[None])**2).sum(-1)/2)
        np.testing.assert_allclose(e.bayes(x), dens/dens.sum(1, keepdims=True), atol=1e-12)
        shifted = x.copy()
        shifted[:, 3:] += 3
        np.testing.assert_allclose(e.bayes(shifted), e.bayes(x))

    def test_auroc(self):
        from experiments import exp012 as e
        rng = np.random.default_rng(4)
        s = rng.integers(0, 5, 200).astype(float)
        pos, neg = rng.random(200) < .3, rng.random(200) < .5
        pos &= ~neg
        a, b = s[pos], s[neg]
        ref = ((a[:, None] > b).sum()+.5*(a[:, None] == b).sum())/(len(a)*len(b))
        self.assertAlmostEqual(e.auroc(s, pos, neg), ref, places=12)
        self.assertIsNone(e.auroc(s, np.zeros(200, bool), neg))

    def test_no_test_labels(self):
        from experiments import exp012 as e
        e.SIZES = dict(train=64, val=100, iid=200, shift=200)
        e.STEPS = 5
        data = e.draw(901)
        one = e.scores(data, 901)
        for k in ("iid", "shift"):
            x, y = data[k]
            data[k] = (x, (y+1) % 3)
        two = e.scores(data, 901)
        for a, b in zip(one[1].values(), two[1].values()):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(one[2], two[2])

    def tearDown(self):
        import importlib
        from experiments import exp012
        importlib.reload(exp012)


if __name__ == "__main__":
    unittest.main()
