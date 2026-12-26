"""Tests use fixture seeds outside the evaluation range."""
import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None


@unittest.skipIf(np is None, "optional research dependencies")
class ResidualTests(unittest.TestCase):
    def setUp(self):
        from experiments import exp013
        self.e = exp013

    def test_pairing(self):
        a, b = [self.e.draw(123, f) for f in self.e.FAMILIES]
        self.assertEqual(a[-1], self.e.draw(123, "same")[-1])
        self.assertNotEqual(a[-1], b[-1])
        self.assertEqual(len(np.unique(a[1], axis=0)), 256)
        np.testing.assert_array_equal(np.sort(np.concatenate(a[3])), np.arange(256))
        np.testing.assert_array_equal(a[0].toarray(), a[0].T.toarray())
        for x, y in zip([a[1], a[2], *a[3], a[4], *a[5]], [b[1], b[2], *b[3], b[4], *b[5]]):
            np.testing.assert_array_equal(x, y)
        self.assertEqual([len(i) for i in a[3]], [32, 32, 192])
        self.assertTrue(all(a[2][i].sum() == 0 for i in a[3]))

    def test_gradients(self):
        p, x, _, _, order, init, _ = self.e.draw(321, "cross")
        w = init[:3] + init[-1:]
        rng = np.random.default_rng(42)
        delta = rng.normal(size=len(x))
        _, history = self.e.forward(p, x, w, .1, order)
        g, d = [self.e.backward(p, w, .1, order, history, delta, flag)
                for flag in (False, True)]
        self.assertGreater(np.linalg.norm(g[0] - d[0]), 0)
        for i, grad in enumerate(g):
            if i:
                np.testing.assert_array_equal(grad, d[i])
            direction = rng.normal(size=grad.shape)
            def value(epsilon):
                u = w.copy()
                u[i] = u[i] + epsilon * direction
                return delta @ self.e.forward(p, x, u, .1, order)[0]
            fd = (value(1e-7) - value(-1e-7)) / 2e-7
            np.testing.assert_allclose(fd, (direction * grad).sum(), rtol=2e-6, atol=2e-6)

    def test_scale_and_collapse(self):
        y = np.array([-1., 1.])
        for s in (1., 3.):
            row = self.e.score(y, y, s * y[:, None])
            self.assertEqual(row["projection"], 1)
            self.assertEqual(row["variance"], s**2)
        self.assertEqual(self.e.score(y, y, np.ones((2, 3)))["projection"], 0)
