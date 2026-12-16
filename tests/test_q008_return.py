import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None


@unittest.skipIf(np is None, "optional NumPy and SciPy")
class ReturnTests(unittest.TestCase):
    def test_matched_graphs(self):
        from experiments import q008_return as q
        for b in q.CROSS:
            for local in (True, False):
                p = q.graph(b, local, 77)
                self.assertTrue(np.all(np.diff(p.indptr) == 13))
                self.assertTrue(np.allclose(p.diagonal(), 1/13))
                self.assertTrue(np.allclose(p @ q.Y, q.Y * (13-2*b)/13))
                impulse = np.eye(2*q.M, 3)
                for _ in range(4):
                    impulse = p @ impulse
                self.assertTrue(np.allclose((impulse**2).sum(0), impulse[:, 0] @ impulse[:, 0]))

    def test_split_and_contrast(self):
        from experiments import q008_return as q
        x, tr = q.sample(77)
        self.assertEqual(tr.sum(), 256)
        self.assertEqual(q.accuracy(q.Y[:, None], tr), 1)
        self.assertTrue(np.array_equal(x, q.sample(77)[0]))
        vals = np.zeros((32, 2, 6))
        vals[:, 0, 3] = .25
        vals[:, 1, 1] = .125
        self.assertAlmostEqual(q.intervals(vals)["interaction_d4_minus_d1"]["mean"], .375)
