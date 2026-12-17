import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None


@unittest.skipIf(np is None, "optional research dependencies")
class CenterTest(unittest.TestCase):
    def test_intercept(self):
        from experiments import exp010 as e
        rng = np.random.default_rng(12)
        x = rng.normal(size=(64,8))
        tr, te = np.arange(32), np.arange(32,64)
        y = rng.choice([-1,1], 32)
        z = x/x[tr].std(0)
        a = np.column_stack((np.ones(64), z))
        penalty = np.diag([0]+[1]*8)
        free = a[te] @ np.linalg.solve(a[tr].T@a[tr]+penalty, a[tr].T@y)
        np.testing.assert_allclose(free, e.ridge(x,y,tr,te,1,1,1), atol=1e-10)
        self.assertFalse(np.allclose(free, e.ridge(x,y,tr,te,0,1,1)))

    def test_no_hidden_labels(self):
        from experiments import exp010 as e
        p,x,y,ids,fold = e.draw(801,"B")
        blocks = [x]
        for _ in e.K[1:]:
            blocks.append(p @ blocks[-1])
        one = e.predict(blocks,ids,fold,y)
        y[ids[32:]] *= -1
        two = e.predict(blocks,ids,fold,y)
        for a,b in zip(one,two):
            np.testing.assert_array_equal(a,b)

    def test_projection_and_degree(self):
        from experiments import exp010 as e
        for f in e.FAMILIES:
            p,x,y,ids,_ = e.draw(802,f)
            if f=="R":
                np.testing.assert_allclose(p@y, -7*y/13)
            projected = e.projected(p,ids[:32])
            np.testing.assert_allclose(projected@x, p@x-(p@x)[ids[:32]].mean(0),atol=1e-12)
            np.testing.assert_allclose(e.projected(projected,ids[:32]),projected,atol=1e-12)
