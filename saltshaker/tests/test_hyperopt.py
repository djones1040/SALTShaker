import unittest

import numpy as np
from jax import config

config.update("jax_enable_x64", True)  # as in training (set by the optimizers)
from scipy.optimize import minimize_scalar

from saltshaker.training import hyperopt
from saltshaker.training.datamodels import SALTregularizationweights


class ridgeproblem:
    """Ridge regression with a held-out set; the validation-optimal lambda is
    found by dense 1-D minimization of the exact validation loss."""

    def __init__(self, seed=1, ntrain=40, nval=200, ndim=25, noise=1.0):
        rng = np.random.default_rng(seed)
        theta = rng.normal(size=ndim) * np.exp(-np.arange(ndim) / 5)
        self.A = rng.normal(size=(ntrain, ndim))
        self.y = self.A @ theta + noise * rng.normal(size=ntrain)
        self.Av = rng.normal(size=(nval, ndim))
        self.yv = self.Av @ theta + noise * rng.normal(size=nval)

    def valloss(self, log10lam):
        lam = 10.0**log10lam
        n = self.A.shape[1]
        fit = np.linalg.solve(self.A.T @ self.A + lam * np.eye(n), self.A.T @ self.y)
        return float(((self.Av @ fit - self.yv) ** 2).sum())

    def optimum(self, low, high):
        return minimize_scalar(self.valloss, bounds=(low, high), method="bounded",
                               options={"xatol": 1e-6}).x


def run(optimizer, problem):
    while not optimizer.converged():
        z = optimizer.propose()
        if z is None:
            break
        optimizer.observe(z, problem.valloss(z["scale"]))
    return optimizer.best()


class test_hyperopt(unittest.TestCase):
    def setUp(self):
        self.problem = ridgeproblem()
        self.low, self.high = -3.0, 3.0
        self.truth = self.problem.optimum(self.low, self.high)
        # Interior optimum, otherwise the test is not informative
        self.assertTrue(self.low + 0.5 < self.truth < self.high - 0.5)

    def test_parsegrid(self):
        dims = hyperopt.parsegrid("scale:-2,2,5; phasewave:-1,1,3")
        self.assertEqual(dims, {"scale": (-2.0, 2.0, 5), "phasewave": (-1.0, 1.0, 3)})
        with self.assertRaises(ValueError):
            hyperopt.parsegrid("bogus:-1,1,3")
        with self.assertRaises(ValueError):
            hyperopt.parsegrid("scale:-1,1")

    def test_grid_finds_optimum_within_resolution(self):
        nsteps = 25
        step = (self.high - self.low) / (nsteps - 1)
        opt = hyperopt.gethyperoptimizer("grid")({"scale": (self.low, self.high, nsteps)})
        z, _ = run(opt, self.problem)
        self.assertLessEqual(abs(z["scale"] - self.truth), step / 2 + 1e-9)

    def test_grid_strong_to_weak(self):
        opt = hyperopt.gridhyperopt({"scale": (-1, 1, 3), "phasewave": (-1, 1, 2)})
        order = []
        while not opt.converged():
            z = opt.propose()
            order.append(z["scale"])
            opt.observe(z, 0.0)
        self.assertEqual(order, sorted(order, reverse=True))
        self.assertEqual(len(order), 6)

    def test_bayesopt_finds_optimum(self):
        opt = hyperopt.gethyperoptimizer("bo")({"scale": (self.low, self.high, 0)}, maxevals=15, seed=0)
        z, _ = run(opt, self.problem)
        self.assertLessEqual(abs(z["scale"] - self.truth), 0.25)

    def test_parametrization(self):
        base = SALTregularizationweights.fromstrengths(1e4, 1.0, 40.0, [1.0, 10.0])
        p = hyperopt.regularizationparametrization(base, ["scale", "phasewave"])
        lam = np.asarray(p.weights({"scale": 1.0, "phasewave": 2.0}).lambdas)
        b = np.asarray(base.lambdas)
        np.testing.assert_allclose(lam[0], b[0] * 10)
        np.testing.assert_allclose(lam[1], b[1] * 100)
        np.testing.assert_allclose(lam[2], b[2] * 1)
        # Component ratios stay tied
        np.testing.assert_allclose(lam[:, 1] / lam[:, 0], b[:, 1] / b[:, 0])
        with self.assertRaises(ValueError):
            hyperopt.regularizationparametrization(base, ["variant"], tiecomponents=True)
        untied = hyperopt.regularizationparametrization(base, ["variant"], tiecomponents=False)
        lam = np.asarray(untied.weights({"variant": 1.0}).lambdas)
        np.testing.assert_allclose(lam[:, 1], b[:, 1] * 10)
        np.testing.assert_allclose(lam[:, 0], b[:, 0])


if __name__ == "__main__":
    unittest.main()
