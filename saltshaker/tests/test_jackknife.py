import unittest

import numpy as np
from scipy import sparse as scisparse

from saltshaker.training.jackknife import jackknifeparametershifts, jackknifecovariance, leaveoneoutgradient


def blockarrowproblem(rng, nmodel=6, ngroups=8, ngrouppars=2, nrowspergroup=12, coupling=False):
    """Random linear least-squares problem with SALT-like structure: global (model)
    parameters, per-group parameters seen only by that group's rows, model-only prior
    rows, and optionally a row coupling all groups' first parameter."""
    nrows = ngroups * nrowspergroup + nmodel + (1 if coupling else 0)
    ncols = nmodel + ngroups * ngrouppars
    jac = np.zeros((nrows, ncols))
    groupcols, grouprows = [], []
    for i in range(ngroups):
        rows = np.arange(i * nrowspergroup, (i + 1) * nrowspergroup)
        cols = nmodel + np.arange(i * ngrouppars, (i + 1) * ngrouppars)
        jac[np.ix_(rows, np.arange(nmodel))] = rng.normal(size=(rows.size, nmodel))
        jac[np.ix_(rows, cols)] = rng.normal(size=(rows.size, ngrouppars))
        groupcols.append(cols)
        grouprows.append(rows)
    priorrows = ngroups * nrowspergroup + np.arange(nmodel)
    jac[priorrows, np.arange(nmodel)] = 0.3
    couplingrows = []
    if coupling:
        jac[-1, [cols[0] for cols in groupcols]] = 2.0
        couplingrows = [nrows - 1]
    data = rng.normal(size=nrows)
    return jac, data, np.arange(nmodel), groupcols, grouprows, couplingrows


def bestfit(jac, data):
    theta = np.linalg.lstsq(jac, data, rcond=None)[0]
    return theta, jac @ theta - data


class test_jackknife(unittest.TestCase):

    def test_shifts_match_refits(self):
        """For a linear model without coupling rows, the shifts are exact leave-one-out refits."""
        rng = np.random.default_rng(1)
        jac, data, modelcols, groupcols, grouprows, _ = blockarrowproblem(rng)
        theta, resids = bestfit(jac, data)

        shifts, heff, influence, nclipped = jackknifeparametershifts(
            scisparse.csr_matrix(jac), resids, modelcols, groupcols, grouprows
        )
        self.assertEqual(nclipped, 0)

        for i in range(len(groupcols)):
            keeprows = np.setdiff1d(np.arange(jac.shape[0]), grouprows[i])
            keepcols = np.setdiff1d(np.arange(jac.shape[1]), groupcols[i])
            thetaloo = np.linalg.lstsq(jac[np.ix_(keeprows, keepcols)], data[keeprows], rcond=None)[0]
            expected = thetaloo[: modelcols.size] - theta[modelcols]
            np.testing.assert_allclose(shifts[i], expected, rtol=1e-8, atol=1e-10)
            self.assertAlmostEqual(influence[i], expected @ heff @ expected, places=8)

    def test_effective_hessian_with_coupling(self):
        """With coupling rows, heff is the exact Schur complement of the full Hessian."""
        rng = np.random.default_rng(2)
        jac, data, modelcols, groupcols, grouprows, couplingrows = blockarrowproblem(rng, coupling=True)
        _, resids = bestfit(jac, data)
        _, heff, _, _ = jackknifeparametershifts(
            scisparse.csr_matrix(jac), resids, modelcols, groupcols, grouprows, couplingrows
        )
        hessian = jac.T @ jac
        groupall = np.setdiff1d(np.arange(jac.shape[1]), modelcols)
        expected = hessian[np.ix_(modelcols, modelcols)] - hessian[np.ix_(modelcols, groupall)] @ np.linalg.solve(
            hessian[np.ix_(groupall, groupall)], hessian[np.ix_(groupall, modelcols)]
        )
        np.testing.assert_allclose(heff, expected, rtol=1e-8, atol=1e-8)

    def test_gradient_methods_agree(self):
        """Residual-space and parameter-space forms agree, for tall and wide blocks, with
        rank-deficient Jacobians, and when leverage eigenvalues are clipped."""
        rng = np.random.default_rng(4)
        for m, t, rank in [(40, 8, 8), (5, 12, 5), (30, 10, 6)]:
            jt = rng.normal(size=(m, rank)) @ rng.normal(size=(rank, t))
            resid = rng.normal(size=m)
            a = rng.normal(size=(t, t))
            for scale in [1e-3, 10.0]:  # small and large leverage
                sigma = scale * (a @ a.T + t * np.identity(t)) / np.linalg.norm(jt) ** 2
                gres, nres = leaveoneoutgradient(jt, resid, sigma, method="residual")
                gpar, npar = leaveoneoutgradient(jt, resid, sigma, method="parameter")
                self.assertEqual(nres, npar)
                np.testing.assert_allclose(gpar, gres, rtol=1e-7, atol=1e-9 * np.abs(gres).max())
        self.assertGreater(nres, 0)  # the large-leverage case exercises clipping

    def test_covariance(self):
        shifts = np.random.default_rng(3).normal(size=(20, 4))
        expected = 19 / 20 * np.cov(shifts.T, bias=True) * 20
        np.testing.assert_allclose(jackknifecovariance(shifts), expected)


class test_jackknife_saltresids(unittest.TestCase):

    def test_jackknife_errors_on_testdata(self):
        """Residual-to-SN bookkeeping is consistent and the jackknife gives a usable covariance."""
        from saltshaker.training.TrainSALT import TrainSALT, RunTraining
        from saltshaker.training import saltresids
        from saltshaker.util import readutils

        salt = TrainSALT()
        rt = RunTraining()
        rt.get_config_options(salt, 'testdata/test.conf', None)
        datadict = readutils.rdAllData(
            'testdata/data/SALT3TRAIN_K21_CSPDR3/SALT3TRAIN_K21_CSPDR3.LIST', False,
            dospec=True, peakmjdlist='testdata/test_pkmjd.LIST', binspecres=None,
            snparlist='testdata/test_pars.LIST', maxsn=None,
            specrecallist='testdata/test_spcrl.LIST')
        salt.kcordict = readutils.rdkcor(['CSP'], salt.options)
        x, modelconfiguration = salt.initialParameters(datadict)
        res = saltresids.SALTResids(datadict, salt.kcordict, modelconfiguration, salt.options)

        uncertainties = res.calculatecachedvals(x, target='variances')
        sources = np.array(res.lsqwrap_sources(x, uncertainties, dospecresids=res.dospec))
        owners = res.datarowowners()
        self.assertEqual(owners.size, np.isin(sources, ['phot', 'spec']).sum())
        self.assertTrue(np.all(sources[: owners.size] != 'priors'))

        sigma = res.estimateparametererrorsfromjackknife(x)
        modelparams = res.errorcalcmodelparams()
        self.assertTrue(np.all(np.isfinite(sigma)))
        self.assertTrue(np.all(np.diag(sigma)[modelparams] > 0))
        self.assertTrue(np.all(sigma[~modelparams] == 0))
        self.assertEqual(len(res.jackknifeinfluence), len(res.datadict))


if __name__ == "__main__":
    unittest.main()
