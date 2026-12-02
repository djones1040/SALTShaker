"""
Equivalence and leakage tests for sharded SALTResids and traced
regularization weights, on testdata/. Slow: builds two SALTResids objects.
"""
import copy
import sys
import unittest

import numpy as np
from jax import numpy as jnp

from saltshaker.training.TrainSALT import TrainSALT, RunTraining
from saltshaker.training import saltresids, optimizers
from saltshaker.training.optimizers.gradientdescent import shardedrprop, rpropwithbacktracking
from saltshaker.util import readutils

NSHARDS, NVALIDATION = 3, 1


def buildresids(nshards, nvalidation, seed=0):
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        salt = TrainSALT()
        rt = RunTraining()
        rt.get_config_options(salt, "testdata/test.conf", None)
    finally:
        sys.argv = argv
    datadict = readutils.rdAllData(
        "testdata/data/SALT3TRAIN_K21_CSPDR3/SALT3TRAIN_K21_CSPDR3.LIST", False,
        dospec=True, peakmjdlist="testdata/test_pkmjd.LIST", binspecres=None,
        snparlist="testdata/test_pars.LIST", maxsn=None,
        specrecallist="testdata/test_spcrl.LIST")
    salt.kcordict = readutils.rdkcor(["CSP"], salt.options)
    options = copy.copy(salt.options)
    options.nshards, options.nvalidationshards, options.regtuningsplitseed = nshards, nvalidation, seed
    options.shardstrata = "specrichness"
    x, config = salt.initialParameters(datadict)
    return np.asarray(x), saltresids.SALTResids(datadict, salt.kcordict, config, options), options


class test_shardedresids(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.full, cls.options = buildresids(1, 0)
        _, cls.sharded, cls.shardoptions = buildresids(NSHARDS, NVALIDATION)
        cls.val = cls.sharded.validationshards
        cls.train = cls.sharded.trainingshards

    # ----- regularization weights -----

    def test_default_regweights_reproduce_config(self):
        r, x = self.full, self.x
        unc = r.calculatecachedvals(x, target="variances")
        implicit = np.asarray(r.lsqwrap(x, unc))
        explicit = np.asarray(r.lsqwrap(x, unc, regweights=r.defaultregweights))
        np.testing.assert_allclose(implicit, explicit, rtol=1e-12, atol=0)
        # Pre-refactor formula for the dyadic term
        coeffs = x[r.icomponents]
        fluxes = r.componentderiv @ coeffs.T
        num = ((r.dcompdphasederiv @ coeffs.T) * (r.dcompdwavederiv @ coeffs.T)
               - (r.ddcompdwavedphase @ coeffs.T) * fluxes) / r._regularizationdenominator(fluxes) ** 2
        norm = np.sqrt(r.regulardyad * r.relativeregularizationweights
                       / ((r.waveBins[0].size - 1) * (r.phaseBins[0].size - 1)) ** 2)
        old = (norm[np.newaxis, :] * (num / r.neff[:, np.newaxis])).flatten()
        np.testing.assert_allclose(np.asarray(r.dyadicRegularization(x, r.neff)), old, rtol=1e-12, atol=1e-300)

    def test_regweights_not_stale_under_jit(self):
        r, x = self.full, self.x
        base = float(r.maxlikefit(x))
        noreg = float(r.maxlikefit(x, doregularization=False))
        stronger = float(r.maxlikefit(x, regweights=r.defaultregweights.scaled(10.0)))
        again = float(r.maxlikefit(x))
        self.assertNotEqual(base, stronger)
        self.assertEqual(base, again)
        # The regularization part scales linearly with lambda
        np.testing.assert_allclose(stronger - noreg, 10 * (base - noreg), rtol=1e-10)

    # ----- sharding equivalence -----

    def test_padded_sizes_unchanged(self):
        for snid, sn in self.full.datadict.items():
            other = self.sharded.datadict[snid]
            for k in sn.photdata:
                self.assertEqual(len(sn.photdata[k]), len(other.photdata[k]))
            for k in sn.specdata:
                self.assertEqual(len(sn.specdata[k]), len(other.specdata[k]))

    def test_every_observation_in_its_sn_shard(self):
        r = self.sharded
        for shard in r.shards:
            for snid, _ in r.shardphotobs[shard] + r.shardspecobs[shard]:
                self.assertEqual(r.shardassignment[snid], shard)
        nobs = sum(len(r.shardphotobs[s]) + len(r.shardspecobs[s]) for s in r.shards)
        self.assertEqual(nobs, len(r.allphotdata) + len(r.allspecdata))

    def test_batched_matches_per_observation(self):
        # Packing observations into vmapped batches must not change any
        # observation's model flux, variance or residuals (guards against
        # per-observation attributes left out of __ismapped__)
        from saltshaker.util import batching
        from saltshaker.training import datamodels
        x = self.x
        for dtype, batches, objs in [
            (datamodels.modeledtrainingspectrum, self.full.shardbatchedspecdata[0], self.full.allspecdata),
            (datamodels.modeledtraininglightcurve, self.full.shardbatchedphotdata[0], self.full.allphotdata),
        ]:
            byid = {o.uniqueid: o for o in objs}
            iuid = dtype.__slots__.index("uniqueid")
            funcs = {
                "flux": batching.batchedmodelfunctions(dtype.modelflux, batches, dtype)(x),
                "variance": batching.batchedmodelfunctions(dtype.modelfluxvariance, batches, dtype)(x),
            }
            nchecked = 0
            for b, batch in enumerate(batches):
                for i, uid in enumerate(np.asarray(batch[iuid])):
                    obj = byid[str(uid)]
                    for name, direct in [("flux", obj.modelflux(x)), ("variance", obj.modelfluxvariance(x))]:
                        np.testing.assert_allclose(
                            np.asarray(funcs[name][b][i]), np.asarray(direct), rtol=1e-12, atol=0,
                            err_msg=f"{dtype.__name__} {uid}: batched {name} differs")
                    nchecked += 1
            self.assertEqual(nchecked, len(objs))

    def test_shard_none_matches_unsharded(self):
        x = self.x
        np.testing.assert_allclose(
            float(self.sharded.maxlikefit(x, dopriors=False)),
            float(self.full.maxlikefit(x, dopriors=False)), rtol=1e-12)

    def test_shard_losses_sum_to_full(self):
        r, x = self.sharded, self.x
        total = float(r.maxlikefit(x, dopriors=False))
        parts = sum(float(r.maxlikefit(x, dopriors=False, shard=s)) for s in r.shards)
        np.testing.assert_allclose(parts, total, rtol=1e-12)

    def test_shard_residuals_are_permutation(self):
        r, x = self.sharded, self.x
        full = np.asarray(self.full.lsqwrap(
            x, self.full.calculatecachedvals(x, target="variances"), dopriors=False))
        parts = np.concatenate([
            np.asarray(r.lsqwrap(x, r.calculatecachedvals(x, target="variances", shard=s),
                                 dopriors=False, shard=s))
            for s in r.shards])
        np.testing.assert_allclose(np.sort(parts), np.sort(full), rtol=1e-12, atol=1e-300)

    def test_shard_gradients_sum_to_full(self):
        r, x = self.sharded, self.x
        full = np.asarray(r.maxlikefit(x, dopriors=False, diff="grad"))
        parts = sum(np.asarray(r.maxlikefit(x, dopriors=False, shard=s, diff="grad")) for s in r.shards)
        np.testing.assert_allclose(parts, full, rtol=1e-8, atol=1e-8 * np.abs(full).max())

    def test_datascale(self):
        r, x = self.sharded, self.x
        s = self.train[0]
        one = float(r.maxlikefit(x, dopriors=False, shard=s))
        three = float(r.maxlikefit(x, dopriors=False, shard=s, datascale=3.0))
        np.testing.assert_allclose(three, 3 * one, rtol=1e-12)

    # ----- leakage guards -----

    def test_neff_excludes_validation_spectra(self):
        r = self.sharded
        np.testing.assert_allclose(r.neffRaw, r.rawEffectivePoints(r.trainingsnids))
        valonly = r.rawEffectivePoints(r.validationsnids)
        self.assertGreater(valonly.max(), 0)
        # The difference to the all-SN neff is exactly the validation spectra
        np.testing.assert_allclose(self.full.neffRaw - r.neffRaw, valonly, atol=1e-12)

    def test_population_indices_training_only(self):
        r = self.sharded
        for idx in [r.ix1_pop, *r.ic_pop]:
            for i in idx:
                snid = r.parlist[i].split("_", 1)[1]
                self.assertIn(snid, r.trainingsnids)
        self.assertEqual(r.ix1_pop.size, len(r.trainingsnids))

    def _snparam(self, snids, prefix="x1"):
        snid = sorted(snids)[0]
        return int(np.where(self.sharded.parlist == f"{prefix}_{snid}")[0][0])

    def test_validation_loss_independent_of_training_sn_params(self):
        r, x = self.sharded, self.x
        before, _, _ = r.validationloss(x)
        i = self._snparam(r.trainingsnids)
        after, _, _ = r.validationloss(_set(x, i, x[i] + 0.3))
        self.assertEqual(before, after)

    def test_primal_loss_independent_of_validation_sn_params(self):
        r, x = self.sharded, self.x
        train = r.normalizeshard(self.train)
        before = float(r.constrainedmaxlikefit(x, shard=train))
        i = self._snparam(r.validationsnids)
        after = float(r.constrainedmaxlikefit(_set(x, i, x[i] + 0.3), shard=train))
        self.assertEqual(before, after)

    def test_validation_nll_matches_maxlikefit(self):
        r, x = self.sharded, self.x
        loss, parts, _ = r.validationloss(x, metric="nll")
        xc = r.constraints.transformtoconstrainedparams(jnp.asarray(x), True)
        expected = -float(r.maxlikefit(xc, dopriors=False, shard=r.normalizeshard(self.val)))
        np.testing.assert_allclose(loss, expected, rtol=1e-10)
        np.testing.assert_allclose(parts["phot"] + parts["spec"], loss, rtol=1e-10)
        for metric in ("studentt", "medianpull"):
            value, _, _ = r.validationloss(x, metric=metric)
            self.assertTrue(np.isfinite(value))

    def _inner(self):
        names = set(rpropwithbacktracking.configoptionnames) | {
            "shardblockiters", "shardmaxepochs", "shardconvergencetolerance",
            "shardprofileiters", "shardorder"}
        options = copy.copy(self.shardoptions)
        for k, v in dict(shardblockiters=1, shardmaxepochs=1, shardconvergencetolerance=1e-3,
                         shardprofileiters=1, shardorder="fixed").items():
            setattr(options, k, v)
        shardedrprop.configoptionnames |= names
        return shardedrprop(self.x, self.sharded, options.outputdir, options)

    def test_refit_leaves_validation_and_error_model(self):
        inner = self._inner()
        x = jnp.asarray(self.x)
        X = np.asarray(inner.refit(x, niter=3))
        x = np.asarray(x)
        frozen = inner.validationsnparams | inner.errormodelparams
        np.testing.assert_array_equal(X[frozen], x[frozen])
        self.assertTrue(np.any(X[self.sharded.imodelonly] != x[self.sharded.imodelonly]))

    def test_leakage_assertion(self):
        inner = self._inner()
        with self.assertRaises(AssertionError):
            inner.modelblock(jnp.asarray(self.x), self.val[0], niter=1)
        with self.assertRaises(AssertionError):
            inner.assertnoleakage(inner.validationsnparams, self.train[0])
        inner.assertnoleakage(self.sharded.imodelonly, self.train[0])

    # ----- cross-validation folds -----

    def _otherfold(self):
        if not hasattr(type(self), "_fold1"):
            from saltshaker.training.saltresids import saltconfiguration
            r = self.sharded
            options = copy.copy(self.shardoptions)
            options.validationfold = 1
            config = saltconfiguration(r.parlist, r.phaseknotloc, r.waveknotloc,
                                       r.errphaseknotloc, r.errwaveknotloc)
            type(self)._fold1 = saltresids.SALTResids(
                r.rawdatadict, r.kcordict, config, options, shareddata=r)
        return self._fold1

    def test_fold_rotates_validation_and_shares_data(self):
        r, f = self.sharded, self._otherfold()
        self.assertEqual(f.shardassignment, r.shardassignment)
        self.assertNotEqual(f.validationshards, r.validationshards)
        self.assertTrue(f.validationsnids.isdisjoint(r.validationsnids))
        self.assertIs(f.datadict, r.datadict)
        self.assertIs(f.shardbatchedphotdata, r.shardbatchedphotdata)
        np.testing.assert_allclose(f.neffRaw, f.rawEffectivePoints(f.trainingsnids))
        self.assertEqual(set(f.parlist[i].split("_", 1)[1] for i in f.ix1_pop), set(f.trainingsnids))
        # Losses on a given shard do not depend on which fold the object is
        for s in r.shards:
            np.testing.assert_allclose(float(f.maxlikefit(self.x, dopriors=False, shard=s)),
                                       float(r.maxlikefit(self.x, dopriors=False, shard=s)), rtol=1e-12)


def _set(x, i, value):
    y = np.array(x, copy=True)
    y[i] = value
    return y


if __name__ == "__main__":
    unittest.main()
