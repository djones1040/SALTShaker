"""
Regularization tuning against a held-out validation loss.

The ``regtuning`` optimizer composes a :class:`shardedrprop` primal optimizer
with a hyperoptimizer from :mod:`saltshaker.training.hyperopt`:

1. burn in once at the configured regularization (this also fits the error
   model, which is then frozen);
2. for each regularization proposed by the hyperoptimizer, warm-start a refit
   from the cached solution with the nearest strengths, profile the
   validation SNe with the model fixed, and score them. By default
   (``regtuningrefit = full``) the refit fits the flux model and training-SN
   parameters on all training shards together; ``sharded`` instead runs
   ``regtuningepochs`` sharded epochs;
3. take the regularization with the lowest validation loss and (by default)
   retrain on all SNe with it, refitting the error model.

Select with ``optimizer = regtuning`` and set ``nshards`` / ``nvalidationshards``.
"""

import copy
import csv
import logging
import sys
from os import path

import numpy as np
from jax import numpy as jnp

from saltshaker.config.configparsing import *
from saltshaker.training import hyperopt
from saltshaker.util import sharding

from .__optimizers__ import salttrainingoptimizer
from .gradientdescent import shardedrprop

log = logging.getLogger(__name__)


class regtuning(salttrainingoptimizer):
    configoptionnames = set()

    def __init__(self, guess, saltresids, outputdir, options):
        super().__init__(guess, saltresids, outputdir, options)
        self.saltobj = saltresids
        self.options = options
        for x in self.configoptionnames:
            self.__dict__[x] = getattr(options, x)
        self.outputdir = options.outputdir
        if len(saltresids.validationshards) == 0:
            raise ValueError(
                "optimizer = regtuning needs held-out data: set nshards > 1 and nvalidationshards >= 1"
            )
        if self.regtuningrefit not in ('full', 'sharded'):
            raise ValueError(f"regtuningrefit must be 'full' or 'sharded', not {self.regtuningrefit!r}")
        self.inner = shardedrprop(guess, saltresids, outputdir, options)
        bounds = hyperopt.parsegrid(self.regtuninggrid)
        self.parametrization = hyperopt.regularizationparametrization(
            saltresids.defaultregweights, bounds.keys(), self.tieregularizationcomponents
        )
        hyperclass = hyperopt.gethyperoptimizer(self.regtuningmethod)
        self.hyper = hyperclass(
            bounds,
            maxevals=self.regtuningmaxevals if self.regtuningmaxevals > 0 else None,
            seed=saltresids.regtuningsplitseed,
        )
        self.history = []
        self.solutions = []  # (z vector, X)

    @classmethod
    def add_training_options(cls, parser, config):
        parser = shardedrprop.add_training_options(parser, config)
        cls.configoptionnames |= shardedrprop.configoptionnames
        temp = generateerrortolerantaddmethod(parser)

        def wrapaddingargument(*args, **kwargs):
            cls.configoptionnames.add(args[2])
            return temp(*args, **kwargs)

        successful = wrapaddingargument(config, 'regtuning', 'regtuningmethod', 'regtuning', type=str, default='grid',
                                        help="Hyperoptimizer: 'grid' or 'bo' (default=%(default)s)")
        successful &= wrapaddingargument(config, 'regtuning', 'regtuninggrid', type=str, default='scale:-2,2,5',
                                         help="Dimensions and ranges in log10 multipliers of the configured strengths, "
                                              "e.g. 'scale:-2,2,5; phasewave:-1,1,3'. Dimensions: "
                                              f"{', '.join(hyperopt.__dimensions__)} (default=%(default)s)")
        successful &= wrapaddingargument(config, 'regtuning', 'regtuningmaxevals', type=int, default=0,
                                         help='Maximum number of regularization values to evaluate; 0 for no limit (grid) (default=%(default)s)')
        successful &= wrapaddingargument(config, 'regtuning', 'regtuningvalmetric', type=str, default='nll',
                                         help="Validation metric: 'nll', 'studentt' or 'medianpull' (default=%(default)s)")
        successful &= wrapaddingargument(config, 'regtuning', 'regtuningstudenttdof', type=float, default=4.0,
                                         help='Degrees of freedom of the studentt validation metric (default=%(default)s)')
        successful &= wrapaddingargument(config, 'regtuning', 'regtuningrefit', type=str, default='full',
                                         help="Refit per regularization value: 'full' (flux model and training-SN parameters "
                                              "on all training shards together, error model frozen) or 'sharded' "
                                              "(regtuningepochs sharded epochs) (default=%(default)s)")
        successful &= wrapaddingargument(config, 'regtuning', 'regtuningepochs', type=int, default=3,
                                         help="Sharded epochs per regularization value, with regtuningrefit = sharded (default=%(default)s)")
        successful &= wrapaddingargument(config, 'regtuning', 'regtuningprofileiters', type=int, default=1000,
                                         help='Maximum rprop iterations when profiling the validation SNe before scoring; '
                                              'the fit stops earlier once converged (default=%(default)s)')
        successful &= wrapaddingargument(config, 'regtuning', 'regtuningrescale', type=boolean_string, default='False',
                                         help='Scale the tuned overall strength by training/full data volume before the final retrain (default=%(default)s)')
        successful &= wrapaddingargument(config, 'regtuning', 'tieregularizationcomponents', type=boolean_string, default='True',
                                         help='Keep the configured component ratios (m1regularization, mhostregularization) fixed (default=%(default)s)')
        successful &= wrapaddingargument(config, 'regtuning', 'regtuningfinalretrain', type=boolean_string, default='True',
                                         help='Retrain on all SNe with the tuned regularization (default=%(default)s)')
        if not successful:
            sys.exit(1)
        return parser

    # ----- helpers -----

    def nearestsolution(self, zvec, default):
        if not self.solutions:
            return default
        distances = [np.sum((zvec - v) ** 2) for v, _ in self.solutions]
        return self.solutions[int(np.argmin(distances))][1]

    def evaluate(self, z, Xstart):
        lam = self.parametrization.weights(z)
        log.info(f'Regularization tuning: evaluating {z} -> {lam}')
        if self.regtuningrefit == 'full':
            X = self.inner.refit(Xstart, lam)
        else:
            X = self.inner.shardedfit(Xstart, lam, maxepochs=self.regtuningepochs)
        loss, parts, X = self.saltobj.validationloss(
            X,
            metric=self.regtuningvalmetric,
            studenttdof=self.regtuningstudenttdof,
            profiler=lambda X, shard: self.inner.profilesnparameters(
                X, shard, lam, niter=self.regtuningprofileiters),
        )
        trainloss = self.inner.trainingloss(X, lam)
        log.info(f'Regularization tuning: {z} validation {self.regtuningvalmetric} {loss:.6g}')
        return loss, parts, trainloss, X

    def writeshards(self):
        rows = self.saltobj.shardreport()
        with open(path.join(self.outputdir, 'shards.txt'), 'w') as f:
            f.write('# SNID shard role\n')
            for snid, shard in self.saltobj.shardassignment.items():
                role = 'validation' if shard in self.saltobj.validationshards else 'training'
                f.write(f'{snid} {shard} {role}\n')
        with open(path.join(self.outputdir, 'shards_summary.txt'), 'w') as f:
            f.write(sharding.formatshardreport(rows) + '\n')
        log.info('Shard summary:\n' + sharding.formatshardreport(rows))

    def writehistory(self):
        keys = []
        for row in self.history:
            for k in row:
                if k not in keys:
                    keys.append(k)
        with open(path.join(self.outputdir, 'regtuning_history.csv'), 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in self.history:
                writer.writerow(row)

    def plotcurve(self):
        try:
            import matplotlib
            matplotlib.use('agg')
            import matplotlib.pyplot as plt
        except Exception:
            return
        names = self.parametrization.names
        fig, ax = plt.subplots(figsize=(5, 3.5))
        x = np.array([row[f'z_{names[0]}'] for row in self.history])
        y = np.array([row['valloss'] for row in self.history])
        if len(names) == 1:
            order = np.argsort(x)
            ax.plot(x[order], y[order], 'o-')
        else:
            sc = ax.scatter(x, y, c=[row[f'z_{names[1]}'] for row in self.history])
            fig.colorbar(sc, ax=ax, label=f'log10 {names[1]} multiplier')
        ax.set_xlabel(f'log10 {names[0]} multiplier')
        ax.set_ylabel(f'validation {self.regtuningvalmetric}')
        fig.tight_layout()
        fig.savefig(path.join(self.outputdir, 'regtuning_validationcurve.pdf'))
        plt.close(fig)

    def writeconfig(self, lam):
        """Config lines reproducing the chosen strengths without tuning."""
        lambdas = np.asarray(lam.lambdas)
        terms = list(type(lam).__terms__)
        lines = ['[trainingparams]']
        for term, option in [('dyad', 'regulardyad'), ('phase', 'regulargradientphase'),
                             ('wave', 'regulargradientwave')]:
            lines.append(f'{option} = {lambdas[terms.index(term), 0]:.6g}')
        ncomp = self.saltobj.n_components
        if ncomp > 1:
            lines.append(f'm1regularization = {lambdas[0, 1] / lambdas[0, 0]:.6g}')
        if self.saltobj.host_component:
            lines.append(f'mhostregularization = {lambdas[0, -1] / lambdas[0, 0]:.6g}')
        with open(path.join(self.outputdir, 'regtuning_best.conf'), 'w') as f:
            f.write('\n'.join(lines) + '\n')

    def finalresids(self, lam):
        """A SALTResids over all SNe (one shard, no validation) with strengths ``lam``."""
        from saltshaker.training.saltresids import SALTResids, saltconfiguration

        sp = self.saltobj
        options = copy.copy(self.options)
        options.nshards = 1
        options.nvalidationshards = 0
        config = saltconfiguration(
            sp.parlist, sp.phaseknotloc, sp.waveknotloc, sp.errphaseknotloc, sp.errwaveknotloc
        )
        resids = SALTResids(sp.rawdatadict, sp.kcordict, config, options)
        # Set before any jitted call: the default strengths are compile-time
        # constants of the new object
        resids.defaultregweights = lam
        return resids

    # ----- driver -----

    def optimize(self, initvals):
        self.writeshards()
        lam0 = self.saltobj.defaultregweights
        log.info('Regularization tuning: burn-in at the configured regularization')
        X = self.inner.burnin(initvals, lam0)
        if self.regtuningrefit == 'sharded':
            X = self.inner.shardedfit(X, lam0)

        names = self.parametrization.names
        while not self.hyper.converged():
            z = self.hyper.propose()
            if z is None:
                break
            zvec = self.parametrization.vector(z)
            Xstart = self.nearestsolution(zvec, X)
            try:
                loss, parts, trainloss, Xz = self.evaluate(z, Xstart)
            except Exception:
                log.exception(f'Regularization tuning: evaluation at {z} failed')
                loss, parts, trainloss, Xz = np.inf, {}, np.nan, None
            self.hyper.observe(z, loss, Xz, parts)
            if Xz is not None and np.isfinite(loss):
                self.solutions.append((zvec, Xz))
            row = {f'z_{n}': z[n] for n in names}
            lam = self.parametrization.weights(z)
            for t, term in enumerate(type(lam).__terms__):
                row[f'lambda_{term}'] = float(np.asarray(lam.lambdas)[t, 0])
            row['valloss'] = loss
            row['trainloss'] = trainloss
            row.update({f'val_{k}': v for k, v in parts.items() if k != 'metric'})
            self.history.append(row)
            self.writehistory()

        zbest, lossbest = self.hyper.best()
        lambest = self.parametrization.weights(zbest)
        log.info(f'Regularization tuning: best {zbest} with validation loss {lossbest:.6g}')
        if self.regtuningrescale:
            fraction = self.saltobj.ntrainingpoints / sum(self.saltobj.shardnpoints.values())
            lambest = lambest.scaled(fraction)
            log.info(f'Regularization tuning: rescaled strengths by training fraction {fraction:.3f}')
        else:
            log.info('Regularization tuning: strengths tuned on the training shards are used as is '
                     '(slightly strong for the full sample; see regtuningrescale)')
        self.bestregweights = lambest
        self.writeconfig(lambest)
        self.plotcurve()

        Xbest = self.nearestsolution(self.parametrization.vector(zbest), X)
        if not self.regtuningfinalretrain:
            return Xbest

        log.info('Regularization tuning: retraining on all SNe with the tuned regularization')
        resids = self.finalresids(lambest)
        # With one shard and no validation, shardedrprop.burnin is the
        # existing rprop procedure on all data, including the error-model refit
        final = shardedrprop(np.array(Xbest), resids, self.outputdir, self.options)
        Xfinal = final.burnin(np.array(Xbest), lambest)
        # TrainSALT uses this object for the final definitions and output
        self.finalsaltresids = resids
        return Xfinal
