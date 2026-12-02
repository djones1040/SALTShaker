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

With ``regtuningnfolds = K > 1`` the tuning is K-fold cross-validated: the
validation role rotates over K disjoint sets of shards (see
:func:`saltshaker.util.sharding.validationshardids`). Each fold has its own
SALTResids (sharing the precomputed data), its own burn-in and error model, and
its own warm-start cache; steps 1-2 are run in every fold, and the score of a
regularization value is the validation loss combined over the folds (summed
for ``nll`` / ``studentt``, so every held-out SN counts once; averaged for
``medianpull``). E.g. ``nshards = 5``, ``nvalidationshards = 1``,
``regtuningnfolds = 5`` (or 0, for all folds) is 5-fold cross-validation.
The cost is K times that of a single split.

Select with ``optimizer = regtuning`` and set ``nshards`` / ``nvalidationshards``.
"""

import copy
import csv
import logging
import sys
from os import path
from types import SimpleNamespace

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
        maxfolds = sharding.nfolds(saltresids.nshards, saltresids.nvalidationshards)
        nfolds = maxfolds if self.regtuningnfolds == 0 else self.regtuningnfolds
        if not 1 <= nfolds <= maxfolds:
            raise ValueError(
                f"regtuningnfolds must be between 1 and {maxfolds} (or 0 for all) with "
                f"nshards={saltresids.nshards}, nvalidationshards={saltresids.nvalidationshards}; "
                f"got {self.regtuningnfolds}")
        if nfolds > 1 and saltresids.nshards % saltresids.nvalidationshards:
            log.warning(f'nvalidationshards={saltresids.nvalidationshards} does not divide '
                        f'nshards={saltresids.nshards}: some shards are never held out')
        # Fold ids, starting with the configured one, which uses saltresids itself
        self.foldids = [(saltresids.validationfold + k) % maxfolds for k in range(nfolds)]
        self.guess = guess
        self.folds = None  # built in optimize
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
        successful &= wrapaddingargument(config, 'regtuning', 'regtuningnfolds', type=int, default=1,
                                         help='Number of cross-validation folds: the validation role rotates over this many '
                                              'disjoint sets of nvalidationshards shards, and the validation loss is combined '
                                              'over them; 1 for a single held-out split, 0 for all nshards // nvalidationshards '
                                              'folds (default=%(default)s)')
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

    @staticmethod
    def nearestsolution(fold, zvec):
        """Cached solution of ``fold`` with the nearest strengths, else its burn-in."""
        if not fold.solutions:
            return fold.X
        distances = [np.sum((zvec - v) ** 2) for v, _ in fold.solutions]
        return fold.solutions[int(np.argmin(distances))][1]

    def foldresids(self, fold):
        """A SALTResids with the same shards as ``self.saltobj`` but validation fold ``fold``."""
        from saltshaker.training.saltresids import SALTResids, saltconfiguration

        sp = self.saltobj
        options = copy.copy(self.options)
        options.validationfold = fold
        config = saltconfiguration(
            sp.parlist, sp.phaseknotloc, sp.waveknotloc, sp.errphaseknotloc, sp.errwaveknotloc
        )
        resids = SALTResids(sp.rawdatadict, sp.kcordict, config, options, shareddata=sp)
        resids.defaultregweights = sp.defaultregweights
        assert resids.shardassignment == sp.shardassignment
        return resids

    def buildfolds(self):
        folds = []
        for k in self.foldids:
            if k == self.saltobj.validationfold:
                resids, inner = self.saltobj, self.inner
            else:
                log.info(f'Regularization tuning: building cross-validation fold {k}')
                resids = self.foldresids(k)
                inner = shardedrprop(self.guess, resids, self.outputdir, self.options)
            log.info(f'Regularization tuning: fold {k} holds out shards {resids.validationshards}')
            folds.append(SimpleNamespace(id=k, resids=resids, inner=inner, X=None, solutions=[]))
        return folds

    def evaluatefold(self, fold, z, lam, Xstart):
        if self.regtuningrefit == 'full':
            X = fold.inner.refit(Xstart, lam)
        else:
            X = fold.inner.shardedfit(Xstart, lam, maxepochs=self.regtuningepochs)
        loss, parts, X = fold.resids.validationloss(
            X,
            metric=self.regtuningvalmetric,
            studenttdof=self.regtuningstudenttdof,
            profiler=lambda X, shard: fold.inner.profilesnparameters(
                X, shard, lam, niter=self.regtuningprofileiters),
        )
        trainloss = fold.inner.trainingloss(X, lam)
        if len(self.folds) > 1:
            log.info(f'Regularization tuning: {z} fold {fold.id} validation '
                     f'{self.regtuningvalmetric} {loss:.6g}')
        return loss, parts, trainloss, X

    def combineparts(self, partslist):
        """Combine the validation breakdowns of the folds (see the module docstring)."""
        if len(partslist) == 1:
            return dict(partslist[0])
        combined = {'metric': self.regtuningvalmetric}
        keys = []
        for parts in partslist:
            keys += [k for k in parts if k != 'metric' and k not in keys]
        for k in keys:
            values = [p[k] for p in partslist if k in p]
            if k in ('nsn', 'nphot', 'nspec') or self.regtuningvalmetric != 'medianpull':
                combined[k] = sum(values)
            else:
                values = [v for v in values if np.isfinite(v)]
                combined[k] = float(np.mean(values)) if values else np.nan
        return combined

    def evaluate(self, z, zvec):
        """
        Validation loss of strengths ``z`` combined over the folds.

        Returns (loss, parts, trainloss, X by fold, (validation loss, training loss) by fold).
        """
        lam = self.parametrization.weights(z)
        log.info(f'Regularization tuning: evaluating {z} -> {lam}')
        partslist, Xs, byfold = [], [], []
        for fold in self.folds:
            loss, parts, trainloss, X = self.evaluatefold(
                fold, z, lam, self.nearestsolution(fold, zvec))
            partslist.append(parts)
            Xs.append(X)
            byfold.append((loss, trainloss))
        parts = self.combineparts(partslist)
        loss = parts['total']
        trainloss = float(np.mean([t for _, t in byfold]))
        log.info(f'Regularization tuning: {z} validation {self.regtuningvalmetric} {loss:.6g}'
                 + (f' (combined over {len(self.folds)} folds)' if len(self.folds) > 1 else ''))
        return loss, parts, trainloss, Xs, byfold

    def writeshards(self):
        rows = self.saltobj.shardreport()
        # Fold in which each shard is held out (-1: never)
        heldoutin = {}
        for fold in self.folds:
            for shard in fold.resids.validationshards:
                heldoutin[shard] = fold.id
        with open(path.join(self.outputdir, 'shards.txt'), 'w') as f:
            # role refers to the configured fold (validationfold)
            f.write('# SNID shard role validationfold\n')
            for snid, shard in self.saltobj.shardassignment.items():
                role = 'validation' if shard in self.saltobj.validationshards else 'training'
                f.write(f'{snid} {shard} {role} {heldoutin.get(shard, -1)}\n')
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
        self.folds = self.buildfolds()
        self.writeshards()
        lam0 = self.saltobj.defaultregweights
        for fold in self.folds:
            log.info(f'Regularization tuning: burn-in at the configured regularization'
                     + (f' (fold {fold.id})' if len(self.folds) > 1 else ''))
            X = fold.inner.burnin(initvals, lam0)
            if self.regtuningrefit == 'sharded':
                X = fold.inner.shardedfit(X, lam0)
            fold.X = X

        names = self.parametrization.names
        while not self.hyper.converged():
            z = self.hyper.propose()
            if z is None:
                break
            zvec = self.parametrization.vector(z)
            try:
                loss, parts, trainloss, Xs, byfold = self.evaluate(z, zvec)
            except Exception:
                log.exception(f'Regularization tuning: evaluation at {z} failed')
                loss, parts, trainloss, Xs, byfold = np.inf, {}, np.nan, None, None
            if not np.isfinite(loss):
                Xs = None
            self.hyper.observe(z, loss, None if Xs is None else Xs[0], parts)
            if Xs is not None:
                for fold, Xz in zip(self.folds, Xs):
                    fold.solutions.append((zvec, Xz))
            row = {f'z_{n}': z[n] for n in names}
            lam = self.parametrization.weights(z)
            for t, term in enumerate(type(lam).__terms__):
                row[f'lambda_{term}'] = float(np.asarray(lam.lambdas)[t, 0])
            row['valloss'] = loss
            row['trainloss'] = trainloss
            if len(self.folds) > 1:
                for fold, (vl, tl) in zip(self.folds, byfold or [(np.inf, np.nan)] * len(self.folds)):
                    row[f'valloss_fold{fold.id}'] = vl
                    row[f'trainloss_fold{fold.id}'] = tl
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

        # The configured fold (folds[0]) is self.saltobj
        Xbest = self.nearestsolution(self.folds[0], self.parametrization.vector(zbest))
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
