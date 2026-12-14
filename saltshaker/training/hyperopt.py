"""
Hyperoptimizers for the SALT regularization strengths.

A hyperoptimizer proposes points ``z`` in a low-dimensional space of
log10 multipliers of the configured regularization strengths, is told the
validation loss obtained after the primal fit at each point, and decides
what to try next. It knows nothing about SALT; mapping ``z`` to
:class:`~saltshaker.training.datamodels.SALTregularizationweights` is done by
:class:`regularizationparametrization`.

Classes
-------
regularizationparametrization
    Maps named log10 multipliers to regularization weights.
regularizationhyperoptimizer
    Abstract interface (propose / observe / converged).
gridhyperopt
    Full grid, traversed from strong to weak regularization.
bayesopthyperopt
    Gaussian-process Bayesian optimization with expected improvement.

Functions
---------
parsegrid
    Parse the ``regtuninggrid`` option.
gethyperoptimizer
    Look up a registered hyperoptimizer by name.
"""

from abc import ABC, abstractmethod
from itertools import product
import logging

import numpy as np
from scipy import linalg, stats

log = logging.getLogger(__name__)

__hyperoptimizers__ = dict()

# Names of the tunable dimensions, all in log10 units relative to the
# configured strengths:
#   scale     : every term and component
#   dyad, phase, wave : one regularization term
#   phasewave : phase strength up by z/2, wave strength down by z/2
#   variant   : components other than M0 (M1, ..., host), all terms
__dimensions__ = ("scale", "dyad", "phase", "wave", "phasewave", "variant")


def parsegrid(spec):
    """
    Parse a grid specification.

    ``"scale:-2,2,5"`` or ``"scale:-2,2,5; phasewave:-1,1,3"``: for each
    dimension, lower bound, upper bound (log10 multipliers) and number of steps.

    Returns
    -------
    dict
        name -> (low, high, nsteps), in the order given.
    """
    dims = {}
    for chunk in spec.replace("\n", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            name, rest = chunk.split(":")
            low, high, steps = rest.split(",")
            name = name.strip()
            dims[name] = (float(low), float(high), int(steps))
        except ValueError:
            raise ValueError(
                f"Could not parse regtuninggrid entry '{chunk}'; expected name:low,high,nsteps"
            )
        if name not in __dimensions__:
            raise ValueError(
                f"Unknown regularization dimension '{name}'; options are {__dimensions__}"
            )
        if dims[name][2] < 1 or dims[name][1] < dims[name][0]:
            raise ValueError(f"Invalid range for regularization dimension '{name}'")
    if not dims:
        raise ValueError("Empty regtuninggrid")
    return dims


class regularizationparametrization:
    """
    Map log10 multipliers ``z`` (dict name -> value) onto regularization weights.

    Parameters
    ----------
    baseweights : SALTregularizationweights
        The configured strengths (z = 0).
    names : sequence of str
        Dimensions being tuned.
    tiecomponents : bool
        If True, the per-component ratios stay fixed; the ``variant`` dimension
        is then not allowed.
    """

    def __init__(self, baseweights, names, tiecomponents=True):
        self.baseweights = baseweights
        self.names = tuple(names)
        for name in self.names:
            if name not in __dimensions__:
                raise ValueError(f"Unknown regularization dimension '{name}'")
        if tiecomponents and "variant" in self.names:
            raise ValueError(
                "The 'variant' dimension changes component ratios; set tieregularizationcomponents = False to tune it"
            )

    def offsets(self, z):
        """Additive offsets to log10 lambda, shape (3 terms, ncomponents)."""
        base = np.asarray(self.baseweights.log_lambda)
        offsets = np.zeros(base.shape)
        terms = list(type(self.baseweights).__terms__)
        for name in self.names:
            value = float(z[name])
            if name == "scale":
                offsets += value
            elif name in terms:
                offsets[terms.index(name)] += value
            elif name == "phasewave":
                offsets[terms.index("phase")] += value / 2
                offsets[terms.index("wave")] -= value / 2
            elif name == "variant":
                offsets[:, 1:] += value
        return offsets

    def weights(self, z):
        """SALTregularizationweights at ``z``."""
        from jax import numpy as jnp

        base = np.asarray(self.baseweights.log_lambda)
        return type(self.baseweights)(
            jnp.asarray(base + np.log(10) * self.offsets(z))
        )

    def vector(self, z):
        return np.array([float(z[n]) for n in self.names])

    def fromvector(self, v):
        return {n: float(x) for n, x in zip(self.names, v)}


class regularizationhyperoptimizer(ABC):
    """
    Interface for regularization hyperoptimizers.

    Parameters
    ----------
    bounds : dict
        name -> (low, high, nsteps) as returned by :func:`parsegrid`.
    maxevals : int, optional
        Maximum number of loss evaluations.
    seed : int
        Random seed.
    """

    def __init_subclass__(cls):
        __hyperoptimizers__[cls.__name__] = cls

    def __init__(self, bounds, maxevals=None, seed=0, **kwargs):
        self.bounds = dict(bounds)
        self.names = tuple(self.bounds.keys())
        self.maxevals = maxevals
        self.rng = np.random.default_rng(seed)
        self.history = []  # list of (z, loss, extra)

    @abstractmethod
    def propose(self, history=None):
        """Next point to evaluate (dict name -> log10 multiplier), or None if done."""

    def observe(self, z, loss, X=None, extra=None):
        """Record the validation loss obtained at ``z``."""
        self.history.append((dict(z), float(loss), extra))

    def converged(self, history=None):
        if self.maxevals is not None and len(self.history) >= self.maxevals:
            return True
        return False

    def best(self):
        """(z, loss) with the lowest finite loss seen so far."""
        finite = [h for h in self.history if np.isfinite(h[1])]
        if not finite:
            raise RuntimeError("No finite validation loss has been observed")
        z, loss, _ = min(finite, key=lambda h: h[1])
        return z, loss

    def _vec(self, z):
        return np.array([float(z[n]) for n in self.names])

    def _dict(self, v):
        return {n: float(x) for n, x in zip(self.names, v)}


class gridhyperopt(regularizationhyperoptimizer):
    """
    Exhaustive grid in log10 multipliers.

    Points are visited from strong to weak regularization (descending sum of
    multipliers; ``phasewave`` is a ratio and does not count), so that each
    warm-started primal fit starts from a smoother neighbour.
    """

    def __init__(self, bounds, maxevals=None, seed=0, **kwargs):
        super().__init__(bounds, maxevals, seed)
        axes = [np.linspace(lo, hi, n) for lo, hi, n in self.bounds.values()]
        points = [np.array(p) for p in product(*axes)]
        strength = lambda p: sum(x for n, x in zip(self.names, p) if n != "phasewave")
        self.points = sorted(points, key=lambda p: (-strength(p), tuple(p)))
        self.next = 0

    def propose(self, history=None):
        if self.next >= len(self.points):
            return None
        z = self._dict(self.points[self.next])
        self.next += 1
        return z

    def converged(self, history=None):
        return super().converged() or self.next >= len(self.points)


class bayesopthyperopt(regularizationhyperoptimizer):
    """
    Gaussian-process Bayesian optimization over log10 multipliers.

    A few space-filling initial points (strongest first), then expected
    improvement maximized over random candidates. The GP has a constant mean,
    a squared-exponential kernel with per-dimension length scales and a noise
    term, with hyperparameters fit by maximum marginal likelihood on a small
    grid. Losses are standardized before fitting.
    """

    def __init__(self, bounds, maxevals=20, seed=0, ninitial=None, ncandidates=2000, **kwargs):
        super().__init__(bounds, maxevals if maxevals is not None else 20, seed)
        self.lower = np.array([b[0] for b in self.bounds.values()])
        self.upper = np.array([b[1] for b in self.bounds.values()])
        ndim = len(self.names)
        self.ninitial = ninitial if ninitial is not None else max(3, 2 * ndim + 1)
        self.ncandidates = ncandidates
        self.initial = self._initialdesign(self.ninitial)

    def _initialdesign(self, n):
        ndim = len(self.names)
        # Latin hypercube in the unit cube, then sorted strong -> weak
        u = (np.stack([self.rng.permutation(n) for _ in range(ndim)], axis=1)
             + self.rng.random((n, ndim))) / n
        if n >= 1:
            u[0] = 1.0  # always include the strongest corner
        points = self.lower + u * (self.upper - self.lower)
        strength = lambda p: sum(x for name, x in zip(self.names, p) if name != "phasewave")
        return sorted(points, key=lambda p: -strength(p))

    def _unit(self, v):
        span = np.where(self.upper > self.lower, self.upper - self.lower, 1.0)
        return (np.atleast_2d(v) - self.lower) / span

    @staticmethod
    def _kernel(a, b, lengths):
        d = (a[:, None, :] - b[None, :, :]) / lengths
        return np.exp(-0.5 * (d**2).sum(-1))

    def _fitgp(self, x, y):
        ndim = x.shape[1]
        best = None
        for length in (0.1, 0.2, 0.3, 0.5, 1.0):
            for noise in (1e-6, 1e-3, 1e-2, 1e-1):
                lengths = np.full(ndim, length)
                K = self._kernel(x, x, lengths) + noise * np.eye(len(x))
                try:
                    cho = linalg.cho_factor(K, lower=True)
                except linalg.LinAlgError:
                    continue
                alpha = linalg.cho_solve(cho, y)
                logml = -0.5 * y @ alpha - np.log(np.diag(cho[0])).sum()
                if best is None or logml > best[0]:
                    best = (logml, lengths, noise, cho, alpha)
        return best

    def predict(self, v):
        """GP posterior mean and standard deviation (in loss units) at points ``v``."""
        x, y, ymean, ystd, gp = self._state()
        _, lengths, noise, cho, alpha = gp
        xs = self._unit(v)
        Ks = self._kernel(xs, x, lengths)
        mean = Ks @ alpha
        var = 1.0 - np.einsum("ij,ji->i", Ks, linalg.cho_solve(cho, Ks.T))
        return mean * ystd + ymean, np.sqrt(np.clip(var, 1e-12, None)) * ystd

    def _state(self):
        finite = [h for h in self.history if np.isfinite(h[1])]
        x = self._unit(np.array([self._vec(z) for z, _, _ in finite]))
        y = np.array([loss for _, loss, _ in finite])
        ymean, ystd = y.mean(), y.std() if y.std() > 0 else 1.0
        gp = self._fitgp(x, (y - ymean) / ystd)
        return x, y, ymean, ystd, gp

    def propose(self, history=None):
        n = len(self.history)
        if n < len(self.initial):
            return self._dict(self.initial[n])
        finite = [h for h in self.history if np.isfinite(h[1])]
        if len(finite) < 2:
            return self._dict(self.lower + self.rng.random(len(self.names)) * (self.upper - self.lower))
        candidates = self.lower + self.rng.random((self.ncandidates, len(self.names))) * (self.upper - self.lower)
        mean, std = self.predict(candidates)
        ybest = min(h[1] for h in finite)
        improvement = ybest - mean
        zscore = improvement / std
        ei = improvement * stats.norm.cdf(zscore) + std * stats.norm.pdf(zscore)
        return self._dict(candidates[np.argmax(ei)])


__aliases__ = {"grid": "gridhyperopt", "bo": "bayesopthyperopt"}


def gethyperoptimizer(name):
    """Registered hyperoptimizer class by name (``grid``/``bo`` or the class name)."""
    name = __aliases__.get(name, name)
    try:
        return __hyperoptimizers__[name]
    except KeyError:
        raise ValueError(
            f"Unknown regularization hyperoptimizer '{name}'; options are "
            f"{sorted(__aliases__) + sorted(__hyperoptimizers__)}"
        )
