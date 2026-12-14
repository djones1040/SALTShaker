"""
SALT3 residual calculation and model evaluation.

This module provides the core residual calculation machinery for SALT3
model training, including chi-squared computation, regularization terms,
and parameter handling.

Classes
-------
SALTResids
    Main class for computing model residuals and likelihood.

Named Tuples
------------
saltconfiguration
    Model configuration (parameter list, knot locations).
salttrainingresult
    Container for training results (surfaces, parameters, etc.).
"""

from saltshaker.util.inpynb import in_ipynb

from saltshaker.util.synphot import synphot
from saltshaker.util import batching
from saltshaker.util import sharding
from saltshaker.util.jaxoptions import jaxoptions, sparsejac, wrapjvpmultipleargs
from saltshaker.training import init_templates
from saltshaker.training.datamodels import (
    SALTfitcacheSN,
    modeledtraininglightcurve,
    modeledtrainingspectrum,
    SALTregularizationweights,
)
from saltshaker.training import colorlaw

from saltshaker.training.priors import SALTPriors, __priors__, __nongaussianpriors__
from saltshaker.training.constraints import SALTconstraints
from saltshaker.training.masscorrection import (
    masscorrection, masscorrectionresult, masscorrectionsubspace, populationmassdistribution,
    sampleknotweights, trainedmassbases)

from saltshaker.config.configparsing import *

from sncosmo.models import StretchSource
from sncosmo.constants import HC_ERG_AA, MODEL_BANDFLUX_SPACING
from sncosmo.utils import integration_grid
from sncosmo.salt2utils import SALT2ColorLaw

import scipy.stats as ss
from scipy.optimize import minimize, least_squares
from scipy.stats import norm
from scipy.ndimage import gaussian_filter1d
from scipy.special import factorial
from scipy.interpolate import (
    splprep,
    splev,
    bisplev,
    bisplrep,
    interp1d,
    interp2d,
    RegularGridInterpolator,
    RectBivariateSpline,
)
from saltshaker.util.bsplinebasis import bsplinebasis, tensorbsplinebasis, tensorproductnonzeros
from saltshaker.util.sparseutils import bcoofromnonzeros
from scipy.integrate import trapezoid as trapz
from scipy import linalg
from scipy import sparse as scisparse

import glob
import numpy as np
from numpy.random import standard_normal
from numpy.linalg import slogdet

from astropy.cosmology import Planck15 as cosmo
from multiprocessing import Pool, get_context
from inspect import signature
from functools import partial, reduce
from itertools import starmap

if in_ipynb:
    from tqdm.notebook import tqdm
else:
    from tqdm import tqdm

import matplotlib as mpl

mpl.use("agg")
import pylab as plt

import jax
from jax import numpy as jnp

from jax.scipy import linalg as jaxlinalg
from jax.experimental import sparse
from jax import lax

from collections import namedtuple
from types import SimpleNamespace
from argparse import SUPPRESS
from itertools import combinations_with_replacement

from os import path
import pickle

import time
import sys
import extinction
import copy
import warnings
import logging
import random

log = logging.getLogger(__name__)

from scipy import sparse as scisparse

_B_LAMBDA_EFF = np.array([4302.57])  # B-band-ish wavelength
_V_LAMBDA_EFF = np.array([5428.55])  # V-band-ish wavelength
warnings.simplefilter("ignore", category=FutureWarning)
interactive = sys.stdout.isatty()

saltconfiguration = namedtuple(
    "saltconfiguration",
    ["parlist", "phaseknotloc", "waveknotloc", "errphaseknotloc", "errwaveknotloc",
     "masscorrphasebasis", "masscorrwavebasis", "masscorrsubspace", "masscorrreferences"],
    defaults=(None, None, None, None),
)

salttrainingresult = namedtuple(
    "salttrainingresult",
    [
        "num_lightcurves",
        "num_spectra",
        "num_sne",
        "parlist",
        "params",
        "params_raw",
        "phase",
        "wave",
        "componentnames",
        "componentsurfaces",
        "modelerrsurfaces",
        "dataerrsurfaces",
        "modelcovsurfaces",
        "datacovsurfaces",
        "clpars",
        "clscat",
        "snparams",
        "masscorrection",
    ],
    defaults=(None,),
)


def ensurepositivedefinite(matrix, maxiter=5):
    """
    Ensure a matrix is positive definite by adding to diagonal.

    Iteratively adds small positive values to the diagonal until the
    minimum eigenvalue is positive, making the matrix invertible.

    Parameters
    ----------
    matrix : ndarray
        Square matrix to make positive definite.
    maxiter : int, optional
        Maximum iterations to attempt. Default is 5.

    Returns
    -------
    ndarray
        Positive definite matrix.

    Raises
    ------
    ValueError
        If matrix cannot be made positive definite within maxiter.
    """
    for i in range(maxiter):
        try:
            mineigenval = np.linalg.eigvalsh(matrix)[0]
        except np.linalg.LinAlgError:
            mineigenval = -np.abs(np.diag(matrix).min() * 1e-4)
        if mineigenval > 0:
            return matrix
        else:
            if maxiter == 0:
                raise ValueError("Unable to make matrix positive semidefinite")
        matrix += np.diag(-mineigenval * 4 * np.ones(matrix.shape[0]))
    return matrix


def getgaussianfilterdesignmatrix(shape, smoothing):
    """
    Create a sparse design matrix for Gaussian smoothing.

    Builds a banded sparse matrix that applies Gaussian smoothing when
    multiplied with a vector. Used for smoothing covariance estimates.

    Parameters
    ----------
    shape : int
        Size of the output vector (matrix will be shape x shape).
    smoothing : float
        Standard deviation of Gaussian kernel in array units.

    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse smoothing design matrix.
    """
    windowsize = 10 + shape % 2
    window = gaussian_filter1d(
        1.0 * (np.arange(windowsize) == windowsize // 2), smoothing
    )
    while ~(np.any(window == 0)):
        windowsize = 2 * windowsize + shape % 2
        window = gaussian_filter1d(
            1.0 * (np.arange(windowsize) == windowsize // 2), smoothing
        )
    window = window[window > 0]

    diagonals = []
    offsets = list(range(-(window.size // 2), window.size // 2 + 1))
    for i, offset in enumerate(offsets):
        diagonals += [np.tile(window[i], shape - np.abs(offset))]
    design = scisparse.diags(diagonals, offsets).tocsr()
    for i in range(window.size // 2 + 1):
        design[i, : window.size // 2 + 1] = gaussian_filter1d(
            1.0 * (np.arange(design.shape[0]) == i), 5
        )[: window.size // 2 + 1]
        design[-i - 1, -(window.size // 2 + 1) :] = gaussian_filter1d(
            1.0 * (np.arange(design.shape[0]) == i), 5
        )[: window.size // 2 + 1][::-1]
    return design


class SALTResids:
    """
    Compute residuals and likelihood for SALT3 model fitting.

    This class handles the core computations for SALT3 training: evaluating
    model flux, computing chi-squared residuals against data, applying
    regularization, and computing priors. Uses JAX for GPU acceleration.

    Parameters
    ----------
    datadict : dict
        Dictionary of SALTtrainingSN objects keyed by SNID.
    kcordict : dict
        K-correction dictionary from rdkcor().
    saltconfiguration : saltconfiguration
        Named tuple with parameter list and spline knot locations.
    options : argparse.Namespace
        Training configuration options.

    Attributes
    ----------
    datadict : dict
        Training data dictionary.
    parlist : ndarray
        Array of parameter names.
    phase : ndarray
        Rest-frame phase grid for model evaluation.
    wave : ndarray
        Rest-frame wavelength grid for model evaluation.
    priors : SALTPriors
        Prior probability handler.
    constraints : SALTconstraints
        Parameter constraint handler.
    num_phot : int
        Total number of photometric observations.
    num_spec : int
        Total number of spectroscopic observations.

    Notes
    -----
    The residual vector includes:
    - Photometric residuals (flux - model) / error
    - Spectroscopic residuals (scaled by spec_chi2_scaling)
    - Regularization terms (gradient penalties)
    - Prior terms (Gaussian priors on parameters)
    """

    parameters = [
        "x0",
        "x1",
        "xhost",
        "c",
        "m0",
        "m1",
        "mhost",
        "spcrcl",
        "spcrcl_norm",
        "spcrcl_poly",
        "modelerr",
        "modelcorr",
        "clscat",
        "clscat_0",
        "clscat_poly",
    ]
    configoptionnames = set()

    def __init__(self, datadict, kcordict, saltconfiguration, options, shareddata=None):
        inittime = time.time()

        # ``shareddata``: another SALTResids built from the same raw data with
        # the same shard assignment (e.g. another cross-validation fold); its
        # precomputed per-SN quantities and batches are reused.
        # ===== Basic initialization =====
        # Store input data and configuration
        self.nstep = 0
        # The input (uncached) data, kept so another SALTResids can be built
        # from it, e.g. to retrain on a different shard split
        self.rawdatadict = datadict
        self.datadict = datadict
        self.kcordict = kcordict

        self.nsn = len(self.datadict.keys())

        # Unpack configuration into instance attributes
        for key, value in saltconfiguration._asdict().items():
            self.__dict__[key] = value

        for key, value in options.__dict__.items():
            self.__dict__[key] = options.__dict__[key]

        self.npar = len(self.parlist)
        assert type(self.parlist) == np.ndarray

        # ===== Extract priors and bounds from options =====
        # Options prefixed with 'prior_' define Gaussian priors
        # Options prefixed with 'bound_' define hard bounds on parameters
        self.usePriors = []
        self.priorWidths = []
        self.boundedParams = []
        self.bounds = []

        for opt in self.__dict__.keys():
            if opt.startswith("prior_"):
                self.usePriors += [opt[len("prior_") :]]
                self.priorWidths += [self.__dict__[opt]]
            elif opt.startswith("bound_"):
                self.boundedParams += [opt[len("bound_") :]]
                self.bounds += [tuple([float(x) for x in self.__dict__[opt]])]

        # ===== Validate spectral recalibration parameters =====
        # JAX-compiled code requires consistent number of recal params per spectrum
        specrecalparams = self.parlist[
            (np.array([x.startswith("specrecal") for x in self.parlist]))
        ]
        numrecalparams = [
            (specrecalparams == x).sum() for x in np.unique(specrecalparams)
        ]
        try:
            assert all([numrecalparams[0] == x for x in numrecalparams])
        except:
            raise NotImplementedError(
                "Varying number of spectral recalibration parameters unimplemented in jax-compiled code"
            )
        # Pre-compute parameter index arrays for efficient slicing
        self.set_param_indices()

        # Each SN's interpolation weights on the host-mass knots of the mass correction
        if self.masscorrection_rank:
            if self.host_component:
                raise NotImplementedError("the host-mass correction cannot be combined with host_component")
            if len(self.masscorrection_knots) < 2:
                raise ValueError("the host-mass correction needs at least two masscorrection_knots")
            snids = list(self.datadict)
            logmasses = [self.datadict[sn].hostlogmass for sn in snids]
            logmasserrs = [self.datadict[sn].hostlogmasserr for sn in snids]
            # (mean, spread) of the sample's log masses
            self.masspopulation = populationmassdistribution(logmasses, logmasserrs)
            weights = sampleknotweights(logmasses, logmasserrs, self.masscorrection_knots,
                                        self.masspopulation)
            # Relative to the sample average, so the correction averages to zero over the training
            # sample and the components describe the average SN
            self.meanmassknotweights = weights.mean(axis=0)
            self.massknotweights = dict(zip(snids, weights - self.meanmassknotweights))
            log.info(f"host-mass correction of rank {self.masscorrection_rank}: "
                     f"{sum(np.isfinite(self.datadict[sn].hostlogmass) for sn in snids)} of {len(snids)} SNe have masses")
        else:
            self.massknotweights = None
        if self.masscorrection_trainablebases and not self.masscorrection_rank:
            raise ValueError("masscorrection_trainablebases needs masscorrection_rank > 0")
        if self.imasscorrbasis.size:
            # The phase basis's column norm is the initial M0's, also for bases saved by a training
            self.masscorrconstants = (np.asarray(self.masscorrreferences),
                                      float(np.linalg.norm(self.masscorrphasebasis[:, 0])))
        else:
            self.masscorrconstants = (self.masscorrphasebasis, self.masscorrwavebasis, self.masscorrsubspace)

        # ===== Phase/wavelength grid setup =====
        # Internal grids for model evaluation (higher resolution)
        self.phase = np.linspace(
            self.phaserange[0],
            self.phaserange[1],
            int((self.phaserange[1] - self.phaserange[0]) / self.phaseinterpres) + 1,
            True,
        )
        # Output grids for saved surfaces (can be lower resolution)
        self.phaseout = np.linspace(
            self.phaserange[0],
            self.phaserange[1],
            int((self.phaserange[1] - self.phaserange[0]) / self.phaseoutres) + 1,
            True,
        )
        self.interpMethod = "nearest"

        self.wave = np.linspace(
            self.waverange[0],
            self.waverange[1],
            int((self.waverange[1] - self.waverange[0]) / self.waveinterpres) + 1,
            True,
        )
        self.waveout = np.linspace(
            self.waverange[0],
            self.waverange[1],
            int((self.waverange[1] - self.waverange[0]) / self.waveoutres) + 1,
            True,
        )

        self.neff = 0

        self.m0guess = -19.49  # Approximate SN Ia peak absolute magnitude
        self.extrapolateDecline = 0.015

        # ===== Filter and photometric calibration setup =====
        # Compute standard star magnitudes and flux conversion factors for each filter
        self.stdmag = {}
        self.fluxfactor = {}

        # Check that we've got suitable filters!
        for snid, sn in self.datadict.items():
            if sn.survey not in self.kcordict:
                raise ValueError(
                    f"Could not find corresponding kcor for survey {sn.survey} for SN {snid} "
                )

        for survey in self.kcordict:
            if survey == "default":
                self.stdmag[survey] = {}
                self.bbandoverlap = (
                    self.wave >= self.kcordict["default"]["Bwave"].min()
                ) & (self.wave <= self.kcordict["default"]["Bwave"].max())
                self.bbandpbspl = np.interp(
                    self.wave[self.bbandoverlap],
                    self.kcordict["default"]["Bwave"],
                    self.kcordict["default"]["Btp"],
                )
                self.bbandpbspl *= self.wave[self.bbandoverlap]
                self.bbandpbspl /= (
                    trapz(self.bbandpbspl, self.wave[self.bbandoverlap]) * HC_ERG_AA
                )
                self.stdmag[survey]["B"] = synphot(
                    self.kcordict[survey]["primarywave"],
                    self.kcordict[survey]["AB"],
                    filtwave=self.kcordict["default"]["Bwave"],
                    filttp=self.kcordict[survey]["Btp"],
                    zpoff=0,
                )
                self.stdmag[survey]["V"] = synphot(
                    self.kcordict[survey]["primarywave"],
                    self.kcordict[survey]["AB"],
                    filtwave=self.kcordict["default"]["Vwave"],
                    filttp=self.kcordict[survey]["Vtp"],
                    zpoff=0,
                )
                self.fluxfactor["default"] = {}
                self.fluxfactor[survey]["B"] = 10 ** (
                    0.4 * (self.stdmag[survey]["B"] + 27.5)
                )
                self.fluxfactor[survey]["V"] = 10 ** (
                    0.4 * (self.stdmag[survey]["V"] + 27.5)
                )
                continue

            self.stdmag[survey] = {}
            self.fluxfactor[survey] = {}
            primarywave = self.kcordict[survey]["primarywave"]
            for flt in self.kcordict[survey].keys():
                if (
                    flt == "filtwave"
                    or flt == "primarywave"
                    or flt == "snflux"
                    or flt == "AB"
                    or flt == "BD17"
                    or flt == "Vega"
                ):
                    continue
                if self.kcordict[survey][flt]["magsys"] == "AB":
                    primarykey = "AB"
                elif self.kcordict[survey][flt]["magsys"].upper() == "VEGA":
                    primarykey = "Vega"
                elif self.kcordict[survey][flt]["magsys"] == "BD17":
                    primarykey = "BD17"
                self.stdmag[survey][flt] = (
                    synphot(
                        primarywave,
                        self.kcordict[survey][primarykey],
                        filtwave=self.kcordict[survey][flt]["filtwave"],
                        filttp=self.kcordict[survey][flt]["filttrans"],
                        zpoff=0,
                    )
                    - self.kcordict[survey][flt]["primarymag"]
                )
                self.fluxfactor[survey][flt] = 10 ** (
                    0.4 * (self.stdmag[survey][flt] + 27.5)
                )
                self.kcordict[survey][flt]["minlam"] = np.min(
                    self.kcordict[survey][flt]["filtwave"][
                        self.kcordict[survey][flt]["filttrans"] > 0.01
                    ]
                )
                self.kcordict[survey][flt]["maxlam"] = np.max(
                    self.kcordict[survey][flt]["filtwave"][
                        self.kcordict[survey][flt]["filttrans"] > 0.01
                    ]
                )
        # rest-frame B
        filttrans = self.kcordict["default"]["Btp"]
        filtwave = self.kcordict["default"]["Bwave"]

        pbspl = np.interp(self.wave, filtwave, filttrans, left=0, right=0)

        pbspl *= self.wave
        denom = trapz(pbspl, self.wave)
        pbspl /= denom * HC_ERG_AA
        self.kcordict["default"]["Bpbspl"] = pbspl
        self.kcordict["default"]["dwave"] = self.wave[1] - self.wave[0]

        # rest-frame V
        filttrans = self.kcordict["default"]["Vtp"]
        filtwave = self.kcordict["default"]["Vwave"]

        pbspl = np.interp(self.wave, filtwave, filttrans, left=0, right=0)

        pbspl *= self.wave
        denom = trapz(pbspl, self.wave)
        pbspl /= denom * HC_ERG_AA
        self.kcordict["default"]["Vpbspl"] = pbspl

        # ===== Data counting =====
        # Real data points; zero-padding excluded when datadict already holds
        # cached (padded) SNe, e.g. when a second SALTResids is built from it
        self.num_spec = sum([sharding.nspecpoints(datadict[sn]) for sn in datadict])
        self.num_spectra = sum([datadict[sn].num_spec for sn in datadict])
        self.num_lc = sum([datadict[sn].num_lc for sn in datadict])
        self.num_phot = sum([sharding.nphotpoints(datadict[sn]) for sn in datadict])

        starttime = time.time()

        # ===== B-spline basis function setup for regularization =====
        # Store the lower and upper edges of the phase/wavelength basis functions
        self.phaseBins = (
            self.phaseknotloc[: -(self.bsorder + 1)],
            self.phaseknotloc[(self.bsorder + 1) :],
        )
        self.waveBins = (
            self.waveknotloc[: -(self.bsorder + 1)],
            self.waveknotloc[(self.bsorder + 1) :],
        )

        # Find the iqr of the phase/wavelength basis functions
        self.phaseRegularizationBins = np.linspace(
            self.phase[0], self.phase[-1], self.phaseBins[0].size * 2 + 1, True
        )
        self.waveRegularizationBins = np.linspace(
            self.wave[0], self.wave[-1], self.waveBins[0].size * 2 + 1, True
        )

        self.phaseRegularizationPoints = (
            self.phaseRegularizationBins[1:] + self.phaseRegularizationBins[:-1]
        ) / 2
        self.waveRegularizationPoints = (
            self.waveRegularizationBins[1:] + self.waveRegularizationBins[:-1]
        ) / 2

        self.regularizationscalemin = 40
        # Bin centers are the basis-weighted mean phase / wavelength of each 1D basis function
        phasesplines = bsplinebasis(self.phase, self.phaseknotloc, self.bsorder)
        self.phaseBinCenters = (self.phase @ phasesplines) / phasesplines.sum(axis=0)
        wavesplines = bsplinebasis(self.wave, self.waveknotloc, self.bsorder)
        self.waveBinCenters = (self.wave @ wavesplines) / wavesplines.sum(axis=0)

        # Find the basis functions evaluated at the centers of the basis functions for use in the regularization derivatives;
        # rows run over phase points, then wavelength points
        nregwave = self.waveRegularizationPoints.size
        regularizationDerivs = []
        for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            if self.bsorder == 0:
                values, indices = np.zeros(0), np.zeros((0, 3), dtype=int)
            else:
                values, indices = tensorproductnonzeros(
                    bsplinebasis(self.phaseRegularizationPoints, self.phaseknotloc, self.bsorder, dx),
                    bsplinebasis(self.waveRegularizationPoints, self.waveknotloc, self.bsorder, dy))
            rows = indices[:, 0] * nregwave + indices[:, 1]
            regularizationDerivs.append(bcoofromnonzeros(
                values, np.stack([rows, indices[:, 2]], axis=-1),
                (self.phaseRegularizationPoints.size * nregwave, self.im0.size)))
        (
            self.componentderiv,
            self.dcompdphasederiv,
            self.dcompdwavederiv,
            self.ddcompdwavedphase,
        ) = regularizationDerivs

        # ===== Color law initialization =====
        # Set up wavelength-dependent color law (extinction curve)
        if self.preintegrate_photometric_passband:
            self.wavebasis = self.waveBinCenters
        else:
            self.wavebasis = self.wave

        try:
            assert len(self.n_colorpars) == len(self.colorlaw_function)
            self.ncl = len(self.colorlaw_function)

        except:
            raise ValueError(
                f"Inconsistent number of color law specifications given {self.colorlaw_function} {self.n_colorpars}"
            )
        self.colorlawfunction = [
            colorlaw.getcolorlaw(function)(npars, self.colorwaverange)
            for function, npars in zip(self.colorlaw_function, self.n_colorpars)
        ]

        self.guessScale = np.ones(self.n_components)

        # ===== Regularization weights =====
        # Different components can have different regularization strengths
        self.relativeregularizationweights = jnp.array(
            [1]
            + [self.variantregularization] * (self.n_components - 1)
            + ([self.mhostregularization] if self.host_component else [])
        )

        # Regularization strengths as a traced pytree; see SALTregularizationweights.
        # These defaults reproduce the configured regulardyad / regulargradientphase /
        # regulargradientwave and the fixed component ratios above.
        self.defaultregweights = SALTregularizationweights.fromstrengths(
            self.regulardyad,
            self.regulargradientphase,
            self.regulargradientwave,
            self.relativeregularizationweights,
        )

        # ===== Shard assignment =====
        # Must precede neff and the priors/constraints, which only use training SNe
        self.setupshards()

        if self.regularize:
            self.updateEffectivePoints(self.trainingsnids)

        # ===== Data batching setup =====
        # Group observations by size for efficient JAX vmap operations
        def getphotdatacounts(datadict):
            for snid, sn in datadict.items():
                for flt, lc in sn.photdata.items():
                    yield len(lc)

        def getspecdatacounts(datadict):
            for snid, sn in datadict.items():
                for flt, lc in sn.specdata.items():
                    yield len(lc)

        photdatasizes = list(getphotdatacounts(datadict))
        photpadding, efficiency = batching.optimizepaddingsizes(
            self.photometric_zeropadding_batches, photdatasizes
        )

        log.info(
            f"Separating photometric data into {len(photpadding)} batches, at a space efficiency of {efficiency:.0%}"
        )
        efficiencywarningthreshold = 0.3
        if efficiency < efficiencywarningthreshold:
            log.warning(
                f"Efficiency less than {efficiencywarningthreshold:.0%}, consider increasing batching of data"
            )
        specdatasizes = list(getspecdatacounts(datadict))
        if len(specdatasizes):
            specpadding, efficiency = batching.optimizepaddingsizes(
                self.spectroscopic_zeropadding_batches, specdatasizes
            )
            log.info(
                f"Separating spectroscopic data into {len(specpadding)} batches, at a space efficiency of {efficiency:.0%}"
            )
            if efficiency < efficiencywarningthreshold:
                log.warning(
                    f"Efficiency less than {efficiencywarningthreshold:.0%}, consider increasing batching of data"
                )
        else:
            specpadding = 0
            efficiency = 1
            log.info(f"no spectroscopic data, no batches needed")

        # ===== Cache handling =====
        # Load or compute filter responses and model basis functions for each SN
        log.info("Calculating cached quantities")
        start = time.time()

        cachedbatches = None
        if shareddata is not None and shareddata.shardassignment != self.shardassignment:
            log.info("Shard assignment differs from the shared object's; not reusing its data")
            shareddata = None
        if shareddata is not None:
            log.info("Reusing precomputed quantities and batches of another SALTResids")
            self.datadict = shareddata.datadict
            cachedbatches = (
                shareddata.shardbatchedphotdata,
                shareddata.shardbatchedspecdata,
            )
        elif bool(self.trainingcachefile) and path.exists(self.trainingcachefile):
            log.info(
                f"Loading precomputed quantities from file {self.trainingcachefile}"
            )
            with open(self.trainingcachefile, "rb") as file:
                cachedfile = pickle.load(file)

            self.datadict = cachedfile["datadict"]
            # Batches are only reusable if they were made with the same shard
            # assignment; files written before sharding hold one global batch
            # list, valid for an unsharded run.
            if cachedfile.get("shardassignment", None) == self.shardassignment:
                cachedbatches = (
                    cachedfile["shardbatchedphotdata"],
                    cachedfile["shardbatchedspecdata"],
                )
            elif "shardassignment" not in cachedfile and self.nshards <= 1:
                cachedbatches = (
                    {0: cachedfile["batchedphotdata"]},
                    {0: cachedfile["batchedspecdata"]},
                )
            else:
                log.info(
                    "Shard assignment differs from the cached one; rebatching data"
                )
        else:
            log.info("Precomputing filters")
            iterable = list(self.datadict.items())
            # Shuffle it so that tqdm's estimates are hopefully more accurate
            random.shuffle(iterable)
            if sys.stdout.isatty() or in_ipynb:
                iterable = tqdm(iterable, smoothing=0.1)
            self.datadict = {
                snid: (
                    sn
                    if isinstance(sn, SALTfitcacheSN)
                    else SALTfitcacheSN(
                        sn, self, self.kcordict, photpadding, specpadding
                    )
                )
                for snid, sn in iterable
            }

        self.allphotdata = sum(
            [[x.photdata[lc] for lc in x.photdata] for x in self.datadict.values()],
            [],
        )
        self.allspecdata = sum(
            [[x.specdata[key] for key in x.specdata] for x in self.datadict.values()],
            [],
        )

        # Observations (with their SNID) of each shard, in datadict order.
        # Padded sizes were fixed globally above, so batching each shard
        # separately reproduces the same padded arrays in smaller buckets.
        def shardobservations(attr):
            return {
                shard: [
                    (snid, obs)
                    for snid, sn in self.datadict.items()
                    if self.shardassignment[snid] == shard
                    for obs in getattr(sn, attr).values()
                ]
                for shard in self.shards
            }

        self.shardphotobs = shardobservations("photdata")
        self.shardspecobs = shardobservations("specdata")

        if cachedbatches is None:
            log.info("Batching data")
            cache_to_disk = getattr(self, "cache_batches_to_disk", False)

            def batchshards(observations, prefix):
                return {
                    shard: list(
                        batching.batchdatabysize(
                            [obs for snid, obs in observations[shard]],
                            self.outputdir,
                            prefix=prefix if self.nshards <= 1 else f"{prefix}_shard{shard}",
                            cache_to_disk=cache_to_disk,
                        )
                    )
                    for shard in self.shards
                }

            self.shardbatchedphotdata = batchshards(self.shardphotobs, "phot")
            self.shardbatchedspecdata = batchshards(self.shardspecobs, "spec")


            if self.trainingcachefile:
                log.info(
                    f"Writing precomputed quantities to file {self.trainingcachefile}"
                )
                with open(self.trainingcachefile, "wb") as file:
                    pickle.dump(
                        {
                            "datadict": self.datadict,
                            "shardassignment": self.shardassignment,
                            "shardbatchedphotdata": self.shardbatchedphotdata,
                            "shardbatchedspecdata": self.shardbatchedspecdata,
                            # Global lists kept for readers of the old format
                            "batchedphotdata": sum(
                                (self.shardbatchedphotdata[s] for s in self.shards), []
                            ),
                            "batchedspecdata": sum(
                                (self.shardbatchedspecdata[s] for s in self.shards), []
                            ),
                        },
                        file,
                    )
        else:
            self.shardbatchedphotdata, self.shardbatchedspecdata = cachedbatches

        # SNID of every entry of each batch, in the same order batchdatabysize
        # stacks them (grouped by padded length, insertion order preserved)
        def batchsnids(observations):
            grouped = {}
            for snid, obs in observations:
                grouped.setdefault(len(obs), []).append(snid)
            return [np.array(x) for x in grouped.values()]

        self.shardbatchphotsnids = {
            s: batchsnids(self.shardphotobs[s]) for s in self.shards
        }
        self.shardbatchspecsnids = {
            s: batchsnids(self.shardspecobs[s]) for s in self.shards
        }

        # The unsharded (shard=None) view is the concatenation of every
        # shard's batches; with a single shard it is identical to the
        # pre-sharding global batching.
        self.batchedphotdata = sum(
            (self.shardbatchedphotdata[s] for s in self.shards), []
        )
        self.batchedspecdata = sum(
            (self.shardbatchedspecdata[s] for s in self.shards), []
        )

        # ===== Construct batched residual/likelihood functions =====
        # These wrap the per-observation methods to operate on batched data with vmap
        log.info("Constructing batched methods")
        self.__shardfunctions__ = {}
        functions = self.getshardfunctions(None)
        self.batchedphotresiduals = functions.photresiduals
        self.batchedphotlikelihood = functions.photlikelihood
        self.batchedphotvariances = functions.photvariances
        self.batchedphotfluxes = functions.photfluxes
        self.batchedspecresiduals = functions.specresiduals
        self.batchedspeclikelihood = functions.speclikelihood
        self.batchedspecvariances = functions.specvariances
        self.batchedspecfluxes = functions.specfluxes

        self.priors = SALTPriors(self)
        self.constraints = SALTconstraints(self)

        log.info(
            "Time required to calculate cached quantities {:.1f}s".format(
                time.time() - start
            )
        )

    # ===== Sharding =====

    def setupshards(self):
        """
        Assign SNe to fixed shards and build the index sets that depend on it.

        Sets
        ----
        nshards, shards, trainingshards, validationshards : shard layout
        validationfold : cross-validation fold selecting the validation shards
        shardassignment : dict SNID -> shard
        trainingsnids, validationsnids : frozensets of SNIDs
        shardsnparams : dict shard -> boolean mask over parameters of the
            per-SN parameters (x0, x1.., c.., xhost, spectral recalibration)
            belonging to that shard's SNe
        isnparams : mask of all per-SN parameters
        imodelonly : model-only parameters (iModelParam without per-SN ones)
        shardnpoints : dict shard -> number of data points
        ix1_pop, ic_pop, icoordinates_pop, ixhost_pop : per-SN index arrays
            restricted to training SNe, used for population priors/constraints
        """
        self.nshards = max(int(getattr(self, "nshards", 1) or 1), 1)
        self.nvalidationshards = int(getattr(self, "nvalidationshards", 0) or 0)
        if self.nshards <= 1:
            self.nvalidationshards = 0
        self.regtuningsplitseed = int(getattr(self, "regtuningsplitseed", 0) or 0)
        self.validationfold = int(getattr(self, "validationfold", 0) or 0)
        if self.nvalidationshards == 0:
            self.validationfold = 0
        self.shardstrata = sharding.parsestrata(
            getattr(self, "shardstrata", "survey,specrichness")
        )

        self.shardassignment = sharding.assignshards(
            self.datadict,
            self.nshards,
            self.nvalidationshards,
            seed=self.regtuningsplitseed,
            strata=self.shardstrata,
        )
        self.shards = tuple(range(self.nshards))
        self.validationshards = sharding.validationshardids(
            self.nshards, self.nvalidationshards, self.validationfold
        )
        self.trainingshards = sharding.trainingshardids(
            self.nshards, self.nvalidationshards, self.validationfold
        )
        self.trainingsnids = frozenset(
            snid for snid, s in self.shardassignment.items() if s in self.trainingshards
        )
        self.validationsnids = frozenset(
            snid for snid, s in self.shardassignment.items() if s in self.validationshards
        )
        self.shardnpoints = {
            shard: sum(
                sharding.datavolume(self.datadict[snid])
                for snid, s in self.shardassignment.items()
                if s == shard
            )
            for shard in self.shards
        }
        self.ntrainingpoints = sum(self.shardnpoints[s] for s in self.trainingshards)
        # Unpadded observation counts per shard (from the raw data, before the
        # cached, zero-padded objects replace them)
        self.shardnumphot = {
            shard: sum(sharding.nphotpoints(self.datadict[snid])
                       for snid, s in self.shardassignment.items() if s == shard)
            for shard in self.shards
        }
        self.shardnumspec = {
            shard: sum(sharding.nspecpoints(self.datadict[snid])
                       for snid, s in self.shardassignment.items() if s == shard)
            for shard in self.shards
        }

        # Per-SN parameters of each shard, found by exact parameter name
        nameindices = {}
        for i, name in enumerate(self.parlist):
            nameindices.setdefault(name, []).append(i)

        def snparamindices(snid):
            sn = self.datadict[snid]
            names = (
                [f"x{i}_{snid}" for i in range(self.n_components)]
                + [f"c{i}_{snid}" for i in range(len(self.n_colorpars))]
                + [f"xhost_{snid}"]
            )
            for k in sn.specdata.keys():
                names += [f"specx0_{snid}_{k}", f"specrecal_{snid}_{k}"]
            return sum((nameindices.get(name, []) for name in names), [])

        self.snparamindices = {snid: np.array(snparamindices(snid), dtype=int)
                               for snid in self.datadict}
        self.shardsnparams = {}
        for shard in self.shards:
            mask = np.zeros(self.npar, dtype=bool)
            for snid, s in self.shardassignment.items():
                if s == shard:
                    mask[self.snparamindices[snid]] = True
            self.shardsnparams[shard] = mask
        self.isnparams = reduce(np.logical_or, self.shardsnparams.values())
        self.imodelonly = self.iModelParam & ~self.isnparams

        # Columns of the per-SN index arrays (ix1, ic, icoordinates, ixhost)
        # are in parameter-list order; find the SN of each column by name.
        colsnids = np.array([self.parlist[i][len("x1_"):] for i in self.ix1])
        self.itrainingsncolumns = np.array(
            [snid in self.trainingsnids for snid in colsnids], dtype=bool
        )
        cols = self.itrainingsncolumns
        self.ix1_pop = self.ix1[cols]
        self.ic_pop = self.ic[:, cols]
        self.icoordinates_pop = (
            self.icoordinates[:, cols] if self.icoordinates.size else self.icoordinates
        )
        self.ixhost_pop = self.ixhost[cols] if self.ixhost.size else self.ixhost

        if self.nshards > 1:
            log.info(
                f"Divided {len(self.datadict)} SNe into {self.nshards} shards "
                f"({len(self.validationshards)} validation: {self.validationshards}, "
                f"fold {self.validationfold}) using strata {self.shardstrata}"
            )

    def normalizeshard(self, shard):
        """Canonical, hashable form of a shard selector: None, int or sorted tuple."""
        if shard is None:
            return None
        if isinstance(shard, (int, np.integer)):
            shard = int(shard)
            if shard not in self.shards:
                raise ValueError(f"Unknown shard {shard}")
            return shard
        shard = tuple(sorted(set(int(x) for x in shard)))
        if len(shard) == 1:
            return shard[0]
        if shard == self.shards:
            return None
        for x in shard:
            if x not in self.shards:
                raise ValueError(f"Unknown shard {x}")
        return shard

    def shardlist(self, shard):
        """Shard ids covered by a shard selector."""
        shard = self.normalizeshard(shard)
        if shard is None:
            return self.shards
        if isinstance(shard, int):
            return (shard,)
        return shard

    def shardsnids(self, shard):
        shards = self.shardlist(shard)
        return [snid for snid, s in self.shardassignment.items() if s in shards]

    def shardbatches(self, shard):
        """Batched photometric and spectroscopic data for a shard selector."""
        shards = self.shardlist(shard)
        return (
            sum((self.shardbatchedphotdata[s] for s in shards), []),
            sum((self.shardbatchedspecdata[s] for s in shards), []),
        )

    def shardbatchsnids(self, shard):
        """SNIDs aligned with each entry of :meth:`shardbatches`."""
        shards = self.shardlist(shard)
        return (
            sum((self.shardbatchphotsnids[s] for s in shards), []),
            sum((self.shardbatchspecsnids[s] for s in shards), []),
        )

    def getshardfunctions(self, shard):
        """
        Batched (vmapped) residual / likelihood / variance / flux functions
        over the data of a shard selector, built once per selector.
        """
        shard = self.normalizeshard(shard)
        if shard in self.__shardfunctions__:
            return self.__shardfunctions__[shard]
        photbatches, specbatches = self.shardbatches(shard)
        lc, sp = modeledtraininglightcurve, modeledtrainingspectrum

        functions = SimpleNamespace(
            photresiduals=batching.batchedmodelfunctions(
                lambda *args, **kwargs: lc.modelresidual(*args, **kwargs)["residuals"],
                photbatches, lc, flatten=True,
            ),
            photlikelihood=batching.batchedmodelfunctions(
                lambda *args, **kwargs: lc.modelloglikelihood(*args, **kwargs),
                photbatches, lc, sum=True,
            ),
            photvariances=jax.jit(
                batching.batchedmodelfunctions(lc.modelfluxvariance, photbatches, lc)
            ),
            photfluxes=jax.jit(
                batching.batchedmodelfunctions(lc.modelflux, photbatches, lc)
            ),
            # Per-observation log-likelihoods and (lognorm, whitened residuals),
            # for validation metrics
            photloglikebyobs=jax.jit(
                batching.batchedmodelfunctions(lc.modelloglikelihood, photbatches, lc)
            ),
            photresidualsbyobs=jax.jit(
                batching.batchedmodelfunctions(
                    lambda *args, **kwargs: (
                        lambda r: (r["lognorm"], r["residuals"])
                    )(lc.modelresidual(*args, **kwargs)),
                    photbatches, lc,
                )
            ),
            specresiduals=batching.batchedmodelfunctions(
                lambda *args, **kwargs: sp.modelresidual(*args, **kwargs)["residuals"],
                specbatches, sp, flatten=True,
            ),
            speclikelihood=batching.batchedmodelfunctions(
                lambda *args, **kwargs: sp.modelloglikelihood(*args, **kwargs),
                specbatches, sp, sum=True,
            ),
            specvariances=jax.jit(
                batching.batchedmodelfunctions(sp.modelfluxvariance, specbatches, sp)
            ),
            specfluxes=jax.jit(
                batching.batchedmodelfunctions(sp.modelflux, specbatches, sp)
            ),
            specloglikebyobs=jax.jit(
                batching.batchedmodelfunctions(sp.modelloglikelihood, specbatches, sp)
            ),
            specresidualsbyobs=jax.jit(
                batching.batchedmodelfunctions(
                    lambda *args, **kwargs: (
                        lambda r: (r["lognorm"], r["residuals"])
                    )(sp.modelresidual(*args, **kwargs)),
                    specbatches, sp,
                )
            ),
        )
        self.__shardfunctions__[shard] = functions
        return functions

    def shardreport(self):
        """Per-shard summary rows (see :func:`saltshaker.util.sharding.shardreport`)."""
        neffbyshard = None
        regions = None
        if self.regularize and len(self.shards) > 1:
            neffbyshard = {
                s: self.rawEffectivePoints(self.shardsnids(s)) for s in self.shards
            }
            P, W = np.meshgrid(
                self.phaseRegularizationPoints, self.waveRegularizationPoints, indexing="ij"
            )
            regions = [
                ("UV", W < 3500),
                ("early", P < -10),
                ("late", P > 30),
                ("core", (W >= 3500) & (P >= -10) & (P <= 30)),
            ]
        return sharding.shardreport(
            self.datadict,
            self.shardassignment,
            self.validationshards,
            neffbyshard=neffbyshard,
            neffregions=regions,
        )

    @classmethod
    def add_model_options(cls, parser, config, addargsonly=False):
        """
        Add SALT model training options to an argument parser.

        Configures command-line and config-file options for training parameters,
        regularization, priors, and bounds. Options are registered both for
        parsing and for tracking which options are model-specific.

        Parameters
        ----------
        parser : ConfigWithCommandLineOverrideParser or None
            Argument parser to add options to. If None, creates new parser.
        config : dict
            Configuration dictionary with default values.
        addargsonly : bool, optional
            If True, only register option names without adding to parser.

        Returns
        -------
        ConfigWithCommandLineOverrideParser
            Parser with model options added.
        """
        if parser == None:
            parser = ConfigWithCommandLineOverrideParser(
                usage="", conflict_handler="resolve"
            )
        temp = generateerrortolerantaddmethod(parser)

        def wrapaddingargument(*args, **kwargs):
            if "clargformat" in kwargs:
                name = kwargs["clargformat"].format(key=args[2])
            else:
                name = args[2]
            cls.configoptionnames.add(name)
            if addargsonly:
                return True
            else:
                return temp(*args, **kwargs)

        # input files
        successful = True

        # training params
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "specrecal",
            type=int,
            help="number of parameters defining the spectral recalibration (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "n_processes",
            type=int,
            help="number of processes to use in calculating chi2 (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "estimate_tpk",
            type=boolean_string,
            help="if set, estimate time of max with quick least squares fitting (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "fix_t0",
            type=boolean_string,
            help="if set, don't allow time of max to float (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "regulargradientphase",
            type=float,
            help="Weighting of phase gradient chi^2 regularization during training of model parameters (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "regulargradientwave",
            type=float,
            help="Weighting of wave gradient chi^2 regularization during training of model parameters (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "regulardyad",
            type=float,
            help="Weighting of dyadic chi^2 regularization during training of model parameters (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "variantregularization",
            "m1regularization",
            type=float,
            help="Scales regularization weighting of varying components (all other than M0) relative to M0 weighting (>1 increases smoothing of M1)  (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "waveregularizationreweighting",
            type=float,
            default=0,
            help="Scales wave gradient regularization by a wavelength factor  (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "mhostregularization",
            type=float,
            help="Scales regularization weighting of host component relative to M0 weighting (>1 increases smoothing of M1)  (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "spec_chi2_scaling",
            type=float,
            help="scaling of spectral chi^2 so it doesn't dominate the total chi^2 (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "n_min_specrecal",
            type=int,
            help="Minimum order of spectral recalibration (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "n_max_specrecal",
            type=int,
            help="Maximum order of spectral recalibration (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "specrecalmethod",
            type=str,
            default="polynomial",
            help="basis of the spectral recalibration: polynomial or quadraticspline (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "specrange_wavescale_specrecal",
            type=float,
            help="Wavelength scale (in angstroms) for determining additional orders of spectral recalibration from wavelength range of spectrum (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "n_specrecal_per_lightcurve",
            type=float,
            help="Number of additional spectral recalibration orders per lightcurve (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "regularizationScaleMethod",
            type=str,
            help="Choose how scale for regularization is calculated (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "binspec",
            type=boolean_string,
            help="bin the spectra if set (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "binspecres",
            type=int,
            help="binning resolution (default=%(default)s)",
        )

        # neff parameters
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "wavesmoothingneff",
            type=float,
            help="Smooth effective # of spectral points along wave axis (in units of waveoutres) (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "phasesmoothingneff",
            type=float,
            help="Smooth effective # of spectral points along phase axis (in units of phaseoutres) (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "nefffloor",
            type=float,
            help="Minimum number of effective points (has to be > 0 to prevent divide by zero errors).(default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "trainingparams",
            "neffmax",
            type=float,
            help="Threshold for spectral coverage at which regularization will be turned off (default=%(default)s)",
        )

        # training model parameters
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "waverange",
            type=int,
            nargs=2,
            help="wavelength range over which the model is defined (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "colorwaverange",
            type=int,
            nargs=2,
            help="wavelength range over which the color law is fit to data (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "interpfunc",
            type=str,
            help="function to interpolate between control points in the fitting (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "errbsorder",
            "errinterporder",
            type=int,
            help="for model uncertainty splines/polynomial funcs, order of the function (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "bsorder",
            "interporder",
            type=int,
            help="for model splines/polynomial funcs, order of the function (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "wavesplineres",
            type=float,
            help="number of angstroms between each wavelength spline knot (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "phasesplineres",
            type=float,
            help="number of angstroms between each phase spline knot (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "waveinterpres",
            type=float,
            help="wavelength resolution in angstroms, used for internal interpolation (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "phaseinterpres",
            type=float,
            help="phase resolution in angstroms, used for internal interpolation (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "waveoutres",
            type=float,
            help="wavelength resolution in angstroms of the output file (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "phaseoutres",
            type=float,
            help="phase resolution in angstroms of the output file (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "phaserange",
            type=int,
            nargs=2,
            help="phase range over which model is trained (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "n_components",
            type=int,
            help="number of principal components of the SALT model to fit for (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "host_component",
            type=str,
            help="NOT IMPLEMENTED: if set, fit for a host component.  Must equal 'mass', for now (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "n_colorpars",
            nargs="+",
            type=int,
            help="number of degrees of the phase-independent color law polynomial (default=%(default)s)",
        )

        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "n_errorsurfaces",
            type=int,
            default=2,
            help="number of surfaces used for the error model (default=%(default)s)",
        )

        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "colorlaw_function",
            nargs="+",
            type=str,
            help="color law function, see colorlaw.py (default=%(default)s)",
        )

        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "n_colorscatpars",
            type=int,
            help="number of parameters in the broadband scatter model (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "error_snake_phase_binsize",
            type=float,
            help="number of days over which to compute scaling of error model (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "error_snake_wave_binsize",
            type=float,
            help="number of angstroms over which to compute scaling of error model (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "use_snpca_knots",
            type=boolean_string,
            help="if set, define model on SNPCA knots; legacy option used if splineknotspacingmethod is unset (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "splineknotspacingmethod",
            type=str,
            default="",
            help="spacing of model spline knots: uniform, snpca, or adaptive, which spaces wavelength knots according to the density of the spectra (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "adaptive_waveknots_tuning",
            type=float,
            default=1.0,
            help="for adaptive knots, high values give ~ uniform spacing, low values reduce resolution where spectra are not present (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "masscorrection_rank",
            type=int,
            default=0,
            help="rank of the host-mass-dependent correction to each model component; 0 turns it off (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "masscorrection_knots",
            type=float,
            nargs="+",
            default="8.5,9.5,10.5,11.5",
            help="log10 host stellar masses at which the mass correction is defined (default=%(default)s)",
        )
        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "masscorrection_trainablebases",
            type=boolean_string,
            default=False,
            help="if set, train the mass correction's phase and wavelength bases with the model (default=%(default)s)",
        )

        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "constraint_names",
            "constraints",
            default="",
            nargs="*",
            type=str,
            help="constraints enforced on the model, see constraints.py (default=%(default)s)",
        )

        successful = successful & wrapaddingargument(
            config,
            "modelparams",
            "secondary_constraint_names",
            "secondary_constraints",
            default="",
            nargs="*",
            type=str,
            help="constraints enforced on the model after an initial burn-in, see constraints.py (default=%(default)s)",
        )

        for prior in __priors__:
            successful = successful & wrapaddingargument(
                config,
                "priors",
                prior,
                type=float,
                clargformat="--prior_{key}",
                help=f"prior on {prior}",
                default=SUPPRESS,
            )
        for prior in __nongaussianpriors__:
            successful = successful & wrapaddingargument(
                config,
                "priors",
                prior,
                type=float,
                clargformat="--prior_{key}",
                help=f"prior on {prior}",
                default=SUPPRESS,
            )

        # bounds
        for param in cls.parameters:
            successful = successful & wrapaddingargument(
                config,
                "bounds",
                param,
                type=float,
                nargs=3,
                clargformat="--bound_{key}",
                help="bound on %s" % param,
                default=SUPPRESS,
            )

        if not successful:
            sys.exit(1)
        return parser

    def set_param_indices(self):
        """
        Pre-compute parameter index arrays for efficient slicing.

        Sets up index arrays (im0, im1, ix0, ix1, iCL, etc.) that map parameter
        names to positions in the parameter vector. These enable fast extraction
        of parameter subsets during model evaluation.
        """
        self.m0min = np.min(np.where(self.parlist == "m0")[0])
        self.m0max = np.max(np.where(self.parlist == "m0")[0])

        self.errmin = [
            np.min(np.where(self.parlist == f"modelerr_{i}")[0])
            for i in range(self.n_errorsurfaces)
        ]
        self.errmax = [
            np.max(np.where(self.parlist == f"modelerr_{i}")[0])
            for i in range(self.n_errorsurfaces)
        ]
        if self.host_component:
            self.errmin += [np.min(np.where(self.parlist == "modelerr_host")[0])]
            self.errmax += [np.max(np.where(self.parlist == "modelerr_host")[0])]
        self.errmin = tuple(self.errmin)
        self.errmax = tuple(self.errmax)

        self.corrcombinations = [
            x
            for x in combinations_with_replacement(np.arange(self.n_errorsurfaces), 2)
            if x[0] != x[1]
        ]
        if self.host_component:
            self.corrcombinations += [
                (0, "host")
            ]  # =sum([[(i,j) for j in range(i+1,self.n_components)]for i in range(self.n_components)] ,[])

        self.corrmin = tuple(
            [
                np.min(np.where(self.parlist == "modelcorr_{}{}".format(i, j))[0])
                for i, j in self.corrcombinations
            ]
        )
        self.corrmax = tuple(
            [
                np.max(np.where(self.parlist == "modelcorr_{}{}".format(i, j))[0])
                for i, j in self.corrcombinations
            ]
        )

        self.im0 = np.where(self.parlist == "m0")[0]
        self.im1 = np.where(self.parlist == "m1")[0]
        self.imhost = np.where(self.parlist == "mhost")[0]

        wavemin = []
        for i in range(self.im0.size):
            wavemin += [
                self.waveknotloc[
                    [
                        i % (self.waveknotloc.size - self.bsorder - 1),
                        i % (self.waveknotloc.size - self.bsorder - 1)
                        + self.bsorder
                        + 1,
                    ]
                ][0]
            ]
        self.im0new = np.where(self.parlist == "m0")[0][np.array(wavemin) > 8500]
        self.im1new = np.where(self.parlist == "m1")[0][np.array(wavemin) > 8500]

        self.ix0 = np.array(
            [
                i
                for i, si in enumerate(self.parlist)
                if si.startswith("x0") or si.startswith("specx0")
            ],
            dtype=int,
        )
        self.ix1 = np.array(
            [i for i, si in enumerate(self.parlist) if si.startswith("x1")], dtype=int
        )
        self.ixhost = np.array(
            [i for i, si in enumerate(self.parlist) if si.startswith("xhost")],
            dtype=int,
        )

        self.ic = np.array(
            [
                np.where(np.char.startswith(self.parlist, f"c{i}_"))[0]
                for i in range(len(self.n_colorpars))
            ]
        )
        self.ic0 = np.where(np.char.startswith(self.parlist, "c0_"))[0]
        self.iCL = np.array(
            [
                np.where(self.parlist == f"cl{i}")[0]
                for i in range(len(self.n_colorpars))
            ]
        )

        # Galactic color law has "fake" free parameters so we need to ignore it
        # during error estimation
        iCLNG = np.where(np.array(self.colorlaw_function) != "colorlaw_galactic")[0]
        self.iCLNoGal = np.where(self.parlist == f"cl{iCLNG}")[0]

        self.ispcrcl_norm = np.array(
            [i for i, si in enumerate(self.parlist) if si.startswith("specx0")],
            dtype=int,
        )
        if self.ispcrcl_norm.size == 0:
            self.ispcrcl_norm = np.zeros(self.npar, dtype=bool)
        self.ispcrcl = np.array(
            [i for i, si in enumerate(self.parlist) if si.startswith("spec")], dtype=int
        )  # used to be specrecal
        self.ispcrcl_coeffs = np.array(
            [i for i, si in enumerate(self.parlist) if si.startswith("specrecal")],
            dtype=int,
        )  # used to be specrecal
        if self.ispcrcl.size == 0:
            self.ispcrcl = np.zeros(self.npar, dtype=bool)
        self.imodelerr = np.array(
            [
                i
                for i, si in enumerate(self.parlist)
                if si.startswith("modelerr") or si.startswith("specmodelerr")
            ],
            dtype=int,
        )
        self.imodelerr0 = np.array(
            [i for i, si in enumerate(self.parlist) if si == ("modelerr_0")], dtype=int
        )
        self.imodelerr1 = np.array(
            [i for i, si in enumerate(self.parlist) if si == ("modelerr_1")], dtype=int
        )
        self.imodelerrhost = np.array(
            [i for i, si in enumerate(self.parlist) if si == ("modelerr_host")],
            dtype=int,
        )
        self.imodelcorr = np.array(
            [
                i
                for i, si in enumerate(self.parlist)
                if si.startswith("modelcorr") or si.startswith("specmodelcorr")
            ],
            dtype=int,
        )
        self.imodelcorr01 = np.array(
            [i for i, si in enumerate(self.parlist) if si == ("modelcorr_01")],
            dtype=int,
        )
        self.imodelcorr0host = np.array(
            [i for i, si in enumerate(self.parlist) if si == ("modelcorr_0host")],
            dtype=int,
        )
        self.iclscat = np.where(self.parlist == "clscat")[0]
        self.ispecerror = np.where(np.char.startswith(self.parlist, "specerror"))[0]
        self.icoordinates = np.array(
            [
                np.where(np.char.startswith(self.parlist, f"x{i}"))[0]
                for i in range(1, self.n_components)
            ]
            + list(self.ixhost)
        )
        self.icomponents = [
            np.where(self.parlist == f"m{i}")[0] for i in range(self.n_components)
        ]
        if self.host_component:
            self.icomponents += [self.imhost]
        self.icomponents = np.array(self.icomponents)
        # Shape (n_components, n_knots * n_subspace), with zero width when the correction is off
        self.imasscorr = np.array(
            [np.where(self.parlist == f"masscorr{i}")[0] for i in range(self.n_components)],
            dtype=int,
        )
        # The correction's phase and wavelength bases, when they are trained
        self.imasscorrbasis = np.where(self.parlist == "masscorrbasis")[0]
        self.iclscat_0, self.iclscat_poly = np.array([], dtype="int"), np.array(
            [], dtype="int"
        )
        if len(self.ispcrcl):
            for i, parname in enumerate(np.unique(self.parlist[self.iclscat])):
                self.iclscat_0 = np.append(
                    self.iclscat_0, np.where(self.parlist == parname)[0][-1]
                )
                self.iclscat_poly = np.append(
                    self.iclscat_poly, np.where(self.parlist == parname)[0][:-1]
                )
        if self.usesurverrfloors:
            self.isurverrfloor = np.where(
                np.char.startswith(self.parlist, "surverrfloor")
            )[0]
        else:
            self.isurverrfloor = np.array([], dtype=int)
        self.iModelParam = np.ones(self.npar, dtype=bool)
        self.iModelParam[self.imodelerr] = False
        self.iModelParam[self.imodelcorr] = False
        self.iModelParam[self.iclscat] = False
        self.iModelParam[self.isurverrfloor] = False

    def _resolveregweights(self, regweights):
        return self.defaultregweights if regweights is None else regweights

    def _regularizationresidlist(self, guess, neff, regweights):
        """Weighted regularization residual vectors, one per term (dyad, phase, wave)."""
        return self.regularizationresids(guess, neff, self._resolveregweights(regweights))

    @partial(
        jaxoptions,
        static_argnums=[0, 3, 4, 5, 6],
        static_argnames=[
            "dopriors",
            "dospecresids",
            "shard",
            "suppressregularization",
        ],
        diff_argnum=1,
        jitdefault=True,
    )
    def lsqwrap(
        self,
        guess,
        uncertainties,
        dopriors=True,
        dospecresids=True,
        shard=None,
        suppressregularization=False,
        regweights=None,
        datascale=1.0,
    ):
        """
        Compute residual vector for least-squares optimization.

        Parameters
        ----------
        guess : ndarray
            Current parameter values.
        uncertainties : ndarray
            Cached variances for the same shard (from
            ``calculatecachedvals(..., shard=shard)``).
        dopriors : bool, optional
            Include prior terms in residuals. Default is True.
        dospecresids : bool, optional
            Include spectroscopic residuals. Default is True.
        shard : None, int or tuple of int, optional (static)
            Restrict the data residuals to these shards. None means all data.
            Priors and regularization are data-free and always evaluated in full.
        suppressregularization : bool, optional
            If True, use the suppressed neff for the regularization terms.
        regweights : SALTregularizationweights, optional (traced)
            Regularization strengths; default from the configuration.
        datascale : float, optional (traced)
            Multiplies the data chi^2 (residuals by its square root), e.g. to
            scale one shard's loss to the full training sample.

        Returns
        -------
        ndarray
            Concatenated residual vector.
        """
        functions = self.getshardfunctions(shard)
        residuals = []
        lcuncertainties, specuncertainties = uncertainties
        rootscale = jnp.sqrt(datascale)
        residuals += [
            rootscale
            * functions.photresiduals(guess, lcuncertainties, fixuncertainties=True)
        ]

        if dospecresids:
            residuals += [
                rootscale
                * functions.specresiduals(
                    guess, specuncertainties, fixuncertainties=True
                )
            ]

        if dopriors:
            residuals += [self.priors.priorresids(guess)]
            if self.regularize:
                neff = self.suppressedneff if suppressregularization else self.neff
                residuals += self._regularizationresidlist(guess, neff, regweights)

        return jnp.concatenate(residuals)

    def lsqwrap_sources(
        self, guess, uncertainties, dopriors=True, dospecresids=True, shard=None
    ):
        """
        Get labels identifying the source of each residual element.

        Returns a list of strings indicating which data source (photometry,
        spectroscopy, priors, regularization) each element of the residual
        vector from lsqwrap corresponds to. Useful for diagnosing chi-squared.

        Parameters
        ----------
        guess : ndarray
            Current parameter values (used to determine array shapes).
        uncertainties : tuple
            Cached photometric and spectroscopic uncertainties.
        dopriors : bool, optional
            Include prior residual labels. Default is True.
        dospecresids : bool, optional
            Include spectroscopic residual labels. Default is True.
        shard : None, int or tuple of int, optional
            Shard selector, as in lsqwrap.

        Returns
        -------
        list of str
            Labels for each residual element.
        """
        functions = self.getshardfunctions(shard)
        numresids = lambda func: jax.eval_shape(func, guess).shape[0]

        sources = []
        sources += ["phot"] * numresids(
            lambda x: functions.photresiduals(
                x, uncertainties[0], fixuncertainties=True
            )
        )
        if dospecresids:
            sources += [f"spec"] * numresids(
                lambda x: functions.specresiduals(
                    x, uncertainties[1], fixuncertainties=True
                )
            )

        if dopriors:
            sources += [f"priors"] * numresids(self.priors.priorresids)
            if self.regularize:
                shapes = jax.eval_shape(
                    lambda x: self._regularizationresidlist(x, self.neff, None), guess
                )
                for label, shape in zip(["reg_dyad", "reg_phase", "reg_wave"], shapes):
                    sources += [label] * shape.shape[0]
        return sources

    def getChi2Contributions(self, X, shard=None, regweights=None, **kwargs):
        uncertainties = self.calculatecachedvals(X, target="variances", shard=shard)
        residuals = self.lsqwrap(
            X, uncertainties, shard=shard, regweights=regweights, **kwargs
        )
        sourceskwargs = {
            key: val
            for key, val in kwargs.items()
            if key in ("dopriors", "dospecresids")
        }
        sources = self.lsqwrap_sources(X, uncertainties, shard=shard, **sourceskwargs)
        sources = np.array(sources)
        assert np.isin(
            sources, ["reg_dyad", "reg_phase", "reg_wave", "phot", "spec", "priors"]
        ).all()
        shards = self.shardlist(shard)
        num_phot = sum(self.shardnumphot[s] for s in shards)
        num_spec = sum(self.shardnumspec[s] for s in shards)

        def loop():
            for name, abbrev in [
                ("Photometric", "phot"),
                ("Spectroscopic", "spec"),
                ("Prior", "priors"),
                ("Dyadic Regularization", "reg_dyad"),
                ("Phase Regularization", "reg_phase"),
                ("Wave Regularization", "reg_wave"),
            ]:
                x = residuals[sources == abbrev]
                # Number of data points shouldn't include the padding
                if abbrev == "phot":
                    ndof = num_phot
                elif abbrev == "spec":
                    ndof = num_spec
                else:
                    ndof = x.size
                yield (name, (x**2).sum(), ndof)

        return list(loop())

    @partial(
        jaxoptions,
        static_argnums=[0, 3, 4, 5, 6, 7],
        static_argnames=[
            "fixfluxes",
            "fixuncertainties",
            "dopriors",
            "dospec",
            "shard",
            "usesecondary",
            "doregularization",
        ],
        diff_argnum=1,
        jitdefault=True,
    )
    def constrainedmaxlikefit(self, params, *args, usesecondary=True, **kwargs):
        """
        Compute likelihood with constrained parameter transformation.

        Wrapper around maxlikefit that first transforms unconstrained
        parameters to their constrained values (e.g., enforcing M0=1 at
        peak in B-band). Used during optimization to maintain constraints.

        Parameters
        ----------
        params : ndarray
            Unconstrained parameter values.
        usesecondary : bool, optional
            Apply secondary constraints. Default is True.
        *args, **kwargs
            Passed to maxlikefit.

        Returns
        -------
        float
            Negative log-likelihood of constrained parameters.
        """
        return self.maxlikefit(
            self.constraints.transformtoconstrainedparams(params, usesecondary),
            *args,
            **kwargs,
        )

    @partial(
        jaxoptions,
        static_argnums=[0, 3, 4, 5, 6, 7],
        static_argnames=[
            "fixfluxes",
            "fixuncertainties",
            "dopriors",
            "dospec",
            "shard",
            "doregularization",
        ],
        diff_argnum=1,
        jitdefault=True,
    )
    def maxlikefit(
        self,
        guess,
        cachedresults=None,
        fixuncertainties=False,
        fixfluxes=False,
        dopriors=True,
        dospec=True,
        shard=None,
        regweights=None,
        datascale=1.0,
        doregularization=True,
    ):
        """
        Compute negative log-likelihood for maximum likelihood fitting.

        Computes the full Gaussian log-likelihood including both the
        chi-squared term and the log-determinant normalization term,
        enabling simultaneous fitting of model errors.

        Parameters
        ----------
        guess : ndarray
            Current parameter values.
        cachedresults : tuple or None
            Precomputed flux or variance values (for the same shard).
        fixuncertainties : bool
            If True, use cached uncertainties.
        fixfluxes : bool
            If True, use cached fluxes.
        dopriors : bool
            If True, include prior and regularization terms.
        dospec : bool
            If True, include spectroscopic likelihood.
        shard : None, int or tuple of int (static)
            Restrict the data likelihood to these shards; None means all data.
            Priors and regularization are data-free and evaluated in full.
        regweights : SALTregularizationweights, optional (traced)
            Regularization strengths; default from the configuration.
        datascale : float (traced)
            Multiplies the data log-likelihood.
        doregularization : bool (static)
            If False, leave out regularization even when dopriors is True.

        Returns
        -------
        float
            Log-likelihood.
        """

        if cachedresults is None:
            cachedresults = None, None
        functions = self.getshardfunctions(shard)

        loglike = functions.photlikelihood(
            guess, cachedresults[0], fixuncertainties, fixfluxes
        )

        if dospec:

            loglike += functions.speclikelihood(
                guess, cachedresults[1], fixuncertainties, fixfluxes
            )
        loglike = loglike * datascale

        if dopriors:
            loglike += self.priors.priorloglike(guess)

            if self.regularize and doregularization:
                loglike += sum(
                    [
                        -(resids**2).sum() / 2.0
                        for resids in self._regularizationresidlist(
                            guess, self.neff, regweights
                        )
                    ]
                )
        return loglike

    def calculatecachedvals(self, x, target=None, shard=None):
        """
        Compute cached flux or variance values for the data of a shard.

        Pre-computes model predictions that can be reused during optimization
        when only a subset of parameters are being varied.

        Parameters
        ----------
        x : ndarray
            Current parameter values.
        target : {'fluxes', 'variances'}, optional
            Which quantities to compute.
        shard : None, int or tuple of int, optional
            Shard selector; None means all data.

        Returns
        -------
        list
            [photometric_values, spectroscopic_values] for requested target.
        """
        functions = self.getshardfunctions(shard)
        if target == "fluxes":
            return [functions.photfluxes(x), functions.specfluxes(x)]
        if target == "variances":
            return [functions.photvariances(x), functions.specvariances(x)]

    __validationmetrics__ = ("nll", "studentt", "medianpull")

    def validationloss(
        self, X, shard=None, metric="nll", profiler=None, studenttdof=4.0, dospec=None
    ):
        """
        Predictive score of the model on held-out SNe.

        The model is held fixed; the SN parameters of the scored SNe should
        already be profiled (pass ``profiler`` to do it here, e.g.
        ``shardedrprop.profilesnparameters``).

        Parameters
        ----------
        X : ndarray
            Parameter vector (unconstrained, as used by the optimizers).
        shard : None, int or tuple of int
            Shards to score; default the validation shards.
        metric : {'nll', 'studentt', 'medianpull'}
            ``nll``: Gaussian negative log-likelihood with the current (frozen)
            error model, the same per-observation likelihood as maxlikefit.
            ``studentt``: per-point Student-t replacement of the Gaussian
            kernel on the whitened residuals (same normalization term), dof
            ``studenttdof``; down-weights outliers.
            ``medianpull``: median absolute whitened residual (robust; not
            differentiable).
        profiler : callable(X, shard) -> X, optional
            Fits the scored SNe's parameters with the model fixed.
        dospec : bool, optional
            Include spectra; default ``self.dospec``.

        Returns
        -------
        loss : float
        breakdown : dict
            ``total``, ``phot``, ``spec``, ``survey_<name>`` (each the metric on
            that subset), ``nsn``, ``nphot``, ``nspec``, ``metric``.
        X : ndarray
            The (possibly profiled) parameter vector.
        """
        if metric not in self.__validationmetrics__:
            raise ValueError(
                f"Unknown validation metric {metric}; options are {self.__validationmetrics__}"
            )
        if shard is None:
            shard = self.validationshards
            if len(shard) == 0:
                raise ValueError("No validation shards are defined (nvalidationshards=0)")
        dospec = self.dospec if dospec is None else dospec
        if profiler is not None:
            X = profiler(X, shard)
        X = jnp.asarray(X)
        Xc = self.constraints.transformtoconstrainedparams(X, True)
        functions = self.getshardfunctions(shard)
        photbatches, specbatches = self.shardbatches(shard)
        photsnids, specsnids = self.shardbatchsnids(shard)
        ipadslot = {
            "phot": modeledtraininglightcurve.__slots__.index("ipad"),
            "spec": modeledtrainingspectrum.__slots__.index("ipad"),
        }

        # Per-observation scores (summable metrics) or per-point |pulls|
        parts = [("phot", photbatches, photsnids, functions.photloglikebyobs,
                  functions.photresidualsbyobs)]
        if dospec:
            parts += [("spec", specbatches, specsnids, functions.specloglikebyobs,
                       functions.specresidualsbyobs)]

        records = []  # (part, survey, value or array of |pulls|)
        for part, batches, snids, loglikefun, residfun in parts:
            if len(batches) == 0:
                continue
            if metric == "nll":
                values = [np.asarray(v) for v in loglikefun(Xc)]
                for batchvals, batchsnids in zip(values, snids):
                    for val, snid in zip(batchvals, batchsnids):
                        records.append((part, self.datadict[snid].survey, -float(val)))
            else:
                results = residfun(Xc)
                for (lognorm, resids), batch, batchsnids in zip(results, batches, snids):
                    lognorm, resids = np.asarray(lognorm), np.asarray(resids)
                    ipad = np.asarray(batch[ipadslot[part]]).astype(bool)
                    resids = resids.reshape(ipad.shape)
                    for i, snid in enumerate(batchsnids):
                        r = resids[i][~ipad[i]]
                        survey = self.datadict[snid].survey
                        if metric == "studentt":
                            nu = studenttdof
                            val = -(lognorm[i] - ((nu + 1) / 2 * np.log1p(r**2 / nu)).sum())
                            records.append((part, survey, float(val)))
                        else:
                            records.append((part, survey, np.abs(r)))

        def aggregate(selected):
            if metric == "medianpull":
                pulls = [x for x in selected]
                return float(np.median(np.concatenate(pulls))) if pulls else np.nan
            return float(np.sum(selected)) if len(selected) else 0.0

        breakdown = {"metric": metric}
        breakdown["total"] = aggregate([v for _, _, v in records])
        for part in ("phot", "spec"):
            breakdown[part] = aggregate([v for p, _, v in records if p == part])
        for survey in sorted(set(sv for _, sv, _ in records)):
            breakdown[f"survey_{survey}"] = aggregate(
                [v for _, sv, v in records if sv == survey]
            )
        snids = self.shardsnids(shard)
        breakdown["nsn"] = len(snids)
        breakdown["nphot"] = int(sum(self.shardnumphot[s] for s in self.shardlist(shard)))
        breakdown["nspec"] = int(sum(self.shardnumspec[s] for s in self.shardlist(shard)))
        return breakdown["total"], breakdown, X

    def bestfitsinglebandnormalizationsforSN(self, x, sn):
        """
        Compute optimal flux normalization for each filter of a single SN.

        Analytically solves for the best-fit x0 parameter for each passband
        independently, useful for diagnostics and initialization.

        Parameters
        ----------
        x : ndarray
            Current parameter values.
        sn : str
            Supernova ID.

        Returns
        -------
        dict
            Dictionary mapping filter names to (normalization, variance) tuples.
        """
        sndata = self.datadict[sn]
        for flt in sndata.photdata:
            lcdata = sndata.photdata[flt]
            designmatrix = lcdata.modelflux(x)
            vals = lcdata.fluxcal
            variance = lcdata.fluxcalerr**2 + lcdata.modelfluxvariance(x)

            normvariance = 1 / (designmatrix**2 / variance).sum()
            normalization = (designmatrix * vals / variance).sum() * normvariance
            results[flt] = normalization, normvariance
        return results

    def estimateparametererrorsfromhessian(self, X, hessian=None):
        """Approximate Hessian by jacobian times own transpose to determine uncertainties in flux surfaces"""
        log.info("determining M0/M1 errors by approximated Hessian")

        if hessian is None:
            varyingParams = reduce(
                lambda x, y: x | np.isin(np.arange(self.npar), y),
                [self.icomponents, self.iCLNoGal, self.imhost],
                False,
            )

            logging.debug(
                "Allowing parameters {np.unique(self.parlist[varyingParams])} in calculation of inverse Hessian"
            )
            X = jnp.array(X)
            lsqwrap_partial = lambda x: self.lsqwrap(
                X.at[varyingParams].set(x),
                self.calculatecachedvals(X, target="variances"),
                suppressregularization=True,
                dospecresids=self.dospec,
            )
            jvp = wrapjvpmultipleargs(lsqwrap_partial, [0])
            jac = sparsejac(lsqwrap_partial, jvp, [0], True)(X[varyingParams])
            #         np.save(path.join(self.outputdir,'jac.npy'), jac)

            hessian = (jac.T @ jac).toarray()

            maxval = np.max(np.abs(jnp.nan_to_num(hessian, nan=0, posinf=0, neginf=0)))
            hessian = jnp.nan_to_num(hessian, nan=0, posinf=maxval, neginf=-maxval)

            hessian = ensurepositivedefinite(hessian)
            # Simple preconditioning of the jacobian before attempting to invert

        scales = np.sqrt(np.diag(hessian))
        scales[scales == 0] = 1
        preconditioningelementwise = np.outer(scales, scales)

        sigma = (
            linalg.cho_solve(
                linalg.cho_factor(hessian / preconditioningelementwise),
                np.identity(scales.size),
            )
            / preconditioningelementwise
        )

        sigmafull = np.zeros((self.npar, self.npar))
        sigmafull[np.outer(varyingParams, varyingParams)] = sigma.flatten()
        return sigmafull

    def computeuncertaintiesfromparametererrors(self, X, sigma, smoothingfactor=150):
        """
        Propagate parameter covariance to flux surface uncertainties.

        Uses linear error propagation through the spline basis functions
        to compute the uncertainty on the M0, M1, and Mhost flux surfaces
        at each phase/wavelength point.

        Parameters
        ----------
        X : ndarray
            Best-fit parameter values.
        sigma : ndarray
            Parameter covariance matrix.
        smoothingfactor : float, optional
            Gaussian smoothing width in Angstroms for output uncertainties.
            Default is 150.

        Returns
        -------
        stderrs : list of ndarray
            Standard error surfaces for each component.
        correlations : list of tuple
            (i, j, correlation_surface) for each component pair.
        """
        varyingParams = reduce(
            lambda x, y: x | np.isin(np.arange(self.npar), y),
            [self.icomponents, self.iCLNoGal, self.imhost],
            False,
        )

        # DJ: check for bad errors
        iBad = np.where(np.diag(sigma)[varyingParams] == 0)[0]
        if len(iBad):
            raise RuntimeError("model parameters had zero uncertainty!")
        iOK = np.where(np.diag(sigma)[~varyingParams] == 0)[0]
        if len(iOK):
            ### this shouldn't matter, just setting to random number
            ### so cholesky doesn't complain
            sigma[
                np.where(~varyingParams)[0][iOK], np.where(~varyingParams)[0][iOK]
            ] = 100

        # Turning spline_derivs into a sparse matrix for speed
        logging.info("Computing flux surface uncertainties")
        chunkindex, chunksize = 0, 10
        assert isinstance(self.host_component, bool)
        corrcombinations = [
            x
            for x in combinations_with_replacement(
                np.arange(self.n_components + self.host_component), 2
            )
        ]
        surfaces = {
            x: np.empty((self.phaseout.size, self.waveout.size))
            for x in corrcombinations
        }

        iterable = np.arange(self.waveout.size)[::chunksize]
        if sys.stdout.isatty() or in_ipynb:
            iterable = tqdm(iterable, smoothing=0.1)

        for chunkindex in iterable:

            if self.bsorder == 0:
                spline_derivs = np.zeros(
                    [
                        self.phaseout.size,
                        min(self.waveout.size - chunkindex, chunksize),
                        self.im0.size,
                    ]
                )
            else:
                spline_derivs = tensorbsplinebasis(
                    self.phaseout, self.waveout[chunkindex : chunkindex + chunksize],
                    self.phaseknotloc, self.waveknotloc, self.bsorder)
            spline2d = scisparse.csr_matrix(spline_derivs.reshape(-1, self.im0.size))

            # Smooth things a bit, since this is supposed to be for broadband photometry
            if smoothingfactor > 0:
                smoothingmatrix = getgaussianfilterdesignmatrix(
                    spline2d.shape[0], smoothingfactor / self.waveoutres
                )
                spline2d = smoothingmatrix * spline2d
            mask = np.zeros((self.phaseout.size, self.waveout.size), dtype=bool)
            mask[:, chunkindex : chunkindex + chunksize] = True

            for i, j in corrcombinations:
                # .A1 method just converts the output "matrix" type to an ndarray
                surfaces[(i, j)][mask] = (
                    spline2d.multiply(
                        spline2d @ sigma[self.icomponents[i], :][:, self.icomponents[j]]
                    )
                    .sum(axis=1)
                    .A1
                )

        components = self.SALTModel(X)

        stderrs = [
            np.clip(np.sqrt(surfaces[(i, i)]), 0, np.abs(comp).max() * 2)
            for i, comp in zip(
                range(self.n_components + self.host_component), (components)
            )
        ]
        correlations = [
            (
                i,
                j,
                np.clip(
                    np.nan_to_num(surfaces[(i, j)] / (stderrs[i] * stderrs[j])), -1, 1
                )
                * (stderrs[i] * stderrs[j]),
            )
            for i, j in corrcombinations
            if i != j
        ]

        return stderrs, correlations

    def processoptimizedparametersforoutput(
        self, rescaledparams, rawparams, parametercovariance=None
    ):
        """
        Convert optimized parameters to output model surfaces.

        Transforms the raw spline coefficients into evaluated M0, M1,
        error surfaces, color law, and per-SN parameters suitable for
        output files.

        Parameters
        ----------
        rescaledparams : ndarray
            Parameters after rescaling/transformation.
        rawparams : ndarray
            Raw optimizer parameters.
        parametercovariance : ndarray, optional
            Covariance matrix for uncertainty propagation.

        Returns
        -------
        salttrainingresult
            Named tuple containing model surfaces and metadata.
        """
        X = np.array(rawparams)
        Xfinal = np.array(rescaledparams)
        errmodel = self.ErrModel(
            Xfinal, evaluatePhase=self.phaseout, evaluateWave=self.waveout
        )
        componentnames = ["M" + str(i) for i in range(self.n_components)] + (
            ["Mhost"] if self.host_component else []
        )

        if parametercovariance is None:
            dataerrs, datacovs = None, None
        else:
            dataerrs, datacovs = self.computeuncertaintiesfromparametererrors(
                X, parametercovariance
            )

        covmodel = []
        corrmodel = self.CorrelationModel(
            Xfinal, evaluatePhase=self.phaseout, evaluateWave=self.waveout
        )
        for i, combination in enumerate(self.corrcombinations):

            covmodel += [
                (
                    *combination,
                    corrmodel[i]
                    * errmodel[combination[0]]
                    * errmodel[-1 if combination[1] == "host" else combination[1]],
                )
            ]

        return salttrainingresult(
            num_lightcurves=self.num_lc,
            num_spectra=self.num_spectra,
            num_sne=len(self.datadict),
            parlist=self.parlist,
            params=Xfinal,
            params_raw=rawparams,
            phase=self.phaseout,
            wave=self.waveout,
            componentnames=componentnames,
            componentsurfaces=self.SALTModel(
                Xfinal, evaluatePhase=self.phaseout, evaluateWave=self.waveout
            ),
            modelerrsurfaces=errmodel,
            modelcovsurfaces=covmodel,
            dataerrsurfaces=dataerrs,
            datacovsurfaces=datacovs,
            clpars=Xfinal[self.iCL],
            clscat=self.colorscatter(Xfinal, self.waveout),
            snparams={
                sn: {
                    (
                        name
                        if not ((name == "c0") and (len(self.n_colorpars) == 1))
                        else "c"
                    ): Xfinal[self.parlist == "_".join([name, sn])][0]
                    for name in (
                        [f"x{i}" for i in range(self.n_components)]
                        + ([f"c{i}" for i in range(len(self.n_colorpars))])
                    )
                }
                for sn in self.datadict
            },
            masscorrection=None if self.massknotweights is None else masscorrectionresult(
                knots=np.array(self.masscorrection_knots),
                population=np.array(self.masspopulation),
                **self.masscorrectionbasesforoutput(Xfinal),
                surfaces=self.massknotsurfaces(
                    Xfinal, evaluatePhase=self.phaseout, evaluateWave=self.waveout),
            ),
        )

    def masscorrbasesat(self, x):
        """The host-mass correction's phase basis, wavelength basis and subspace or projector at parameters x."""
        if self.imasscorrbasis.size:
            return trainedmassbases(x[self.imasscorrbasis], *self.masscorrconstants)
        return self.masscorrconstants

    def masscorrectionbasesforoutput(self, x):
        """Bases and subspace of the host-mass correction at parameters x, as masscorrectionresult fields."""
        phasebasis, wavebasis, subspace = (np.asarray(b) for b in self.masscorrbasesat(x))
        if self.imasscorrbasis.size:
            # The orthonormal subspace that the projector keeps
            subspace = masscorrectionsubspace(phasebasis, wavebasis, self.masscorrreferences)
        return dict(phasebasis=phasebasis, wavebasis=wavebasis, subspace=subspace)

    def massknotsurfaces(self, x, evaluatePhase=None, evaluateWave=None):
        """Flux surfaces of the model components at each host-mass knot, shape (n_knots, n_components, n_phase, n_wave)"""
        surfaces = []
        bases = self.masscorrbasesat(x)
        for weights in np.eye(len(self.masscorrection_knots)) - self.meanmassknotweights:
            xknot = np.array(x, dtype=float)
            delta = np.asarray(masscorrection(weights, xknot[self.imasscorr], *bases))
            for i in range(self.n_components):
                xknot[self.icomponents[i]] += delta[i]
            surfaces.append(self.SALTModel(xknot, evaluatePhase, evaluateWave))
        return np.array(surfaces)

    def SALTModel(self, x, evaluatePhase=None, evaluateWave=None):
        """Returns flux surfaces of SALT model"""
        components = []
        for i in range(self.n_components + self.host_component):
            comppars = x[self.icomponents[i]]

            if self.bsorder != 0:
                surface = bisplev(
                    self.phase if evaluatePhase is None else evaluatePhase,
                    self.wave if evaluateWave is None else evaluateWave,
                    (self.phaseknotloc, self.waveknotloc, comppars,
                     self.bsorder, self.bsorder))
            else:
                phase = self.phase if evaluatePhase is None else evaluatePhase
                wave = self.wave if evaluateWave is None else evaluateWave
                n_repeat_phase = int(phase.size / (self.phaseknotloc.size - 1)) + 1
                n_repeat_phase_extra = -1 * (
                    n_repeat_phase * (self.phaseknotloc.size - 1) % phase.size
                )
                if n_repeat_phase_extra == 0:
                    n_repeat_phase_extra = None
                n_repeat_wave = int(wave.size / (self.waveknotloc.size - 1)) + 1
                n_repeat_wave_extra = -1 * (
                    n_repeat_wave * (self.waveknotloc.size - 1) % wave.size
                )
                if n_repeat_wave_extra == 0:
                    n_repeat_wave_extra = None
                surface = np.repeat(
                    np.repeat(
                        comppars.reshape(
                            [self.phaseknotloc.size - 1, self.waveknotloc.size - 1]
                        ),
                        n_repeat_phase,
                        axis=0,
                    ),
                    n_repeat_wave,
                    axis=1,
                )[:n_repeat_phase_extra, :n_repeat_wave_extra]
            components += [surface]

        return np.array(components)

    def SALTModelDeriv(self, x, dx, dy, evaluatePhase=None, evaluateWave=None):
        """Returns derivatives of flux surfaces of SALT model"""
        m0pars = x[self.m0min : self.m0max + 1]

        m0 = bisplev(
            self.phase if evaluatePhase is None else evaluatePhase,
            self.wave if evaluateWave is None else evaluateWave,
            (self.phaseknotloc, self.waveknotloc, m0pars, self.bsorder, self.bsorder),
            dx=dx,
            dy=dy,
        )

        if self.n_components >= 2 and self.n_components <= 3:
            m1pars = x[self.im1]
            m1 = bisplev(
                self.phase if evaluatePhase is None else evaluatePhase,
                self.wave if evaluateWave is None else evaluateWave,
                (self.phaseknotloc, self.waveknotloc, m1pars, self.bsorder, self.bsorder),
                dx=dx, dy=dy)
            if self.n_components == 2 and not self.host_component:
                components = (m0, m1)
            elif self.host_component:
                mhostpars = x[self.imhost]
                mhost = bisplev(
                    self.phase if evaluatePhase is None else evaluatePhase,
                    self.wave if evaluateWave is None else evaluateWave,
                    (self.phaseknotloc, self.waveknotloc, mhostpars,
                     self.bsorder, self.bsorder),
                    dx=dx, dy=dy)
                components = (m0, m1, mhost)
        elif self.n_components == 1:
            components = (m0,)
        else:
            raise RuntimeError("A maximum of three principal components is allowed")

        return components

    def CorrelationModel(self, x, evaluatePhase=None, evaluateWave=None):
        """Returns correlation between SALT model components as a function of phase and wavelength"""
        components = []
        phase = self.phase if evaluatePhase is None else evaluatePhase
        wave = self.wave if evaluateWave is None else evaluateWave
        for min, max in zip(self.corrmin, self.corrmax):
            errpars = x[min : max + 1]
            if self.errbsorder == 0:
                binphasecenter = (
                    (self.errphaseknotloc)[1:] + (self.errphaseknotloc)[:-1]
                ) / 2
                binwavecenter = (
                    (self.errwaveknotloc)[1:] + (self.errwaveknotloc)[:-1]
                ) / 2
                interp = RegularGridInterpolator(
                    (binphasecenter, binwavecenter),
                    errpars.reshape(binphasecenter.size, binwavecenter.size),
                    "nearest",
                    False,
                    0,
                )
                gridwave, gridphase = np.meshgrid(wave, phase)
                clipinterp = lambda x, y: interp(
                    (np.clip(x, binphasecenter.min(), binphasecenter.max()),
                     np.clip(y, binwavecenter.min(), binwavecenter.max())))
                result = clipinterp(gridphase.flatten(), gridwave.flatten()).reshape(
                    (phase.size, wave.size))
                components += [result]
            else:
                components += [
                    bisplev(phase, wave,
                            (self.errphaseknotloc, self.errwaveknotloc, errpars,
                             self.errbsorder, self.errbsorder))]
        return components

    def colorscatter(self, x, wave):
        """
        Compute wavelength-dependent intrinsic color scatter.

        Evaluates the polynomial model for additional color-dependent
        scatter beyond what the color law captures.

        Parameters
        ----------
        x : ndarray
            Current parameter values.
        wave : ndarray
            Wavelength array in Angstroms.

        Returns
        -------
        ndarray
            Color scatter amplitude at each wavelength.
        """
        clscatpars = x[self.parlist == "clscat"]
        pow = clscatpars.size - 1 - np.arange(clscatpars.size)
        coeffs = clscatpars / factorial(pow)
        clscat = jnp.exp(jnp.polyval(coeffs, (wave - 5500) / 1000))
        return clscat

    def ErrModel(self, x, evaluatePhase=None, evaluateWave=None):
        """Returns modeled variance of SALT model components as a function of phase and wavelength"""
        x = np.array(x)
        phase = self.phase if evaluatePhase is None else evaluatePhase
        wave = self.wave if evaluateWave is None else evaluateWave
        components = []
        for min, max in zip(self.errmin, self.errmax):
            errpars = x[min : max + 1]
            if self.errbsorder == 0:
                binphasecenter = (
                    (self.errphaseknotloc)[1:] + (self.errphaseknotloc)[:-1]
                ) / 2
                binwavecenter = (
                    (self.errwaveknotloc)[1:] + (self.errwaveknotloc)[:-1]
                ) / 2

                interp = RegularGridInterpolator(
                    (binphasecenter, binwavecenter),
                    errpars.reshape(binphasecenter.size, binwavecenter.size),
                    "nearest",
                    False,
                    0,
                )
                clipinterp = lambda x, y: interp(
                    (np.clip(x, binphasecenter.min(), binphasecenter.max()),
                     np.clip(y, binwavecenter.min(), binwavecenter.max())))
                gridwave, gridphase = np.meshgrid(wave, phase)
                result = clipinterp(gridphase.flatten(), gridwave.flatten()).reshape(
                    (phase.size, wave.size))
                components += [result]
            else:
                components += [
                    bisplev(phase, wave,
                            (self.errphaseknotloc, self.errwaveknotloc, errpars,
                             self.errbsorder, self.errbsorder))]
        if self.n_components > self.n_errorsurfaces:
            components += (self.n_components - self.n_errorsurfaces) * [
                np.zeros((phase.size, wave.size))
            ]
        return components

    def rawEffectivePoints(self, snids=None):
        """
        Smoothed "effective number of points" from the spectra of the given SNe,
        on the (phase, wave) regularization grid, before the neffmax/nefffloor
        treatment.

        Parameters
        ----------
        snids : iterable of str, optional
            SNe whose spectra contribute; default all SNe.
        """
        neffRaw = np.zeros(
            (self.phaseRegularizationPoints.size, self.waveRegularizationPoints.size)
        )
        # Iterate in datadict order so the accumulation is deterministic
        # Uses the raw (unpadded) spectra; datadict holds padded copies after __init__
        rawdata = self.rawdatadict
        if snids is None:
            snids = list(rawdata.keys())
        else:
            wanted = set(snids)
            snids = [x for x in rawdata.keys() if x in wanted]
        for snid in snids:
            sn = rawdata[snid]
            for k, spectrum in sn.specdata.items():
                restWave = spectrum.wavelength / (1 + sn.zHelio)
                phase = spectrum.phase

                if phase < self.phaseRegularizationBins[0]:
                    phaseIndex = 0
                elif phase > self.phaseRegularizationBins[-1]:
                    phaseIndex = -1
                else:
                    phaseIndex = np.where(
                        (phase >= self.phaseRegularizationBins[:-1])
                        & (phase < self.phaseRegularizationBins[1:])
                    )[0][0]
                # Weight each spectroscopic point's contribution relative to total flux

                neffRaw[phaseIndex, :] += ss.binned_statistic(
                    restWave,
                    spectrum.flux / spectrum.flux.max() / len(spectrum),
                    bins=self.waveRegularizationBins,
                    statistic="sum",
                ).statistic

        neffRaw = gaussian_filter1d(neffRaw, self.phasesmoothingneff, 0)
        neffRaw = gaussian_filter1d(neffRaw, self.wavesmoothingneff, 1)
        return neffRaw

    def updateEffectivePoints(self, snids=None):
        """
        Updates the "effective number of points" constraining a given bin in
        phase/wavelength space.

        Only the spectra of ``snids`` count (default: all SNe). With held-out
        validation SNe this must be the training SNe, otherwise regularization
        switches off exactly where validation spectra sit, and the validation
        loss rewards weak regularization.

        Must be called before the first jitted evaluation: ``neff`` is a
        compile-time constant of the jitted residual functions.
        """
        self.neffRaw = self.rawEffectivePoints(snids)

        self.neff = self.neffRaw.copy()
        self.neff[self.neff > self.neffmax] = np.inf

        if not np.any(np.isinf(self.neff)):
            log.warning(
                "Regularization is being applied to the entire phase/wavelength space: consider lowering neffmax (currently {:.2e})".format(
                    self.neffmax
                )
            )

        self.neff = np.clip(self.neff, self.nefffloor, None).flatten()
        self.suppressedneff = np.select(
            [self.neff >= self.neffmax, self.neff < self.neffmax],
            [np.tile(10, self.neff.shape), np.tile(10, self.neff.shape)],
        )  # [self.neff,np.tile(10,self.neff.shape)])

    def plotEffectivePoints(self, phases=None, output=None):
        """
        Plot the effective number of data points constraining each grid cell.

        Visualizes the neff array used for regularization weighting,
        either as a 2D heatmap or as 1D slices at specific phases.

        Parameters
        ----------
        phases : array-like, optional
            If provided, plot neff vs wavelength at these specific phases.
            If None, plot full 2D heatmap.
        output : str, optional
            If provided, save figure to this path instead of displaying.
        """
        import matplotlib.pyplot as plt

        if phases is None:
            plt.imshow(self.neffRaw, cmap="Greys", aspect="auto")
            xticks = np.linspace(0, self.waveRegularizationPoints.size, 8, False)
            plt.xticks(
                xticks,
                [
                    "{:.0f}".format(self.waveRegularizationPoints[int(x)])
                    for x in xticks
                ],
            )
            plt.xlabel("$\lambda$ / Angstrom")
            yticks = np.linspace(0, self.phaseRegularizationPoints.size, 8, False)
            plt.yticks(
                yticks,
                [
                    "{:.0f}".format(self.phaseRegularizationPoints[int(x)])
                    for x in yticks
                ],
            )
            plt.ylabel("Phase / days")
        else:
            inds = np.searchsorted(self.phaseRegularizationPoints, phases)

            for i in inds:
                plt.plot(
                    self.waveRegularizationPoints[:],
                    self.neffRaw[i, :],
                    label="{:.1f} days".format(self.phaseRegularizationPoints[i]),
                )
            plt.ylabel("$N_eff$")
            plt.xlabel("$\lambda (\AA)$")
            plt.xlim(
                self.waveRegularizationPoints.min(), self.waveRegularizationPoints.max()
            )
            plt.legend()

        if output is None:
            plt.show()
        else:
            plt.savefig(output, dpi=288)
        plt.clf()

<<<<<<< HEAD
    # ===== Regularization =====
    # The unweighted* functions return arrays of shape (n grid points, n components)
    # that include the bin-count normalization and neff weighting but no
    # regularization strength; regularizationresids applies sqrt(lambda).
=======
    def regularizedsurfaces(self, x):
        """
        Coefficients of the components, then of the host-mass correction at each knot.

        The gradient regularizations apply to all of them, relative to the components'
        fluxes, so the correction is smooth where data are sparse.
        """
        surfaces = [x[self.icomponents]]
        if self.imasscorr.size:
            bases = self.masscorrbasesat(x)
            for weights in np.eye(len(self.masscorrection_knots)) - self.meanmassknotweights:
                surfaces.append(masscorrection(weights, x[self.imasscorr], *bases))
        return surfaces

    def dyadicRegularization(self, x, neff):
        """
        Compute dyadic (cross-derivative) regularization penalty.
>>>>>>> upstream/main

    def _regularizationdenominator(self, fluxes):
        if self.regularizationScaleMethod == "clippedflux":
            return jnp.clip(jnp.abs(fluxes), 0.004, None)
        elif self.regularizationScaleMethod == "fixed":
            return 1
        else:
            raise ValueError(
                "Unknown regularization scale method %s"
                % self.regularizationScaleMethod
            )

    @property
    def _regularizationbincount(self):
        return (self.waveBins[0].size - 1) * (self.phaseBins[0].size - 1)

    def unweighteddyadicregularization(self, x, neff):
        """
        Dyadic (cross-derivative) regularization without its strength.

        Penalizes non-separability in the model surface, i.e., departures
        from flux(phase, wave) = g(phase) * h(wave).
        """
        coeffs = x[self.icomponents]

        fluxes = self.componentderiv @ coeffs.T
        dfluxdwave = self.dcompdwavederiv @ coeffs.T
        dfluxdphase = self.dcompdphasederiv @ coeffs.T
        d2fluxdphasedwave = self.ddcompdwavedphase @ coeffs.T
        denominator = self._regularizationdenominator(fluxes)
        # 0 if model is locally separable in phase and wavelength i.e. flux=g(phase)* h(wavelength) for arbitrary functions g and h
        numerator = (
            dfluxdphase * dfluxdwave - d2fluxdphasedwave * fluxes
        ) / denominator**2
        # Normalization: divided by total number of bins so regularization weights don't have to change with different bin sizes
        return numerator / neff[:, np.newaxis] / self._regularizationbincount

    def unweightedphasegradientregularization(self, x, neff):
        """Phase-gradient regularization without its strength."""
        coeffs = x[self.icomponents]
        fluxes = self.componentderiv @ coeffs.T
<<<<<<< HEAD
        denominator = self._regularizationdenominator(fluxes)
        dfluxdphase = self.dcompdphasederiv @ coeffs.T
        return (
            dfluxdphase / denominator / neff[:, np.newaxis]
        ) / jnp.sqrt(self._regularizationbincount)
=======
        if self.regularizationScaleMethod == "clippedflux":
            denominator = jnp.clip(jnp.abs(fluxes), 0.004, None)
        elif self.regularizationScaleMethod == "fixed":
            denominator = 1
        else:
            raise ValueError(
                "Unknown regularization scale method %s"
                % self.regularizationScaleMethod
            )

        normalization = jnp.sqrt(
            self.regulargradientphase
            * self.relativeregularizationweights
            / ((self.waveBins[0].size - 1) * (self.phaseBins[0].size - 1))
        )
        return jnp.concatenate([
            (
                normalization[np.newaxis, :]
                * ((self.dcompdphasederiv @ surface.T) / denominator / neff[:, np.newaxis])
            ).flatten()
            for surface in self.regularizedsurfaces(x)
        ])

    def waveGradientRegularization(self, x, neff):
        """
        Compute wavelength gradient regularization penalty.

        Penalizes rapid variations in the model surface along the wavelength
        axis, weighted by the effective number of observations.

        Parameters
        ----------
        x : ndarray
            Current parameter values.
        neff : ndarray
            Effective number of observations at each grid point.
>>>>>>> upstream/main

    def unweightedwavegradientregularization(self, x, neff):
        """Wavelength-gradient regularization without its strength."""
        coeffs = x[self.icomponents]
        fluxes = self.componentderiv @ coeffs.T
<<<<<<< HEAD
        denominator = self._regularizationdenominator(fluxes)
        dfluxdwave = self.dcompdwavederiv @ coeffs.T
        ncomponents = len(self.icomponents)
        dfluxdwave = (
            dfluxdwave.reshape(
                self.phaseRegularizationPoints.size,
                self.waveRegularizationPoints.size,
                ncomponents,
            )
            * (
                (self.waveRegularizationPoints / self.waveRegularizationPoints.max())
                ** self.waveregularizationreweighting
            )[np.newaxis, :, np.newaxis]
        ).reshape(
            self.phaseRegularizationPoints.size * self.waveRegularizationPoints.size,
            ncomponents,
        )
        return (dfluxdwave / denominator / neff[:, np.newaxis]) / jnp.sqrt(
            self._regularizationbincount
        )

    __regularizationterms__ = (
        ("dyad", "unweighteddyadicregularization"),
        ("phase", "unweightedphasegradientregularization"),
        ("wave", "unweightedwavegradientregularization"),
    )

    def regularizationresids(self, x, neff, regweights=None):
        """
        Weighted regularization residuals.

        Parameters
        ----------
        x : ndarray
            Parameter vector.
        neff : ndarray
            Effective number of points per regularization grid point.
        regweights : SALTregularizationweights, optional
            Strengths; default from the configuration.

        Returns
        -------
        list of ndarray
            One flattened residual vector per term (dyad, phase, wave).
        """
        regweights = self._resolveregweights(regweights)
        result = []
        for term, funcname in self.__regularizationterms__:
            unweighted = getattr(self, funcname)(x, neff)
            weight = jnp.sqrt(regweights.term(term))
            result += [(weight[np.newaxis, :] * unweighted).flatten()]
        return result

    def dyadicRegularization(self, x, neff, regweights=None):
        """Weighted dyadic regularization residuals."""
        regweights = self._resolveregweights(regweights)
        return (
            jnp.sqrt(regweights.term("dyad"))[np.newaxis, :]
            * self.unweighteddyadicregularization(x, neff)
        ).flatten()

    def phaseGradientRegularization(self, x, neff, regweights=None):
        """Weighted phase gradient regularization residuals."""
        regweights = self._resolveregweights(regweights)
        return (
            jnp.sqrt(regweights.term("phase"))[np.newaxis, :]
            * self.unweightedphasegradientregularization(x, neff)
        ).flatten()

    def waveGradientRegularization(self, x, neff, regweights=None):
        """Weighted wavelength gradient regularization residuals."""
        regweights = self._resolveregweights(regweights)
        return (
            jnp.sqrt(regweights.term("wave"))[np.newaxis, :]
            * self.unweightedwavegradientregularization(x, neff)
        ).flatten()
=======
        if self.regularizationScaleMethod == "clippedflux":
            denominator = jnp.clip(jnp.abs(fluxes), 0.004, None)
        elif self.regularizationScaleMethod == "fixed":
            denominator = 1
        else:
            raise ValueError(
                "Unknown regularization scale method %s"
                % self.regularizationScaleMethod
            )
        normalization = jnp.sqrt(
            self.regulargradientwave
            * self.relativeregularizationweights
            / ((self.waveBins[0].size - 1) * (self.phaseBins[0].size - 1))
        )

        def residuals(surface):
            dfluxdwave = (
                (self.dcompdwavederiv @ surface.T).reshape(
                    self.phaseRegularizationPoints.size,
                    self.waveRegularizationPoints.size,
                    2,
                )
                * (
                    (self.waveRegularizationPoints / self.waveRegularizationPoints.max())
                    ** self.waveregularizationreweighting
                )[np.newaxis, :, np.newaxis]
            ).reshape(
                self.phaseRegularizationPoints.size * self.waveRegularizationPoints.size, 2
            )
            return (
                normalization[np.newaxis, :]
                * (dfluxdwave / denominator / neff[:, np.newaxis])
            ).flatten()

        return jnp.concatenate([residuals(surface) for surface in self.regularizedsurfaces(x)])
>>>>>>> upstream/main


def fourierRegularization(self, x, neff):
    coeffs = x[self.icomponents]

    # Get fluxes at regularization points
    fluxes = self.componentderiv @ coeffs.T

    # Reshape into 2D surfaces (phase × wavelength)
    surfaces = fluxes.reshape(
        self.phaseRegularizationPoints.size,
        self.waveRegularizationPoints.size,
        len(self.icomponents),
    )

    regularization = []
    for i, surface in enumerate(surfaces):
        # Create wavelength-dependent smoothness profile
        # Higher values = less smoothing (more features allowed)
        wave_centers = self.waveRegularizationPoints

        # Define where you want more/less smoothing
        # Creates a bell-shaped profile with more features allowed in optical region
        # Define where you want more/less smoothing
        # Creates a bell-shaped profile in log wavelength space
        optical_center = 4000  # Angstroms - center in optical blue region
        log_width = 0.4  # Width in log space (natural logarithm)

        # Calculate profile using log-wavelength distance
        # This creates a symmetric bell curve in log space
        smoothness_profile = jnp.exp(
            -0.5 * (jnp.log(wave_centers / optical_center) / log_width) ** 2
        )

        # Min value of 0.1 means UV/IR still allowed some features, just fewer
        smoothness_profile = 0.1 + 0.9 * smoothness_profile
        # Compute 2D FFT of the surface
        fft_surface = jnp.fft.fft2(surface)

        # Create frequency grids
        kp = jnp.fft.fftfreq(surface.shape[0])  # phase frequencies
        kw = jnp.fft.fftfreq(surface.shape[1])  # wavelength frequencies
        kp_grid, kw_grid = jnp.meshgrid(kp, kw, indexing="ij")

        # Calculate frequency magnitude
        freq_magnitude = jnp.sqrt(kp_grid**2 + kw_grid**2)

        # Apply wavelength-dependent penalty
        # First, create a penalty template based on frequency
        base_penalty = freq_magnitude**2

        # Apply wavelength-dependent scaling to each frequency component
        # This requires incorporating the spatial information into the frequency domain
        # We use a wavelet-like approach by creating multiple scaled versions of the penalty
        penalty = jnp.zeros_like(base_penalty)

        # For each wavelength region, apply appropriate frequency penalties
        for j in range(surface.shape[1]):
            # Create wavelength-specific mask in spatial domain
            wave_mask = jnp.zeros(surface.shape[1])
            wave_mask = wave_mask.at[j].set(1.0)

            # Transform to frequency domain
            wave_mask_freq = jnp.fft.fft(wave_mask)

            # Apply convolution in freq domain to select this wavelength region
            # For each wavelength position, add its contribution with appropriate scaling
            scale_factor = (
                1.0 / smoothness_profile[j]
            )  # Invert so higher values = more smoothing

            # Use outer product to create 2D mask for this wavelength
            for k in range(surface.shape[0]):
                wave_penalty = scale_factor * base_penalty[k, :]
                penalty = penalty.at[k, :].set(
                    penalty[k, :] + wave_mask_freq * wave_penalty
                )

        # Apply penalty to power spectrum and sum
        power_spectrum = jnp.abs(fft_surface) ** 2
        component_reg = jnp.sum(power_spectrum * penalty)

        # Apply component-specific weighting
        component_reg *= self.relativeregularizationweights[i]
        regularization.append(component_reg)

    # Combine all components and normalize
    normalization = jnp.sqrt(
        self.fourier_reg_weight
        / ((self.waveBins[0].size - 1) * (self.phaseBins[0].size - 1))
    )

    return (normalization * jnp.array(regularization).sum()).flatten()
