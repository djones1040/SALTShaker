"""
Prior definitions for SALT3 model training.

This module defines Gaussian and non-Gaussian priors used to constrain
the SALT3 model during training. Priors are registered using decorators
and applied via the SALTPriors class.

Classes
-------
SALTPriors
    Handler for computing prior residuals and log-likelihoods.

Functions
---------
prior
    Decorator to register a Gaussian prior function.
nongaussianprior
    Decorator to register a non-Gaussian prior function.

Notes
-----
Available priors include:
- Population priors: x1mean, x1std, colormean, colorstretchcorr
- Model priors: m0prior, m1prior, peakprior
- Recalibration priors: recalprior, recalcolorprior
- Boundary priors: bounded parameter constraints
"""
import numpy as np
from jax import numpy as jnp
import jax
from jax import lax
from jax.experimental import sparse

from functools import partial
from saltshaker.util.jaxoptions import jaxoptions
from saltshaker.util import batching
from saltshaker.training import datamodels
from saltshaker.util.bsplinebasis import tensorbsplinebasis
from saltshaker.util.sparseutils import bcoofromdense

from inspect import signature

from scipy.interpolate import splprep, splev, bisplrep, interp1d, interp2d, RegularGridInterpolator, RectBivariateSpline
from saltshaker.util.jax_bspline import jax_bisplev as bisplev
from sncosmo.salt2utils import SALT2ColorLaw
from scipy.special import factorial
import logging
log = logging.getLogger(__name__)

__priors__=dict()
def prior(prior):
    """Decorator to register a given function as a valid prior"""
    #Check that the method accepts 4 inputs: a saltresids object, a width, parameter vector, model components
    assert(len(signature(prior).parameters)==3 or len(signature(prior).parameters)==4)
    __priors__[prior.__name__]=prior
    return prior

__nongaussianpriors__=dict()
def nongaussianprior(prior):
    """Decorator to register a given function as a valid non-Gaussian prior"""
    #Check that the method accepts 4 inputs: a saltresids object, a width, parameter vector, model components
    assert(len(signature(prior).parameters)==3 or len(signature(prior).parameters)==4)
    __nongaussianpriors__[prior.__name__]=prior
    return prior


#This is taken from https://arxiv.org/pdf/1712.05151.pdf
b=1.5
c=4
q1=1.540793 
q2 = 0.8622731
def psi(z):
    result=np.zeros(z.size)
    absz=np.abs(z)
    trans=(b<absz)&(c>absz)
    interior=b>=absz
    tanhterm=np.tanh(q2*(c-absz[trans]))
    result[trans]=q1*tanhterm*np.sign(z[trans])
    result[interior]=z[interior]
    deriv=np.zeros(z.size)
    deriv[interior]=1
    deriv[trans]=-q1*(1-tanhterm**2)*q2
    return result,deriv

def jpsi(z):
    return lax.cond(c>jnp.abs(z),
             lambda x : lax.cond( 
                jnp.abs(x)>b,
                 lambda y: q1*jnp.tanh(q2*(c-jnp.abs(y)))*jnp.sign(y),
             lambda y: y, x)
             , lambda x:0.,
             z)
jpsi=jax.vmap(jpsi)

def robustcorrelation(x,y):
    assert(x.size==y.size)
    xdev=x-jnp.median(x)
    xscale=1.48*jnp.median(jnp.abs(xdev))
    
    ydev=y-jnp.median(y)
    yscale=1.48*jnp.median(jnp.abs(ydev))
    #Attempt to construct a robust correlator against the optimizer choosing certain points to blow up by using a median estimator, then transforming points. This (hopefully) gives relatively smooth derivatives
    #The psi function is identity for objects within 2 MAD, and transitions to 0 for extreme objects
    #This derivative then isn't wholly accurate since median estimator derivatives aren't accounted for. Maybe it's fine???????
    
    xtrans=jpsi(xdev/xscale)
    ytrans=jpsi(ydev/yscale)
    
    return jnp.mean(xtrans*ytrans)

def robustmean(x):
    return jnp.mean(jpsi(x-jnp.median(x)))+jnp.median(x)

class SALTPriors:
    """
    Handler for prior probabilities in SALT3 training.

    Manages Gaussian and non-Gaussian priors on model parameters,
    including population statistics (x1, c distributions), model
    normalization, and parameter bounds.

    Parameters
    ----------
    SALTResidsObj : SALTResids
        Parent residuals object providing parameter indices and options.

    Attributes
    ----------
    priors : dict
        Dictionary of registered Gaussian prior functions.
    nongaussianpriors : dict
        Dictionary of registered non-Gaussian prior functions.
    parameterbounds : tuple
        Lower bounds, upper bounds, and widths for bounded parameters.
    priorexecutionlist : list
        List of (prior_name, width) tuples to evaluate.
    """

    def __init__(self, SALTResidsObj):
        for k in SALTResidsObj.__dict__.keys():
            self.__dict__[k] = SALTResidsObj.__dict__[k]
        self.SALTModel = SALTResidsObj.SALTModel
        self.SALTModelDeriv = SALTResidsObj.SALTModelDeriv
        
        self.priors={ key: partial(__priors__[key],self) for key in __priors__}
        self.nongaussianpriors={ key: partial(__nongaussianpriors__[key],self) for key in __nongaussianpriors__}
        thinning=4
        self.batchedrecalterms=batching.batchedmodelfunctions(
            lambda spectrum,pars: spectrum.recaltermderivs[::thinning,:] @ pars.spcrcl,
            self.batchedspecdata, datamodels.modeledtrainingspectrum, flatten=True
        )
        self.batchedrecaldeviations=batching.batchedmodelfunctions(
            lambda spectrum,pars: spectrum.recalcolordeviation(pars)[::thinning],
            self.batchedspecdata, datamodels.modeledtrainingspectrum, flatten=True
        )
        if len(self.usePriors) != len(self.priorWidths):
            raise RuntimeError('length of priors does not equal length of prior widths!')

  
        self.lowresphase=self.phaseRegularizationPoints
        self.lowreswave=self.waveRegularizationPoints
        
        lower=np.tile(-np.inf,self.npar)
        upper=np.tile(np.inf,self.npar)
        widths=np.tile(np.inf,self.npar)

        for parname,(lbound,ubound,width) in zip(self.boundedParams,self.bounds):
            iPar = self.__dict__['i%s'%parname]
            lower[iPar]=lbound
            upper[iPar]=ubound
            if not np.isinf(widths[iPar]).all():
                log.warning(f'Multiple bounds are being applied to parameter {parname}')
            widths[iPar]=width
            
        self.isbounded=np.where(~np.isinf(widths))[0]
        self.parameterbounds= lower[self.isbounded],upper[self.isbounded],widths[self.isbounded]

        # TT support: store whether we need to expand TT params to B-spline space
        self._use_tt = getattr(self, 'surface_type', 'bspline') == 'tt'
        if self._use_tt:
            self._tt_core_sizes = getattr(self, 'tt_core_sizes', None)
        # B-spline coefficients per component, which TT parameters expand to
        n_bs = getattr(self, 'n_bspline_coeffs', self.im0.size)
        passbandColorExp = self.kcordict['default']['Bpbspl']
        intmult = (self.wave[1]-self.wave[0])*self.fluxfactor['default']['B']
        # B-band weights per basis function: zero unless phase 0 is in its support,
        # and integrated only over wavelengths strictly inside its support
        phaseind, waveind = np.divmod(np.arange(n_bs), self.waveknotloc.size-self.bsorder-1)
        atpeak = (self.phaseknotloc[phaseind] <= 0) & (0 <= self.phaseknotloc[phaseind+self.bsorder+1])
        inbounds = ((self.wave[:, np.newaxis] > self.waveknotloc[waveind])
                    & (self.wave[:, np.newaxis] < self.waveknotloc[waveind+self.bsorder+1]))
        bandweights = passbandColorExp[:, np.newaxis] * inbounds * atpeak

        peakbasis = tensorbsplinebasis([0], self.wave, self.phaseknotloc, self.waveknotloc, self.bsorder, dx=1)[0]
        m0Bderivjac = (bandweights * peakbasis).sum(axis=0) * intmult
        self.__peakpriorderiv__=bcoofromdense(m0Bderivjac)

        peakbasis = tensorbsplinebasis([0], self.wave, self.phaseknotloc, self.waveknotloc, self.bsorder)[0]
        fluxDeriv = (bandweights * peakbasis).sum(axis=0) * intmult
        self.__maximumlightpcderiv__=bcoofromdense(fluxDeriv)

        thinning=4
        jacobian = tensorbsplinebasis(self.phase[:2], self.wave[::thinning], self.phaseknotloc,
                                      self.waveknotloc, self.bsorder).reshape(-1, n_bs)
        self.__initialphasepcderiv__=bcoofromdense(jacobian)
        
        
        self.__componentderivs__=SALTResidsObj.componentderiv

        self.bstdflux=(10**((self.m0guess-27.5)/-2.5) )
                        
        self.priorexecutionlist=list(zip(self.usePriors,self.priorWidths))
        
        self.numresids=jax.eval_shape(self.priorresids,np.random.normal(1e-1,size=self.npar)).shape[0]

        
    @partial(jaxoptions, static_argnums=[0], static_argnames=['self'], diff_argnum=1)
    def priorresids(self, x):
        """
        Compute prior residuals for least-squares fitting.

        Parameters
        ----------
        x : ndarray
            Current parameter values.

        Returns
        -------
        ndarray
            Concatenated residual vector from all active priors.
            For Gaussian priors, residual = (value - target) / width.
        """
        residuals = []
        for prior,width in self.priorexecutionlist:
            try:
                priorFunction=self.priors[prior]
            except:
                pass
            residuals+=[jnp.atleast_1d(priorFunction(width,x))]
        residuals+=[self.boundedpriorresids(x)]
        #jax.debug.breakpoint()
        return jnp.concatenate(  residuals)

    @partial(jaxoptions, static_argnums=[0], static_argnames=['self'], diff_argnum=1)
    def priorloglike(self, x):
        """
        Compute total prior log-likelihood.

        Parameters
        ----------
        x : ndarray
            Current parameter values.

        Returns
        -------
        float
            Sum of log-likelihoods from all active priors.
            Includes both Gaussian (-0.5 * residual^2) and non-Gaussian terms.
        """
        loglike = 0.
        for prior,width in self.priorexecutionlist:
            try:
                priorFunction=self.priors[prior]
                loglike+=-(priorFunction(width,x)**2).sum()/2
            except KeyError:
                priorFunction=self.nongaussianpriors[prior]
                loglike += jnp.sum(priorFunction(width,x))
            except:
                raise ValueError('Invalid prior supplied: {}'.format(prior)) 
        loglike+=-(self.boundedpriorresids(x)**2).sum()/2
        return loglike

    def boundedpriorresids(self,x):
        """Given a parameter vector, returns a residuals vector, nonzero where parameters are outside bounds specified at configuration """
        lbound,ubound,widths=self.parameterbounds
        xprime=x[self.isbounded]
        return (jnp.clip(xprime-lbound,None,0)+jnp.clip(xprime-ubound,0,None))/widths

    
    
    @prior
    def allcolorcoordinatemean(self,width,x):
        idxs=np.concatenate([self.ic,self.icoordinates])
        return jax.vmap(robustmean)(x[idxs])/width
    
    @prior
    def allcoordinatestd(self,width,x):
        idxs=np.concatenate([self.ic,self.icoordinates])
        params=x[idxs]
        return (jnp.var(params,axis=1)-1)/width
        
    @prior
    def allcolorcoordinatecorr(self,width,x):
        idxs=np.concatenate([self.ic,self.icoordinates])
        numparams=idxs.shape[0]
        params=x[idxs]
        return jnp.array(sum([ [  robustcorrelation(params[i],params[j]) for j in range(i)] for i in range(numparams)],[]))
        
    
    @prior
    def colorstretchcorr(self,width,x):
        """x1 should have no inner product with c"""
        x1=x[self.ix1]
        c=x[self.ic][:,0]
        if x1.size!=c.size: return np.array([])
        return robustcorrelation(x1,c)/width

    @prior
    def hoststretchcorr(self,width,x):
        """x1 should have no inner product with xhost"""

        x1=x[self.ix1]
        xhost=x[self.ixhost]
        if x1.size!=xhost.size: return np.array([])      
        return robustcorrelation(x1,xhost)/width

    @prior
    def hostcolorcorr(self,width,x):
        """xhost should have no inner product with c"""

        xhost=x[self.ixhost]
        c=x[self.ic][:,0]
        if c.size!=xhost.size: return np.array([])
        return robustcorrelation(xhost,c)/width

    def _expand_m0(self, x):
        """Get M0 coefficients in B-spline space (expanding from TT if needed)."""
        params = x[self.im0]
        if self._use_tt and self._tt_core_sizes is not None:
            from jax import numpy as jnp
            from saltshaker.training.tt_surfaces import jax_params_to_tt_cores
            sizes = self._tt_core_sizes[0]
            core_p, core_w, _ = jax_params_to_tt_cores(params, sizes)
            return (core_p @ core_w).ravel()
        return params

    def _expand_m1(self, x):
        """Get M1 coefficients in B-spline space (expanding from TT if needed)."""
        params = x[self.im1]
        if self._use_tt and self._tt_core_sizes is not None:
            from jax import numpy as jnp
            from saltshaker.training.tt_surfaces import jax_params_to_tt_cores
            sizes = self._tt_core_sizes[1] if len(self._tt_core_sizes) > 1 else self._tt_core_sizes[0]
            core_p, core_w, _ = jax_params_to_tt_cores(params, sizes)
            return (core_p @ core_w).ravel()
        return params

    @prior
    def peakprior(self,width,x):
        """ At t=0, minimize time derivative of B-band lightcurve"""
        return self.__peakpriorderiv__ @ self._expand_m0(x) /(self.bstdflux*width)

    @nongaussianprior
    def galacticcolorprior(self,width,x):
        """Prior so that the galactic dust is greater than zero, with exponential tail"""
##        jax.debug.breakpoint()
        return jnp.select([x[self.ic[1]] < 0,x[self.ic[1]] >= 0],
                          [-x[self.ic[1]]**2./0.01**2.,-x[self.ic[1]]/width])
        
    @prior
    def m0prior(self,width,x):
        """Prior on the magnitude of the M0 component at t=0"""
        return (self.__maximumlightpcderiv__ @ self._expand_m0(x) -self.bstdflux)/ (self.bstdflux* width)

    @prior
    def m1prior(self,width,x):
        """M1 should have zero flux at t=0 in the B band"""        
        return self.__maximumlightpcderiv__ @ self._expand_m1(x) / (self.bstdflux* width)

    @prior
    def hostpeakprior(self,width,x):
        """host component should have zero flux at t=0 in the B band.  Not sure if needed"""
        if self._use_tt and self._tt_core_sizes is not None:
            from saltshaker.training.tt_surfaces import jax_params_to_tt_cores
            sizes = self._tt_core_sizes[-1]
            core_p, core_w, _ = jax_params_to_tt_cores(x[self.imhost], sizes)
            return self.__maximumlightpcderiv__ @ (core_p @ core_w).ravel() / (self.bstdflux* width)
        return self.__maximumlightpcderiv__ @ x[self.imhost] / (self.bstdflux* width)

    def masscorrperknot(self,x):
        """Host-mass correction coordinates, shape (n_components, n_knots, n_subspace), in units of M0"""
        later=x[self.imasscorr].reshape(self.imasscorr.shape[0],len(self.masscorrection_knots)-1,-1)
        return jnp.concatenate([jnp.zeros_like(later[:,:1]),later],axis=1)

    @prior
    def masscorrsmooth(self,width,x):
        """The host-mass correction changes linearly with log mass; width is in units of M0 per dex squared"""
        if not self.imasscorr.size: return jnp.zeros(0)
        slopes=jnp.diff(self.masscorrperknot(x),axis=1)/np.diff(self.masscorrection_knots)[np.newaxis,:,np.newaxis]
        return jnp.diff(slopes,axis=1).flatten()/width

    
    @prior
    def recalprior(self,width,x):
        """Prior on all spectral recalibration"""
        if len(self.batchedspecdata)==0:
            return np.array([])
        return self.batchedrecalterms(x)/width

    @prior
    def recalcolorprior(self,width,x):
        """Prior on the deviation of all spectral recalibration from the color law"""
        if len(self.batchedspecdata)==0:
            return np.array([])
        return self.batchedrecaldeviations(x)/width
    
    @prior
    def m0positiveprior(self,width,x):
        """Prior that m0 is not negative"""
        return jnp.clip(components[0],None,0).flatten()/width
        
    @prior
    def colormean(self,width,x):
        """Prior such that the mean of the color population is 0"""
        return jnp.mean(x[self.ic])/width

    @prior
    def x1mean(self,width,x):
        """Prior such that the mean of the x1 population is 0"""
        return jnp.mean(x[self.ix1])/width

    # for now host coords should be fixed
    # but in future can allow these to change within their measurement uncertainties
    #@prior
    #def xhostmean(self,width,x,components):
    #   """Prior such that the host coordinate squared is 1"""
    #   xhost=(x[self.ixhost]**2.-1)
    #   residual = xhosttot/width
    #   jacobian=np.zeros(self.npar)
    #   jacobian[self.ixhost] = 2*x[self.ixhost]/width # 1/len(self.datadict.keys())/width
    #   return residual,xhost,jacobian

    
    @prior
    def x1std(self,width,x):
        """Prior such that the standard deviation of the x1 population is 1"""
        return (jnp.std(x[self.ix1])-1)/width

    @prior
    def m0endalllam(self,width,x):
        """Prior such that at early times there is no flux"""
        return self.__initialphasepcderiv__ @ self._expand_m0(x)/width

    @prior
    def m1endalllam(self,width,x):
        """Prior such that at early times there is no flux"""
        return self.__initialphasepcderiv__ @ self._expand_m1(x)/width

    @nongaussianprior
    def surverrfloorprior(self,width,x):
        """Prior on survey-specific error floors, with a gamma distribution to enforce positivity"""
        return   jax.scipy.stats.gamma.logpdf(x[self.isurverrfloor],2,scale=width)
                   
        
        

    
        
        
