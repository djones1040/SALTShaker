from saltshaker.util.inpynb import in_ipynb
from saltshaker.util.query import query_yes_no
from saltshaker.util.jaxoptions import jaxoptions
from jax import config
config.update("jax_enable_x64", True)
config.update('jax_platform_name', 'cpu')
#config.update("jax_debug_nans", True)
#config.update("jax_disable_jit", True)

import pickle
from os import path
import os
import sys
import time
import logging

import matplotlib.pyplot as plt
interactive= sys.stdout.isatty()
try: from IPython import display
except: pass

from functools import reduce,partial



import numpy as np
from jax import numpy as jnp, lax, profiler

from saltshaker.config.configparsing import *

from .__optimizers__ import salttrainingresult,salttrainingoptimizer


from scipy.ndimage import gaussian_filter1d
from scipy import signal



log=logging.getLogger(__name__)


class rpropwithbacktracking(salttrainingoptimizer):
    configoptionnames=set()
    # Re-center and decorrelate the SN population whenever c or coordinates move
    recenterduringfit=True

    def __init__(self,guess,saltresids,outputdir,options):
        super().__init__(guess,saltresids,outputdir,options)
        self.saltobj=saltresids  
        for x in self.configoptionnames:
     	    self.__dict__[x]=getattr(options,x)
        self.outputdir=options.outputdir
        self.write_large_outputs=options.write_large_outputs
        assert(0<self.searchsize<1)
        assert(0<self.searchtolerance<1)
        assert(0<self.etaminus<1)
        assert(self.etaplus>1)
        assert(self.learningratesinitscale>0)
        
        self.minlearning=0
        self.maxlearning=np.inf
        
        self.Xbounds= np.tile(-np.inf,self.saltobj.npar),np.tile(np.inf,self.saltobj.npar)
        self.Xbounds[0][self.saltobj.ispcrcl_coeffs]= -10
        self.Xbounds[1][self.saltobj.ispcrcl_coeffs]= 10
        self.Xbounds[0][self.saltobj.imodelcorr]=-1
        self.Xbounds[1][self.saltobj.imodelcorr]=1
        
        self.functionevals=0
        self.losshistory=[]
        self.Xhistory=[]
        
    @classmethod
    def add_training_options(cls,parser,config):
        """ Specifies to the parser all required configuration options"""
        if parser == None:
            parser = ConfigWithCommandLineOverrideParser(usage=usage, conflict_handler="resolve")
        temp=generateerrortolerantaddmethod(parser)
        def wrapaddingargument(*args,**kwargs):
            cls.configoptionnames.add(args[2])
            return temp(*args,**kwargs)


        successful=wrapaddingargument(config,'rpropconfig','gradientmaxiter',  type=int,
                                                help='Max number of gradient iterations allowed')
        successful=successful&wrapaddingargument(config,'rpropconfig','burninmaxiter',  type=int,default=100,
                                                help='Max number of gradient iterations allowed for the burnin of the flux model')
        successful=successful&wrapaddingargument(config,'rpropconfig','learningratesinitscale',  type=float,
                                                help="""Initial scale for the learning rates""")
        successful=successful&wrapaddingargument(config,'rpropconfig','searchsize',  type=float,
                                                help="""Size of steps to take in backtracking line-search (must be between 0 and 1)""")
        successful=successful&wrapaddingargument(config,'rpropconfig','searchtolerance',  type=float,
                                                help="""Size of  Armijo's criterion, smaller indicates looser constraints (must be between 0 and 1)""")
        successful=successful&wrapaddingargument(config,'rpropconfig','etaminus',  type=float,
                                                help="""Amount by which to decrease learning rates when applicable (must be between 0 and 1)""")
        successful=successful&wrapaddingargument(config,'rpropconfig','etaplus',  type=float,
                                                help="""Amount by which to increase learning rates when applicable (must be greater than 1)""")
        successful=successful&wrapaddingargument(config,'rpropconfig','convergencetolerance',  type=float,
                                                help=""" Convergence criterion, will abort when change in loss is consistently less than this (must be greater than 0)""")
        successful=successful&wrapaddingargument(config,'rpropconfig','memorydebug',  type=boolean_string, default=False,
                                                help=""" This is a flag to enable memory profiling""")

        if not successful: sys.exit(1)

        return parser




    def optimize(self,initvals):
        X=initvals.copy() #self.saltobj.constraints.transformtoconstrainedparams(jnp.array(initvals))
        Xtransformed=self.saltobj.constraints.transformtoconstrainedparams(X)
        residuals=self.saltobj.lsqwrap(Xtransformed,self.saltobj.calculatecachedvals(Xtransformed,'variances'),jit=False,dospecresids=self.saltobj.dospec)
        oldChi=(residuals**2).sum()
        log.info('Initial chi2: {:.2f} '.format(oldChi))

        rates=self.initializelearningrates(X)
        if self.memorydebug:
           profiler.save_device_memory_profile(path.join(self.outputdir, 'memory_init.profile'))
        try:
            #First fit with color scatter fixed
            if not np.isinf(X[self.saltobj.iclscat_0]):
                X[self.saltobj.iclscat_0]=-np.inf
            
            log.info('Fitting sn parameters')
            from functools import reduce
            snpars=reduce(lambda x,y:  x | np.isin(np.arange(self.saltobj.npar), y),[self.saltobj.icoordinates,self.saltobj.ix0,self.saltobj.ic],False)

            X,loss,rates=self.optimizeparams(X,snpars,rates,niter=self.burninmaxiter,usesecondary=False)
            rates=self.initializelearningrates(X)
            log.info('Burning in flux model')
            fitparams=self.saltobj.iModelParam
            X,loss,rates=self.optimizeparams(X,fitparams,rates,niter=self.burninmaxiter,usesecondary=False) #self.gradientmaxiter)
            log.info('Fitting all parameters')
            fitparams=~np.isin(np.arange(self.saltobj.npar),self.saltobj.iclscat)
            X,loss,rates=self.optimizeparams(X,fitparams,rates,niter=self.gradientmaxiter,usesecondary=len(self.saltobj.constraints.use_secondary_constraint_names)>0)
                        
            #Fit error model including color scatter
            log.info('Fitting color scatter')
            X=X.at[self.saltobj.iclscat[-1]].set(-4)
            
            fitparams=~self.saltobj.iModelParam
            fitparams=fitparams | np.isin(np.arange(self.saltobj.npar),self.saltobj.ic) | np.isin(np.arange(self.saltobj.npar),self.saltobj.iCL) 
            X,loss,rates=self.optimizeparams(X,fitparams,rates,niter=self.gradientmaxiter,usesecondary=len(self.saltobj.constraints.use_secondary_constraint_names)>0)
            
        except KeyboardInterrupt as e:
            if query_yes_no("Terminate optimization loop and begin writing output?"):
                X=self.Xhistory[np.argmin(self.losshistory)]
            else:
                if query_yes_no("Enter pdb?"):
                    import pdb;pdb.set_trace()
                else:
                    raise e
        except Exception as e:
            log.exception('Error encountered in optimization, exiting')
            raise e
        Xtransformed=self.saltobj.constraints.transformtoconstrainedparams(X)
        residuals=self.saltobj.lsqwrap(Xtransformed,self.saltobj.calculatecachedvals(Xtransformed,'variances'),jit=False,dospecresids=self.saltobj.dospec)
        newChi=(residuals**2).sum()

        log.info('Final chi2: {:.2f} '.format(newChi))
        
        chi2results=self.saltobj.getChi2Contributions(Xtransformed,jit=False,dospecresids=self.saltobj.dospec)
        for name,chi2component,dof in chi2results:
            log.info('{} chi2/dof is {:.1f} ({:.2f}% of total chi2)'.format(name,chi2component/dof,chi2component/sum([x[1] for x in chi2results])*100))

        return X

    
    def initializelearningrates(self,X):
        """
        Determines starting learning rates for the gradient descent algorithm
        
        Parameters
        ----------
        X: array-like of size N
            Initial parameter vector
        ----------
        Returns
        rates: array-like of size N
            Initial choice for learning rates
        """
        learningrates=np.tile(np.nan,self.saltobj.npar)
        #Parameters I expect to be more or less normal distribution, where the std gives a reasonable size to start learning
        for idx in list(self.saltobj.icomponents):
            if np.std(X[idx])==0: learningrates[idx]=(np.std( X[self.saltobj.icomponents])*1e-2)
            else: learningrates[idx]=(np.std( X[idx])*.1)
            
            
        for idx in list(self.saltobj.icoordinates)+[ self.saltobj.ic
                ]:
            learningrates[idx]=(np.std( X[idx])*.1)
            
                
            
        learningrates[self.saltobj.imodelerr]=np.std( X[self.saltobj.imodelerr])*.1
        #x0 should very fractionally from the initialization
        x0=X[self.saltobj.ix0]
        for idx in self.saltobj.ix0:
            try:
                learningrates[idx]= .1* max(X[idx],x0[np.nonzero(x0)].min())
            except:
                learningrates[idx]= 1e-3
        #The rest of the parameters are mostly dimensionless coeffs of O(1)
        for idx in [self.saltobj.iCL,self.saltobj.ispcrcl_coeffs,self.saltobj.iclscat,self.saltobj.imodelcorr]:
            learningrates[idx]=1e-2
        # Host-mass corrections start at zero and are fractions of M0
        learningrates[self.saltobj.imasscorr.flatten()]=1e-3
        # Trained bases of the correction start orthonormal
        learningrates[self.saltobj.imasscorrbasis]=1e-3
        learningrates[self.saltobj.isurverrfloor]=1e-2
        #Check that all parameters get an initial guess
        try:
            assert(~np.any(np.isnan(learningrates)) and ~ np.any(learningrates<=0))
        except Exception as e:
            log.warning(f'Uninitialized learning rates: {", ".join(np.unique(self.saltobj.parlist[np.isnan(learningrates) |(learningrates<=0) ]))}')
            learningrates[np.isnan(learningrates) |(learningrates<=0) ]=1e-5
        return learningrates*self.learningratesinitscale
                
        
    def lossfunction(self,params,*args,excludesn=None,**kwargs):
        """ 
        Passthrough function to maxlikefit, with an excludeSN keyword that removes the log-likelihood of a single SN.
        """
        if 'diff' in kwargs and "grad" in kwargs['diff']: self.functionevals +=3
        else: self.functionevals+=1

        result= self.saltobj.constrainedmaxlikefit(params,*args,**kwargs)

        if excludesn: 
            singleresult=self.saltobj.datadict[excludesn].modelloglikelihood(params,*args,**kwargs)
            try: 
                result=( x-y for x,y in zip(result,singleresult))
            except:
                result=result-singleresult

        try:
            return (-x for x in result)
        except:
            return -result
            
    
    def optimizeparams(self,initvals,iFit,initrates,niter=100,debug=False,**kwargs):
        """
        Iterate parameters by gradient descent algorithm until convergence or a maximum number of iterations is reached
        
        Parameters
        ----------
        initvals : array-like of size N
            Initial values of model parameters
        iFit : array of integers or booleans of size N
            Index array indicating which parameters are to be fit
        initrates : array-like of size N
            Initial learning rates for each parameter
        niter : integer
            Maximum number of iterations allowed before automatic termination
        Returns
        -------
        X : array-like of size N
            Optimized parameter vector 
        loss: float
            Loss at local minimum
        rates: array-like of size N
            Final learning rates for each parameter as determined by the algorithm
        """

        if ( iFit.dtype == int):
            iFit=np.isin( np.arange(X.size),iFit )
        assert((iFit.dtype==bool))
        iFit=iFit & ~self.ifixedparams

        log.info('Number of parameters fit this round: {}'.format(iFit.sum()))
        startlen=len(self.Xhistory)
        rates=initrates*iFit
        #Set convergence criteria
        #Low pass filter to ensure that 
#         convergencefilt=signal.butter(4,2e-2,output='sos')
        numconvergence=10
            
        starttime=time.time()
        initvals=jnp.array(initvals)
        
        X, Xprev,loss,sign= initvals,initvals, np.inf,np.zeros(initvals.size)
        rates=jnp.array(rates)
        lasttrial,trialrequested=-np.inf,False

        def iteration(X, Xprev,loss,sign,rates):
            #Proposes a new value based on sign of gradient
            Xnew,newloss, newsign, newgrad,newrates  = self.rpropiter(X, Xprev,loss,sign,rates,**kwargs)

            #Take the direction proposed and do a line-search in that direction
            searchdir=jnp.select([~jnp.isinf(X),jnp.isinf(X)], [ Xnew-X, 0])
            if newgrad @ searchdir < 0:
                gamma=self.twowaybacktracking(X,newloss,newgrad,searchdir,**kwargs)
                newrates*=gamma
            else:
                #If the line is opposite the gradient, check that it actually improves the result
                unimproved= self.lossfunction(Xnew,**kwargs) > newloss
                if unimproved :
                    backwards=newgrad*searchdir > 0
                    gamma=self.twowaybacktracking(X,newloss,newgrad, searchdir.at[backwards].set(0 ),**kwargs)
                    newrates=newrates.at[~backwards].set(newrates[~backwards]*gamma)
                else:
                    gamma=1

            Xnew= X+ gamma*searchdir

            return Xnew, X, newloss,newsign, newgrad,newrates
            
        for i in range(niter):
            if i%20 == 19 or trialrequested:
                trials=[( reinitialized,*iteration(X, Xprev,loss,sign, rateguess)) for reinitialized,rateguess in [(False,rates), (True,iFit*self.initializelearningrates(X)*1e-2)]]
                log.debug('Experimenting with reinitialization')                
                reinitialized,X,Xprev,loss,sign,grad,rates = min(trials,key=lambda x: self.lossfunction(x[1],**kwargs) )
                if reinitialized: log.debug('Reinitialized learning rates')
                lasttrial,trialrequested=i,False
            else:
                X,Xprev,loss,sign,grad,rates = iteration(X, Xprev,loss,sign,rates)
                
            constrainedparams=  np.concatenate([self.saltobj.ic,self.saltobj.icoordinates])
            if self.recenterduringfit and not np.allclose(X[constrainedparams],Xprev[constrainedparams]):
                X=self.saltobj.constraints.centeranddecorrelatedcolorsandcoords(X)
            self.losshistory+=[loss]
            self.Xhistory+=[X]
            
            if i==0:
                log.debug(f'First iteration took {time.time()-starttime:1f} seconds')
            else:
                noprogress=False
                if len(self.losshistory)> numconvergence+10:
                    convergencecriterion= np.abs(self.losshistory[-numconvergence] - loss)
                    noprogress= np.all( np.array(self.losshistory[-numconvergence*2+1:]) > self.losshistory[-numconvergence*2] )
                    if np.isnan(loss) or noprogress:
                        convergencecriterion=0
                else:
                    convergencecriterion=np.inf
                if (i%100 == 99) and self.memorydebug:
                   profiler.save_device_memory_profile(path.join(self.outputdir, f'memory_eval{self.functionevals}.profile'))
                
                #signal.sosfilt(convergencefilt, -np.diff((self.losshistory[-numconvergence:]) ))[-1]
                outtext=f'Iteration {i} , function evaluations {self.functionevals}, convergence criterion {convergencecriterion:.2g}, last diff {self.losshistory[-2]-loss:.2g}, gradient magnitude {jnp.dot(grad[np.nonzero(rates)],grad[np.nonzero(rates)]):.2g}, rates magnitude {jnp.dot(rates,rates):.2g}'
                if interactive:
                    sys.stdout.write(f'\r\x1b[1K'+outtext.ljust(os.get_terminal_size().columns))
                log.debug(outtext)
                
                if i> numconvergence+100:
                    # Collapsed learning rates also stall the loss. A loss within tolerance counts only once
                    # the losses it compares include the step after a reinitialization trial, and a lack of
                    # improvement only once that trial has had numconvergence iterations to make progress
                    sincetrial= i-lasttrial
                    stalled= np.abs(self.losshistory[-numconvergence] - loss)< self.convergencetolerance
                    withintolerance= stalled and 0<sincetrial<numconvergence
                    noimprovement= noprogress and numconvergence<=sincetrial<2*numconvergence
                    if np.isnan(loss) or withintolerance or noimprovement:
                        sys.stdout.write('\n')
                        log.info('Convergence achieved')
                        break
                    trialrequested= (stalled and sincetrial>=numconvergence) or (noprogress and sincetrial>=2*numconvergence)
                    if trialrequested:
                        log.debug('Loss stalled; trying reinitialized learning rates before accepting convergence')

            if in_ipynb:
                if i==0: continue
                plt.clf()
                diffs= np.diff(self.losshistory[-100:])
                plt.plot( np.arange(diffs.size) + i-diffs.size,diffs,'r-')
                
                plt.plot( np.arange(diffs.size) + i-diffs.size,-diffs,'b-')
                plt.xlabel('Iteration')
                plt.ylabel('Change in Loss')
                plt.yscale('log')
                #if i>0: plt.text(0.7,.8,f'Last diff: {-np.diff(self.losshistory[-2:])[0]:.2g}',transform=plt.gca().transAxes)
                display.display(plt.gcf())
                display.clear_output(wait=True)
        else: 
            sys.stdout.write('\n')
            log.info('Optimizer encountered iteration limit')
        final= startlen+np.argmin( self.losshistory[startlen:])
        X,loss=self.Xhistory[final],self.losshistory[final]
        if self.write_large_outputs:
            with open(path.join(self.outputdir,'gradienthistory.pickle'),'wb') as file:
                pickle.dump((self.Xhistory,self.losshistory),file)
        return X,loss,rates.at[rates==0].set(initrates[rates==0])
        

    def twowaybacktracking(self,X,loss,grad, searchdir,*args,**kwargs):
    
        """
        Based on a proposed parameter update, determines whether Armijo's criterion is satisfied; if so attempts to increase learning rate. If false, decreases learning rate until satisfied
    
        Armijo's criterion checks whether the gradient accurately models the proposed update; when satisfied indicates efficient convergence
        
        Parameters
        ----------
        X : array-like
            Initial values of model parameters
        loss : 
            Loss of model at initial values
        grad :
            Gradient at initial values
        searchdir :
            Proposed direction for an update to the parameters. Dot product with `grad` must be positive.
        Returns
        -------
        gamma : float
            Scalar multiplier for parameter and learning rate update 
        
        References
        https://doi.org/10.1007/s00245-020-09718-8

            """
        t= - self.searchtolerance * grad @ searchdir
        prevgamma=1/self.searchsize
        gamma=1
        if t<0:
            raise ValueError('Bad search direction provided')            
            
        Xprop= X + gamma * searchdir 
        proploss=self.lossfunction(Xprop, *args,**kwargs)

        log.debug(f'Entering two way backtracking with initial loss {loss:.2g}, termination criterion {t:.2g}, and initial diff {loss-proploss:.2g}')
        
        if loss-proploss >= gamma*t:
            for i in range(5):
                if loss-proploss >= gamma*t:
                    prevgamma=gamma
                    gamma=gamma/self.searchsize 
                    Xprop= X + gamma * searchdir 
                    proploss=self.lossfunction(Xprop,*args,**kwargs)
                else:
                    break
            log.debug(f'final gamma factor {gamma:.2g}')
            return prevgamma
        else:
            for i in range(10):
                if (loss-proploss < gamma*t or  np.isnan(loss-proploss)) and ( loss-proploss != 0):
                    prevgamma=gamma
                    gamma=gamma*self.searchsize
                    Xprop= X + gamma * searchdir 
                    proploss=self.lossfunction(Xprop,*args,**kwargs)
                else:
                    break
            log.debug(f'final gamma factor {prevgamma:.2g}')
            return gamma

    
        
        
    def rpropiter(self,X, Xprev, prevloss,prevsign, learningrates,*args,**kwargs):
    
        """
        Implementation of the iRProp+ with weight backtracking algorithm. Based on the sign of the gradient chooses in which direction to update the parameters as well as increasing or decreasing learning rate on a parameter by parameter basis. Parameters with gradients in a single direction will be consistently increased, while those with changing gradients (indicating jumps over minima) will be decreased and/or updates reverted.
        
        Parameters
        ----------
        
        X : array-like
            Initial values of parameters
        Xprev: array-like
            Previous values of parameters
        prevloss : float
            Loss of model at `Xprev`
        prevsign : array-like
            Sign of gradient of loss at `Xprev` (-1,0,1)
        learningrates : array-like
            Semipositive learning rates for each parameter
            
        Returns
        --------
        
        Xnew : array-like
            Suggested parameter vector
        loss: float
            Loss of model at `X`
        sign: array-like
            Sign of gradient of loss at `X` (-1,0,1)
        grad: array-like
            Gradient of loss at `X` 
        learningrates : array-like
            Semipositive learning rates for each parameter
        
        References
        https://doi.org/10.1016/S0925-2312(01)00700-7
        """
        lossval,grad=  self.lossfunction(X,*args,**kwargs, diff='valueandgrad')
        
        # if gradient is NaN, jax had some trouble...
        sign=jnp.nan_to_num(jnp.sign(grad))
        indicatorvector= prevsign *sign

        greater= indicatorvector >0
        less=   indicatorvector <0
        eq=     indicatorvector==0
        greatereq = (eq) | (greater)

        learningrates = jnp.clip (jnp.select([less,eq,greater], [learningrates*self.etaminus,learningrates,learningrates*self.etaplus ] ), self.minlearning,self.maxlearning)

        Xnew=jnp.select( [less,greatereq], [
            lax.cond(lossval>prevloss, lambda x,y:x , lambda x,y: y, Xprev, X), 
            X-(sign *learningrates)
        ])
        
        #Set sign to 0 after a previous change
        sign= (sign * greatereq)
        return jnp.clip(Xnew,*self.Xbounds), lossval, sign, grad, learningrates


class shardedrprop(rpropwithbacktracking):
    """
    Shard-wise variant of :class:`rpropwithbacktracking`.

    After a burn-in that follows the existing rprop procedure on the training
    shards (and fits the error model once), the model is refined in epochs.
    Each epoch cycles through the training shards; for every shard it

    1. profiles that shard's SN parameters with the model fixed, then
    2. runs ``shardblockiters`` rprop iterations on the model-only parameters
       (``saltresids.imodelonly``) using that shard's data, scaled by
       ``datascale = N_train / n_shard`` to full training-sample size, plus the
       (data-free) priors and regularization.

    The error model (model-error surfaces, correlations, colour scatter) is
    frozen after burn-in. Validation-shard SNe never enter a primal step; this
    is asserted. Convergence is judged on the full training objective at the
    end of each epoch: the fit stops once its relative change between epochs
    is below ``shardconvergencetolerance``.

    Selected with ``optimizer = shardedrprop``.
    """

    configoptionnames = set()
    # Re-centering on the (small) training population changes the loss, and
    # doing it after every iteration undoes the optimizer's progress. Here it
    # is done only at stage and epoch boundaries (see recenter)
    recenterduringfit = False

    def __init__(self, guess, saltresids, outputdir, options):
        super().__init__(guess, saltresids, outputdir, options)
        self.regweights = saltresids.defaultregweights
        self.trainingshards = tuple(saltresids.trainingshards)
        self.validationshards = tuple(saltresids.validationshards)
        if len(self.trainingshards) == 0:
            raise ValueError("No training shards")
        # Selector for all training data, as used by the burn-in and the
        # convergence criterion
        self.trainingselector = saltresids.normalizeshard(self.trainingshards)
        self.validationsnparams = np.zeros(saltresids.npar, dtype=bool)
        for s in self.validationshards:
            self.validationsnparams |= saltresids.shardsnparams[s]
        self.errormodelparams = ~saltresids.iModelParam
        self.rng = np.random.default_rng(saltresids.regtuningsplitseed)
        self.usesecondary = len(saltresids.constraints.use_secondary_constraint_names) > 0
        self.epochhistory = []

    @classmethod
    def add_training_options(cls, parser, config):
        parser = super().add_training_options(parser, config)
        temp = generateerrortolerantaddmethod(parser)

        def wrapaddingargument(*args, **kwargs):
            cls.configoptionnames.add(args[2])
            return temp(*args, **kwargs)

        successful = wrapaddingargument(config, 'shardconfig', 'shardblockiters', type=int, default=20,
                                        help='Number of rprop iterations on the model parameters per shard visit (default=%(default)s)')
        successful &= wrapaddingargument(config, 'shardconfig', 'shardmaxepochs', type=int, default=10,
                                         help='Maximum number of passes over the training shards (default=%(default)s)')
        successful &= wrapaddingargument(config, 'shardconfig', 'shardconvergencetolerance', type=float, default=1e-3,
                                         help='Stop when the training objective changes between epochs by less than this fraction of its value (default=%(default)s)')
        successful &= wrapaddingargument(config, 'shardconfig', 'shardprofileiters', type=int, default=50,
                                         help='Maximum rprop iterations when profiling the SN parameters of a shard (default=%(default)s)')
        successful &= wrapaddingargument(config, 'shardconfig', 'shardorder', type=str, default='fixed',
                                         help="Order in which training shards are visited each epoch: 'fixed' or 'shuffle' (default=%(default)s)")
        if not successful:
            sys.exit(1)
        return parser

    # ----- losses -----

    def datascale(self, shard):
        """Scale of a shard's data term to the size of the full training sample."""
        shards = self.saltobj.shardlist(shard)
        npoints = sum(self.saltobj.shardnpoints[s] for s in shards)
        return self.saltobj.ntrainingpoints / npoints

    def losskwargs(self, shard, regweights, datascale=None):
        return dict(
            shard=self.saltobj.normalizeshard(shard),
            regweights=self.regweights if regweights is None else regweights,
            datascale=self.datascale(shard) if datascale is None else datascale,
        )

    def trainingloss(self, X, regweights=None):
        """Full training objective (all training data, priors, regularization)."""
        return float(self.lossfunction(
            X, usesecondary=self.usesecondary,
            **self.losskwargs(self.trainingshards, regweights, datascale=1.0)))

    def assertnoleakage(self, iFit, shard):
        """Validation SNe must never enter a primal step."""
        shards = self.saltobj.shardlist(shard)
        assert not any(s in self.validationshards for s in shards), \
            f'Primal step requested on validation shard(s) {shards}'
        assert not np.any(iFit & self.validationsnparams), \
            'Primal step would update validation SN parameters'

    def recenter(self, X, stage, regweights=None):
        """Re-center and decorrelate the training SN population at a stage or epoch boundary."""
        before = self.trainingloss(X, regweights)
        X = self.saltobj.constraints.centeranddecorrelatedcolorsandcoords(X)
        log.info(f'{stage}: re-centered, training loss {before:.6g} -> {self.trainingloss(X, regweights):.6g}')
        return X

    def resethistory(self):
        """Losses from different shards are not comparable, so each block starts afresh."""
        self.losshistory = []
        self.Xhistory = []

    # ----- stages -----

    def burnin(self, X, regweights=None):
        """
        The existing rprop procedure (SN parameters, flux model, all parameters,
        then colour scatter / error model), on the training shards only and
        leaving validation-SN parameters untouched.
        """
        sp = self.saltobj
        kwargs = self.losskwargs(self.trainingshards, regweights, datascale=1.0)
        notval = ~self.validationsnparams
        X = jnp.array(X)
        rates = self.initializelearningrates(X)
        if not np.isinf(X[sp.iclscat_0]).all():
            X = X.at[sp.iclscat_0].set(-np.inf)

        log.info('Burn-in: fitting sn parameters of training SNe')
        snpars = reduce(lambda x, y: x | np.isin(np.arange(sp.npar), y),
                        [sp.icoordinates, sp.ix0, sp.ic], False)
        self.resethistory()
        self.assertnoleakage(snpars & notval, self.trainingshards)
        X, loss, rates = self.optimizeparams(X, snpars & notval, rates, niter=self.burninmaxiter, usesecondary=False, **kwargs)
        X = self.recenter(X, 'Burn-in sn parameters', regweights)
        rates = self.initializelearningrates(X)

        log.info('Burn-in: fitting flux model')
        fitparams = sp.iModelParam & notval
        self.resethistory()
        X, loss, rates = self.optimizeparams(X, fitparams, rates, niter=self.burninmaxiter, usesecondary=False, **kwargs)

        log.info('Burn-in: fitting all parameters')
        fitparams = ~np.isin(np.arange(sp.npar), sp.iclscat) & notval
        self.resethistory()
        X, loss, rates = self.optimizeparams(X, fitparams, rates, niter=self.gradientmaxiter, usesecondary=self.usesecondary, **kwargs)
        X = self.recenter(X, 'Burn-in all parameters', regweights)

        log.info('Burn-in: fitting colour scatter (error model is frozen afterwards)')
        X = X.at[sp.iclscat[-1]].set(-4)
        fitparams = ~sp.iModelParam
        fitparams = fitparams | np.isin(np.arange(sp.npar), sp.ic) | np.isin(np.arange(sp.npar), sp.iCL)
        fitparams &= notval
        self.resethistory()
        X, loss, rates = self.optimizeparams(X, fitparams, rates, niter=self.gradientmaxiter, usesecondary=self.usesecondary, **kwargs)
        X = self.recenter(X, 'Burn-in colour scatter', regweights)
        return X

    def profilesnparameters(self, X, shard, regweights=None, niter=None):
        """
        Fit the SN parameters (x0, coordinates, colour, spectral recalibration)
        of the SNe in ``shard`` with the model held fixed.
        """
        sp = self.saltobj
        shards = sp.shardlist(shard)
        iFit = reduce(np.logical_or, [sp.shardsnparams[s] for s in shards]) & ~self.ifixedparams
        isvalidation = any(s in self.validationshards for s in shards)
        if not isvalidation:
            self.assertnoleakage(iFit, shard)
        rates = self.initializelearningrates(X)
        self.resethistory()
        # No per-iteration re-centering (recenterduringfit is False); the
        # training population is re-centered at the end of each epoch
        X, loss, _ = self.optimizeparams(
            X, iFit, rates, niter=self.shardprofileiters if niter is None else niter,
            usesecondary=self.usesecondary, **self.losskwargs(shard, regweights, datascale=1.0))
        return X

    def modelblock(self, X, shard, regweights=None, rates=None, niter=None):
        """``shardblockiters`` iterations on the model-only parameters using one shard's data."""
        sp = self.saltobj
        iFit = sp.imodelonly & ~self.ifixedparams
        self.assertnoleakage(iFit, shard)
        if rates is None:
            rates = self.initializelearningrates(X)
        self.resethistory()
        X, loss, rates = self.optimizeparams(
            X, iFit, rates, niter=self.shardblockiters if niter is None else niter,
            usesecondary=self.usesecondary, **self.losskwargs(shard, regweights))
        return X, loss, rates

    def refit(self, X, regweights=None, niter=None):
        """
        Refit the flux model and the training-SN parameters on all training
        data together, with the error model frozen (the burn-in's "all
        parameters" stage without the error model), then re-center.
        Validation-SN parameters are left untouched.
        """
        sp = self.saltobj
        iFit = sp.iModelParam & ~self.validationsnparams & ~self.ifixedparams
        self.assertnoleakage(iFit, self.trainingshards)
        X = jnp.array(X)
        self.resethistory()
        X, loss, _ = self.optimizeparams(
            X, iFit, self.initializelearningrates(X),
            niter=self.gradientmaxiter if niter is None else niter,
            usesecondary=self.usesecondary,
            **self.losskwargs(self.trainingshards, regweights, datascale=1.0))
        return self.recenter(X, 'Refit', regweights)

    def shardedfit(self, X, regweights=None, maxepochs=None):
        """Epochs of (profile shard SN parameters, model block) over the training shards."""
        sp = self.saltobj
        maxepochs = self.shardmaxepochs if maxepochs is None else maxepochs
        X = jnp.array(X)
        previousloss = self.trainingloss(X, regweights)
        log.info(f'Sharded fit: initial training loss {previousloss:.6g}')
        # Epochs on single shards need not lower the full training loss, so
        # keep the best state seen (as optimizeparams does within a stage)
        Xbest, lossbest, epochbest = X, previousloss, None
        for epoch in range(maxepochs):
            order = list(self.trainingshards)
            if self.shardorder == 'shuffle':
                order = [order[i] for i in self.rng.permutation(len(order))]
            for s in order:
                X = self.profilesnparameters(X, s, regweights)
                # Learning rates are re-initialized at every shard switch
                X, _, _ = self.modelblock(X, s, regweights)
            # Losses are compared after re-centering, so the convergence
            # test sees the state the next epoch starts from
            X = sp.constraints.centeranddecorrelatedcolorsandcoords(X)
            loss = self.trainingloss(X, regweights)
            change = previousloss - loss
            # Relative, so the tolerance does not depend on the size of the
            # sample (the loss scales with the number of data points)
            relchange = abs(change) / max(abs(previousloss), np.finfo(float).tiny)
            self.epochhistory.append((epoch, loss))
            log.info(f'Sharded fit: epoch {epoch} training loss {loss:.6g} '
                     f'(change {change:.3g}, relative {relchange:.2g})')
            if not np.isfinite(loss):
                log.error(f'Sharded fit: non-finite training loss at epoch {epoch}; '
                          'stopping and keeping the best earlier state')
                break
            if loss < lossbest:
                Xbest, lossbest, epochbest = X, loss, epoch
            if relchange < self.shardconvergencetolerance:
                log.info('Sharded fit converged')
                break
            previousloss = loss
        else:
            log.info(f'Sharded fit: reached shardmaxepochs={maxepochs} without converging')
        where = 'the starting point' if epochbest is None else f'epoch {epochbest}'
        log.info(f'Sharded fit: returning {where}, training loss {lossbest:.6g}')
        return Xbest

    def optimize(self, initvals, regweights=None):
        X = self.burnin(initvals, regweights)
        X = self.shardedfit(X, regweights)
        return X
