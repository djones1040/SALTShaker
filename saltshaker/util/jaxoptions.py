"""
JAX differentiation and compilation utilities.

This module provides decorator functions that wrap JAX operations to allow
flexible switching between different differentiation modes (forward/reverse AD,
sparse Jacobians) and JIT compilation at runtime.

Functions
---------
jaxoptions
    Decorator to wrap a function with configurable JAX transforms.
sparsejaxoptions
    Decorator for sparse-aware JAX transforms.
sparsejac
    Construct sparse Jacobian matrices.
wrapjvpmultipleargs
    Wrap JVP for functions with multiple arguments.
wrapvjpmultipleargs
    Wrap VJP for functions with multiple arguments.
"""
import jax
from jax.experimental import sparse
import numpy as np
from scipy import sparse as scisparse
import ctypes
import gc
import logging
import os
import sys
from jax import numpy as jnp
from tqdm.notebook import trange
from jax.nn import one_hot

log = logging.getLogger(__name__)
def in_ipynb():
    try:
        cfg = get_ipython().config 
        return True

    except NameError:
        return False

if in_ipynb():
    from tqdm.notebook import tqdm,trange
else:
    from tqdm import tqdm,trange

usetqdm= sys.stdout.isatty() or in_ipynb()

# Largest number of Jacobian columns evaluated together in sparsejac
MAX_JAC_CHUNK = 100
# Fraction of the available memory that one chunk's temporary buffers may use
JAC_CHUNK_MEMORY_FRACTION = 0.5


def _cgroup_available_memory():
    """Memory left under the tightest cgroup v2 limit on this process, or None without one."""
    try:
        with open('/proc/self/cgroup') as f:
            path = next(line.split(':', 2)[2].strip() for line in f if line.startswith('0::'))
    except (OSError, StopIteration):
        return None
    available = None
    # A limit on any ancestor applies too; each cgroup's usage includes its descendants'
    while True:
        directory = os.path.join('/sys/fs/cgroup', path.lstrip('/'))
        try:
            with open(os.path.join(directory, 'memory.max')) as f:
                limit = f.read().strip()
            with open(os.path.join(directory, 'memory.current')) as f:
                current = int(f.read())
            if limit != 'max':
                left = int(limit) - current
                available = left if available is None else min(available, left)
        except (OSError, ValueError):
            pass
        if path in ('', '/'):
            return available
        path = os.path.dirname(path)


def available_memory():
    """Bytes of memory this process can still allocate, or None if unknown."""
    available = None
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    available = int(line.split()[1]) * 1024
                    break
    except OSError:
        try:
            import psutil
            available = psutil.virtual_memory().available
        except ImportError:
            pass
    cgroup = _cgroup_available_memory()
    if cgroup is not None:
        available = cgroup if available is None else min(available, cgroup)
    return available


def device_available_memory(device):
    """Bytes free on `device`: device memory for accelerators, host memory for the CPU."""
    if device.platform != 'cpu':
        try:
            stats = device.memory_stats()
            return stats['bytes_limit'] - stats['bytes_in_use']
        except Exception:
            return None
    return available_memory()


def release_memory():
    """Free unreferenced Python objects and return the C heap's unused memory to the OS.

    XLA's compilation and CPU execution leave large freed blocks that glibc keeps
    for reuse, which otherwise count against the memory available to the process.
    """
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError):
        # Not glibc, e.g. macOS
        pass


def _temp_bytes(compiled):
    """Temporary memory an AOT-compiled function needs per call, or None if the backend does not say."""
    try:
        return compiled.memory_analysis().temp_size_in_bytes
    except Exception:
        return None


def sparsejac(fun,difffunc,argnums, forward, maxchunksize=MAX_JAC_CHUNK):
    """Construct a function returning the Jacobian of `fun` as a scipy sparse matrix.

    In forward mode the Jacobian is built from Jacobian-vector products, evaluating
    up to `maxchunksize` columns at a time. Each column needs its own copy of the
    model's intermediate arrays, so the number of columns per chunk is reduced to
    fit in the available memory.
    """
    if len(argnums)>1: raise NotImplementedError('Sparse jacobians differentiated w.r.t. multiple arguments have not been implemented')
    diffargidx=argnums[0]

    def sparsejacconstruct(*args,**kwargs):

        numout=jax.eval_shape( (lambda x: fun(*args[:diffargidx],x,*args[diffargidx+1:],**kwargs)),args[diffargidx]).shape
        shapein=args[diffargidx].shape

        if len(numout)>1 or len(shapein)>1: raise NotImplementedError('Jacobians of non-vectors is not implemented')
        jshape=(numout[0],shapein[0])
        localdiff=difffunc

        rangefunc= trange if usetqdm else range
        if forward:
            matrixproduct = jax.jit( jax.vmap(lambda vec: difffunc(vec,*args,**kwargs)) )
            tangents = lambda start, size: one_hot(jnp.arange(start, start+size), jshape[1])
            diffchunksize = min(maxchunksize, jshape[1])
            # Compiled ahead of time so the memory each column needs is known before running it
            compiled = matrixproduct.lower(tangents(0, 1)).compile()
            percolumn = _temp_bytes(compiled)
            release_memory()
            available = device_available_memory(jax.devices()[0])
            if percolumn and available:
                diffchunksize = int(min(diffchunksize, max(1,
                    JAC_CHUNK_MEMORY_FRACTION * available // percolumn)))
                log.info(f'Computing {jshape[0]} x {jshape[1]} Jacobian {diffchunksize} columns at a time '
                         f'({percolumn/1e9:.2f} GB per column, {available/1e9:.1f} GB available)')
            if diffchunksize > 1:
                del compiled
                release_memory()
                compiled = matrixproduct.lower(tangents(0, diffchunksize)).compile()
                release_memory()
            blocks = []
            for i in rangefunc(-(-jshape[1] // diffchunksize)):
                start = i*diffchunksize
                # Tangents past the last column are zero, and their columns are dropped
                block = np.asarray(compiled(tangents(start, diffchunksize)))[:jshape[1]-start]
                blocks.append(scisparse.csc_matrix(block.T))
                del block
                if i % 10 == 9:
                    release_memory()
            del compiled
            release_memory()
            jac = scisparse.hstack(blocks, format='csc')
            del blocks
            release_memory()
            return jac
        else:
            return sparse.bcoo_concatenate([sparse.BCOO.fromdense(
                    localdiff(jnp.zeros(jshape[0]).at[i].set(1) ,*args,**kwargs)
                ).reshape(1,jshape[1])
                                     for i in (rangefunc(jshape[0]))],dimension=0)
    return sparsejacconstruct

def wrapjvpmultipleargs(fun,argnums):
    if len(argnums)>1: raise NotImplementedError('Wrapped jacobian-vector products differentiated w.r.t. multiple arguments have not been implemented')
    diffargidx=argnums[0]
    return lambda vec, *args,**kwargs: jax.jvp(
        lambda x: fun(*args[:diffargidx],x,*args[diffargidx+1:],**kwargs)

                     ,[args[diffargidx]], [vec])[1]

def wrapvjpmultipleargs(fun,argnums):
    if len(argnums)>1: raise NotImplementedError('Wrapped vector-jacobian products differentiated w.r.t. multiple arguments have not been implemented')
    diffargidx=argnums[0]
    return lambda vec, *args,**kwargs: jax.vjp(
        lambda x: fun(*args[:diffargidx],x,*args[diffargidx+1:],**kwargs)

                     ,args[diffargidx])[1](vec)[0]
    

def jaxoptions(fun,static_argnums=None,static_argnames=None,diff_argnum=0, jitdefault=False):
    blank=lambda x,*args,**kwargs: x
    bools=[True,False]
    gradoptions=[ 
None,'jacfwd','jacrev','jvp','vjp',
        'sparsejacfwd','sparsejacrev',
        'grad','valueandgrad'
    ]
    
    permutations={}
    for jitted in bools:
        compilefunc=(jax.jit if jitted else blank)
        for difftype in gradoptions:
            compileargs=[static_argnums,static_argnames,]
            if difftype == 'valueandgrad':
                gradfunc= jax.value_and_grad(fun,argnums=diff_argnum)
            elif difftype == 'grad':
                gradfunc= jax.grad(fun,argnums=diff_argnum)
            elif difftype == 'jacfwd':
                gradfunc= jax.jacfwd(fun,argnums=[diff_argnum] )
            elif difftype == 'jacrev':
                gradfunc= jax.jacrev(fun,argnums=[diff_argnum] )
            elif difftype == 'jvp':
                gradfunc=wrapjvpmultipleargs(fun,argnums=[diff_argnum] )
                if not (static_argnums is None): compileargs[0]=[x+1 for x in static_argnums]
            elif difftype == 'vjp':
                gradfunc=wrapvjpmultipleargs(fun,argnums=[diff_argnum] )
                if not (static_argnums is None): compileargs[0]=[x+1 for x in static_argnums]
            elif difftype == 'sparsejacfwd':
                permutations[(jitted,difftype)]= sparsejac(
                    permutations[(jitted,None)],
                    permutations[(jitted, 'jvp')],[diff_argnum],True)
                continue
            elif difftype == 'sparsejacrev':
                permutations[(jitted,difftype)]= sparsejac(
                    permutations[(jitted,None)],
                    permutations[(jitted, 'vjp')],[diff_argnum],False)
                continue
            else:  # None
                gradfunc=fun
            permutations[(jitted,difftype)]= compilefunc(gradfunc,
                    static_argnums= compileargs[0],static_argnames=compileargs[1])
            
                
    def wrapped(*args,jit=jitdefault,diff=None,**kwargs):
        if diff in ['jvp','vjp']:
            difffunction=permutations[(jit,diff)]
            return lambda vec: difffunction(vec,*args,**kwargs)
        return permutations[(jit,diff)](*args,**kwargs)
    wrapped.__doc__=fun.__doc__
    return wrapped

def sparsejaxoptions(fun,static_argnums=None,static_argnames=None,jac_argnums=[0]):
    blank=lambda x,*args,**kwargs: x
    bools=[True,False]
    permutations={(jitted,jacced,forward): (jax.jit if jitted else blank)(
            ((jax.jacfwd if forward else jax.jacrev) if jacced else blank)(sparse.sparsify(fun),argnums=jac_argnums)
        ,static_argnums= static_argnums,static_argnames=static_argnames ) for jitted in bools for jacced in bools for forward in bools}
    
    def wrapped(*args,jit=True,jac=False,forward=False,**kwargs):
        return permutations[(jit,jac,forward)](*args,**kwargs)
    wrapped.__doc__=fun.__doc__
    return wrapped
