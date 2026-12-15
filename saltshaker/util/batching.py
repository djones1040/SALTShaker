"""
Data batching utilities for JAX-based training.

This module provides functions to batch training data for efficient use with
JAX's vmap (vectorized map) operations. Data is grouped by size and zero-padded
to enable vectorized computation across batches.

Functions
---------
optimizepaddingsizes
    Determine optimal padding sizes to minimize memory usage.
stackbcoo
    Stack sparse arrays along a new batch axis.
batchdatabysize
    Divide data into batches grouped by size for vmap.
walkargumenttree
    Helper to determine which arguments should be mapped.
batchedmodelfunctions
    Wrap a function to operate over batched data with vmap.
"""

from saltshaker.training import datamodels
import jax
from jax import numpy as jnp
from jax.experimental import sparse
import numpy as np

from scipy import optimize, stats

import warnings
import logging
import os

log = logging.getLogger(__name__)


def _get_device_list():
    """Get available JAX devices, respecting SALTSHAKER_NUM_GPUS env var."""
    platform = os.environ.get('SALTSHAKER_JAX_PLATFORM', 'cpu')
    if platform == 'gpu':
        try:
            devices = jax.devices('gpu')
            max_gpus = int(os.environ.get('SALTSHAKER_NUM_GPUS', len(devices)))
            devices = devices[:max_gpus]
            if devices:
                log.info(f"Using {len(devices)} GPU(s): {[d.id for d in devices]}")
                return devices
        except RuntimeError:
            pass
    return jax.devices('cpu')[:1]


# Whether to use gradient checkpointing (remat) to reduce GPU memory.
# Set SALTSHAKER_GRADIENT_CHECKPOINT=1 to enable.
_USE_GRADIENT_CHECKPOINT = os.environ.get('SALTSHAKER_GRADIENT_CHECKPOINT', '0') == '1'


def optimizepaddingsizes(numbatches, datasizes):
    """Given a set of the sizes of batches of data, and a number of batches to divide them into, each of which is zero-padded, determine the zero-paddings that will minimize the additional space required to store the results"""

    # Transform a set of n-1 unconstrained parameters into n+1 bin edges, starting at 0 and monotonically increasing to 1
    def parstobins(pars, largest):
        # Probably a better transform to use here!
        pars = np.abs(pars)
        pars = np.concatenate([[0], pars, [1.0]])
        bins = np.cumsum(pars / pars.sum())
        bins *= largest
        bins[-1] += 0.1
        return bins

    # Define the loss function to be used here: defined here as just the space required to store the result
    def loss(pars):  #    binlocs=[14,60]
        bins = parstobins(pars, max(datasizes))
        spacerequired = stats.binned_statistic(
            datasizes, datasizes, statistic="count", bins=bins
        ).statistic * np.floor(bins[1:])
        return spacerequired.sum()

    ndim = numbatches - 1

    # Integer programming doesn't seem to have a particularly easy implementation in python
    # I use Nelder-Mead method since it doesn't use gradients, and it gets reasonable results
    # Starting vertices are chosen based on a fixed rng seed to eliminate reproducibility error
    vertices = np.random.default_rng(seed=13241245642435).random(size=(ndim + 1, ndim))
    result = optimize.minimize(
        loss, [0] * ndim, method="Nelder-Mead", options={"initial_simplex": vertices}
    )
    pars = result.x
    bins = parstobins(pars, max(datasizes))
    padsizes = stats.binned_statistic(
        datasizes,
        datasizes,
        statistic=lambda x: x.max() if x.size > 0 else 0,
        bins=bins,
    ).statistic
    padsizes[np.isnan(padsizes)] = 0
    padsizes = padsizes.astype(int)
    finalspacecost = (
        stats.binned_statistic(
            datasizes, datasizes, statistic="count", bins=bins
        ).statistic
        * padsizes
    ).sum()
    padsizes = padsizes[np.nonzero(padsizes)]
    return padsizes, sum(datasizes) / finalspacecost


def stackbcoo(mats):
    """Stack BCOO arrays along a new batch axis for use with vmap.

    Equivalent to reshaping each array and calling bcoo_concatenate, but padded
    in numpy, since JAX would compile its operations for each distinct nse.

    Parameters
    ----------
    mats : list of jax.experimental.sparse.BCOO
        Arrays of the same number of dimensions, each with n_batch=0 and
        n_dense=0. Each is zero-padded to the largest size along every axis.

    Returns
    -------
    jax.experimental.sparse.BCOO
        Array with n_batch=1, and shape (len(mats), *shape), where shape is the
        largest size along each axis.
    """
    if len({x.ndim for x in mats}) > 1:
        raise ValueError(
            f"Sparse arrays in a batch must have the same number of dimensions: {[x.shape for x in mats]}"
        )
    shape = tuple(int(n) for n in np.max([x.shape for x in mats], axis=0))
    nse = max(x.nse for x in mats)
    data = np.zeros((len(mats), nse), dtype=mats[0].data.dtype)
    # Unused entries take out-of-bounds indices, matching JAX's convention for padding
    indices = np.full(
        (len(mats), nse, len(shape)),
        np.array(shape, dtype=mats[0].indices.dtype),
    )
    for i, x in enumerate(mats):
        data[i, : x.nse] = np.asarray(x.data)
        indices[i, : x.nse] = np.asarray(x.indices)
    return sparse.BCOO((data, indices), shape=(len(mats), *shape))


def batchdatabysize(data):
    """Given a set of data, divide them into batches each of a fixed size,
    for easy use with jax's batching methods. Quantities that are marked as
    'mapped' by their objects will be turned into arrays, otherwise the values
    are tested for equality and given as unmapped objects.

    Parameters
    ----------
    data : list
        List of modeledtrainingdata objects to batch.
    """
    batcheddata = {}

    for x in data:
        # determine length of each piece of data
        key = len(x)
        # assign data to an appropriate entry in dictionary based on length
        if key in batcheddata:
            batcheddata[key] += [x]
        else:
            batcheddata[key] = [x]

    # Given a batch of data, unpacks it and stacks it along the first axis for use with jax's vmap method
    def repackforvmap(data):
        __ismapped__ = data[0].__ismapped__
        # Given n data with m attributes, this yields an n x m list of lists
        unpacked = [x.unpack() for x in data]

        # Want to convert that into an m-element list of n-element arrays or single values
        for j, varname in enumerate(data[0].__slots__):

            vals = [(unpacked[i][j]) for i in range(len(unpacked))]
            # If it's a sparse array, concatenate along new "batched" axis for use with vmap
            if isinstance(vals[0], sparse.BCOO):
                yield stackbcoo(vals)
            else:
                if not (varname in __ismapped__):
                    # If an attribute is not to be mapped over, the single value is set
                    # Verify that it is the same for all elements in the batch
                    def values_equal(v1, v2):
                        """Compare two values for equality, handling arrays, tuples, and objects."""
                        if v1 is v2:
                            return True
                        try:
                            if isinstance(v1, np.ndarray) and isinstance(v2, np.ndarray):
                                return np.array_equal(v1, v2)
                            if isinstance(v1, (tuple, list)) and isinstance(v2, (tuple, list)):
                                if len(v1) != len(v2):
                                    return False
                                return all(values_equal(a, b) for a, b in zip(v1, v2))
                            return v1 == v2
                        except (ValueError, TypeError):
                            return v1 is v2

                    # Only the first object's value is passed to the batched
                    # function, so a differing value would silently be wrong
                    # for every other object in the batch
                    if not all(values_equal(vals[0], v) for v in vals[1:]):
                        raise ValueError(
                            f"Unmapped quantity '{varname}' of {type(data[0]).__name__} "
                            f"differs between objects in a batch (shapes "
                            f"{[np.shape(v) for v in vals]}); declare it in __ismapped__"
                        )
                    yield vals[0]
                else:
                    # If an attribute is to be mapped over, the values are stacked along the first axis
                    # Ensures dimensionality is correct
                    yield np.atleast_1d(np.stack(vals, axis=0))

    for x in batcheddata.values():
        yield list(repackforvmap(x))


def walkargumenttree(x, targetsize, ncalls=0):
    """Walks argument trees checking for whether the first axis of each leaf matches the size of the mapped axes; if so return 0, otherwise None"""
    if isinstance(x, dict):
        return {
            key: walkargumenttree(val, targetsize, ncalls + 1) for key, val in x.items()
        }
    elif hasattr(x, "shape"):
        if len(x.shape) > 0 and x.shape[0] == targetsize:
            return 0
        else:
            return None
    elif hasattr(x, "__len__"):
        if len(x) == targetsize and ncalls > 0:
            return 0
        else:
            return type(x)(walkargumenttree(y, targetsize, ncalls + 1) for y in x)
    else:
        return None


def batchedmodelfunctions(function, batcheddata, dtype, flatten=False, sum=False):
    """Constructor function to map a function that takes a modeledtrainingdata object as first arg and a SALTparameters object as second arg over batched, zero-padded data.

    When multiple GPUs are available (SALTSHAKER_JAX_PLATFORM=gpu), batches are
    distributed across devices for parallel evaluation. Each GPU processes a
    subset of the SN batches independently, and results are gathered on the
    first device.
    """
    if issubclass(dtype, datamodels.modeledtrainingdata):
        pass
    elif dtype in ["light-curves", "spectra"]:
        if dtype == "light-curves":
            dtype = datamodels.modeledtraininglightcurve
        else:
            dtype = datamodels.modeledtrainingspectrum
    else:
        raise ValueError(f"Invalid datatype {dtype}")

    batchedindexed = [
        dict(
            [
                (x, y)
                for x, y in zip(dtype.__slots__, batch)
                if x in dtype.__indexattributes__
            ]
        )
        for batch in batcheddata
    ]

    # Get available devices for multi-GPU distribution
    devices = _get_device_list()
    n_devices = len(devices)

    def vectorized(pars, *batchedargs, **batchedkwargs):
        if sum:
            result = 0
        else:
            result = []
        if len(batchedargs) == 0:
            batchedargs = [[]] * len(batcheddata)
        else:
            batchedargs = list(
                zip(
                    *[
                        x if hasattr(x, "__len__") else [x] * len(batcheddata)
                        for x in batchedargs
                    ]
                )
            )

        if (batchedkwargs) == {}:
            batchedkwargs = [{}] * len(batcheddata)
        else:
            batchedkwargs = [
                {
                    y: x[i] if hasattr(x, "__len__") else x
                    for y, x in batchedkwargs.items()
                }
                for i in range(len(batcheddata))
            ]
        for batch_idx, (batch, indexdict, args, kwargs) in enumerate(zip(
            batcheddata, batchedindexed, batchedargs, batchedkwargs
        )):

            def funpacked(lc, pars, kwargs, *args):
                lc = dtype.repack(lc)
                pars = datamodels.SALTparameters.tree_unflatten((), pars)

                return function(lc, pars, *args, **kwargs)

            #             import pdb;pdb.set_trace()
            newpars = datamodels.SALTparameters(indexdict, pars)
            parsvmapped = newpars.tree_flatten()[0]
            newargs = kwargs, *args

            # Determine which axes of the arguments correspond to the lightcurve data
            targetsize = indexdict["ix0"].size
            # The batched data has prenoted which arguments are to be mapped over; otherwise need to attempt to determine it programatically
            #             try:
            for y, x in zip(batch, dtype.__slots__):
                if not (x in dtype.__ismapped__) and not x == "uniqueid":
                    try:
                        if y.shape[0] == targetsize:
                            log.critical(
                                f"Possible conflict in index mapping, ensure {x} is declared in datamodels as a mapped argument"
                            )
                    except:
                        pass

            # JAX maps only numeric arrays, so string fields such as uniqueid stay out of the call
            numeric = [not (hasattr(y, "dtype") and y.dtype.kind in "US") for y in batch]
            batch = type(batch)(y if keep else None for y, keep in zip(batch, numeric))
            inaxes = (
                [(0 if (x in dtype.__ismapped__ and keep) else None)
                 for x, keep in zip(dtype.__slots__, numeric)],
                newpars.mappingaxes,
                *walkargumenttree(newargs, targetsize),
            )
            # Wrap vmap with optional gradient checkpointing to reduce memory
            vmap_fn = jax.vmap(funpacked, in_axes=inaxes)
            if _USE_GRADIENT_CHECKPOINT:
                vmap_fn = jax.checkpoint(vmap_fn)

            # Multi-GPU: place batch data on assigned device
            if n_devices > 1:
                device = devices[batch_idx % n_devices]

                # Only move JAX-compatible arrays to device; skip strings/objects
                def _safe_device_put(x, dev):
                    if isinstance(x, (list, tuple)):
                        return type(x)(_safe_device_put(v, dev) for v in x)
                    elif hasattr(x, 'dtype') and x.dtype.kind in ('f', 'i', 'u', 'b', 'c'):
                        return jax.device_put(x, dev)
                    else:
                        return x
                batch_on_device = _safe_device_put(batch, device)
                pars_on_device = _safe_device_put(list(parsvmapped), device)
                args_on_device = _safe_device_put(newargs, device)
                mapped = vmap_fn(batch_on_device, pars_on_device, *args_on_device)
                # Gather result back to first device
                mapped = jax.device_put(mapped, devices[0])
            else:
                mapped = vmap_fn(batch, list(parsvmapped), *newargs)
            #             except Exception as e:
            #                 print(e)
            #                 import pdb;pdb.set_trace()
            if flatten:
                mapped = mapped.flatten()
            if sum:
                result += mapped.sum()
            else:
                result += [mapped]
        if flatten:
            return jnp.concatenate(result)
        else:
            return result

    return vectorized
