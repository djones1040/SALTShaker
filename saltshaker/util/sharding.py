"""
Fixed, stratified partitioning of the training sample into shards.

Supernovae (not individual observations) are the unit of assignment: every
light curve and spectrum of a SN lands in the same shard, since the per-SN
parameters (x0, x1, c, spectral recalibration) must be fit from that SN's data
alone.

Functions
---------
assignshards
    Assign every SN to one of ``nshards`` shards, stratified and balanced by
    data volume.
validationshardids
    Shard ids that play the validation role in a cross-validation fold.
nfolds
    Number of disjoint validation folds a shard layout supports.
shardreport
    Per-shard summary table (SN count, photometric and spectroscopic points).
"""

import logging
from collections import defaultdict

import numpy as np

log = logging.getLogger(__name__)

__all__ = [
    "assignshards",
    "validationshardids",
    "nfolds",
    "trainingshardids",
    "datavolume",
    "npoints",
    "snstratum",
    "shardreport",
]

_validstrata = {"survey", "specrichness", "redshift"}


def npoints(obs):
    """Number of real data points of one light curve or spectrum (zero-padding excluded)."""
    return len(obs) - int(getattr(obs, "padding", 0) or 0)


def nphotpoints(sn):
    return sum(npoints(lc) for lc in sn.photdata.values())


def nspecpoints(sn):
    return sum(npoints(spec) for spec in sn.specdata.values())


def datavolume(sn):
    """Number of data points of a SN: photometric points plus spectral pixels."""
    return nphotpoints(sn) + nspecpoints(sn)


def _specrichness(sn):
    nspectra = len(sn.specdata)
    if nspectra == 0:
        return "0"
    elif nspectra <= 2:
        return "1-2"
    else:
        return "3+"


def snstratum(sn, strata, redshiftbins=None):
    """Tuple identifying the stratum of a SN, given the requested strata names."""
    key = []
    for stratum in strata:
        if stratum == "survey":
            key += [str(sn.survey)]
        elif stratum == "specrichness":
            key += [_specrichness(sn)]
        elif stratum == "redshift":
            key += [int(np.digitize(sn.zHelio, redshiftbins))]
        else:
            raise ValueError(
                f"Unknown shard stratum {stratum}, valid options are {_validstrata}"
            )
    return tuple(key)


def parsestrata(strata):
    """Accept either a comma separated string or a list of stratum names."""
    if strata is None:
        return []
    if isinstance(strata, str):
        strata = strata.split(",")
    strata = [x.strip() for x in strata if len(x.strip())]
    for x in strata:
        if x not in _validstrata:
            raise ValueError(
                f"Unknown shard stratum {x}, valid options are {_validstrata}"
            )
    return strata


def nfolds(nshards, nvalidation):
    """Number of disjoint validation folds the shards support (``nshards // nvalidation``)."""
    if nshards <= 1 or nvalidation <= 0:
        return 1
    return nshards // nvalidation


def validationshardids(nshards, nvalidation, fold=0):
    """
    Shard ids that play the validation role in cross-validation fold ``fold``.

    Fold 0 holds out the last ``nvalidation`` shards; each later fold holds out
    the ``nvalidation`` shards before those of the previous fold, so folds
    ``0 .. nfolds(nshards, nvalidation) - 1`` hold out disjoint sets of shards
    and, when ``nvalidation`` divides ``nshards``, every shard exactly once.
    E.g. 5 shards, 1 validation shard: folds 0..4 hold out shards 4, 3, 2, 1, 0.
    """
    if nvalidation < 0 or (nvalidation >= nshards and nshards > 1):
        raise ValueError(
            f"Need 0 <= nvalidationshards < nshards (got {nvalidation} of {nshards})"
        )
    if nshards <= 1 or nvalidation == 0:
        return ()
    nf = nfolds(nshards, nvalidation)
    if not 0 <= fold < nf:
        raise ValueError(
            f"validationfold must be in [0, {nf}) for {nshards} shards with "
            f"{nvalidation} validation shard(s) (got {fold})"
        )
    start = nshards - (fold + 1) * nvalidation
    return tuple(range(start, start + nvalidation))


def trainingshardids(nshards, nvalidation, fold=0):
    validation = validationshardids(nshards, nvalidation, fold)
    return tuple(i for i in range(max(nshards, 1)) if i not in validation)


def assignshards(datadict, nshards, nvalidation=0, seed=0, strata=("survey", "specrichness"),
                 nredshiftbins=3):
    """
    Assign each SN to a shard.

    Within each stratum, SNe are shuffled with a fixed seed and then assigned
    greedily: each SN goes to the shard with the fewest members of its stratum
    so far, ties broken by the fewest total data points so far. This keeps every
    stratum represented in every shard when its size permits, and balances
    data volume (cost and statistical weight) across shards.

    Parameters
    ----------
    datadict : dict
        SNID -> SN object (anything with ``photdata``, ``specdata``, ``survey``,
        ``zHelio``).
    nshards : int
        Number of shards; ``nshards <= 1`` puts every SN in shard 0.
    nvalidation : int
        Number of validation shards (only validated, not used here beyond
        argument checking).
    seed : int
        Seed for the within-stratum shuffle.
    strata : sequence of str or comma separated str
        Any of ``survey``, ``specrichness``, ``redshift``.
    nredshiftbins : int
        Number of redshift quantile bins if ``redshift`` is a stratum.

    Returns
    -------
    dict
        SNID -> shard id (int).
    """
    validationshardids(nshards, nvalidation)
    snids = list(datadict.keys())
    if nshards <= 1:
        return {snid: 0 for snid in snids}

    strata = parsestrata(strata)
    redshiftbins = None
    if "redshift" in strata:
        z = np.array([datadict[snid].zHelio for snid in snids])
        redshiftbins = np.quantile(z, np.linspace(0, 1, nredshiftbins + 1)[1:-1])

    bystratum = defaultdict(list)
    for snid in snids:
        bystratum[snstratum(datadict[snid], strata, redshiftbins)].append(snid)

    rng = np.random.default_rng(seed)
    shardpoints = np.zeros(nshards)
    assignment = {}
    # Sorted for reproducibility independent of dict ordering
    for stratum in sorted(bystratum.keys()):
        members = sorted(bystratum[stratum])
        members = [members[i] for i in rng.permutation(len(members))]
        stratumcounts = np.zeros(nshards)
        for snid in members:
            shard = min(range(nshards), key=lambda s: (stratumcounts[s], shardpoints[s], s))
            assignment[snid] = shard
            stratumcounts[shard] += 1
            shardpoints[shard] += datavolume(datadict[snid])
    return {snid: assignment[snid] for snid in snids}


def shardreport(datadict, assignment, validation=(), neffbyshard=None, neffregions=None):
    """
    Summarize a shard assignment.

    Parameters
    ----------
    datadict : dict
        SNID -> SN object.
    assignment : dict
        SNID -> shard id.
    validation : sequence of int
        Validation shard ids (for labelling).
    neffbyshard : dict, optional
        shard -> 2D array of raw effective points on the regularization grid.
    neffregions : list of (name, mask), optional
        Named boolean masks on the regularization grid, used to sum
        ``neffbyshard`` by phase/wavelength region.

    Returns
    -------
    list of dict
        One row per shard.
    """
    shards = sorted(set(assignment.values()))
    rows = []
    for shard in shards:
        sns = [datadict[snid] for snid, s in assignment.items() if s == shard]
        row = {
            "shard": shard,
            "role": "validation" if shard in validation else "training",
            "nsn": len(sns),
            "nphot": int(sum(nphotpoints(sn) for sn in sns)),
            "nspectra": int(sum(len(sn.specdata) for sn in sns)),
            "nspec": int(sum(nspecpoints(sn) for sn in sns)),
        }
        if neffbyshard is not None and neffregions is not None:
            for name, mask in neffregions:
                row[f"neff_{name}"] = float(np.asarray(neffbyshard[shard])[mask].sum())
        rows.append(row)
    return rows


def formatshardreport(rows):
    """Render the rows of :func:`shardreport` as a fixed-width text table."""
    if not rows:
        return ""
    keys = list(rows[0].keys())
    widths = {k: max(len(k), *(len(_fmt(r[k])) for r in rows)) for k in keys}
    lines = ["  ".join(k.ljust(widths[k]) for k in keys)]
    for r in rows:
        lines.append("  ".join(_fmt(r[k]).ljust(widths[k]) for k in keys))
    return "\n".join(lines)


def _fmt(x):
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)
