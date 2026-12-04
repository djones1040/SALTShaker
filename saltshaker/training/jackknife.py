"""
Leave-one-group-out (jackknife) parameter shifts for linearized least squares.

Used to estimate out-of-sample uncertainties on the SALT model surfaces by
leaving out one supernova at a time, without refitting.

The residual vector r and its Jacobian J = dr/dtheta (so that chi^2 = |r|^2)
are evaluated at the best fit. Parameters are split into global ("model")
parameters, shared by all groups, and per-group parameters (e.g. x0, x1, c and
spectral recalibration of one supernova). Rows are split into

- group rows: depend on the model parameters and on one group's parameters only
  (that SN's photometry and spectra, and priors on its own parameters);
- coupling rows: depend on the parameters of several groups (e.g. the x1 mean
  and standard deviation priors);
- all other rows: depend on model parameters only (regularization, priors on
  the model surfaces).

The per-group parameters are profiled out exactly (Schur complement, with a
Woodbury update for the low-rank coupling rows), giving the effective Hessian
H_eff of the model parameters. The shift of the model parameters when group i
is removed is then, to first order (exact for a linear model without coupling
rows),

    dtheta_i = H_eff^-1 Jt_i^T (I - h_i)^-1 r_i,    h_i = Jt_i H_eff^-1 Jt_i^T

where Jt_i = (I - P_i) J_i,model is group i's model Jacobian with its own
parameter directions projected out. Coupling rows are kept in H_eff but are not
re-derived without group i.
"""

import logging

import numpy as np
from scipy import linalg
from scipy import sparse as scisparse

log = logging.getLogger(__name__)

__all__ = ["leaveoneoutgradient", "jackknifeparametershifts", "jackknifecovariance"]


def _symmetricinverse(matrix):
    """Inverse of a symmetric positive-definite matrix, with diagonal preconditioning."""
    scales = np.sqrt(np.abs(np.diag(matrix)))
    scales[scales == 0] = 1
    preconditioning = np.outer(scales, scales)
    return (
        linalg.cho_solve(
            linalg.cho_factor(matrix / preconditioning), np.identity(scales.size)
        )
        / preconditioning
    )


def _smallinverse(matrix):
    """Inverse of a small symmetric positive semi-definite block, tolerating rank deficiency."""
    try:
        return linalg.cho_solve(linalg.cho_factor(matrix), np.identity(matrix.shape[0]))
    except linalg.LinAlgError:
        return linalg.pinvh(matrix)


def leaveoneoutgradient(jt, resid, sigma, maxleverage=0.99, method="auto"):
    """
    Jt^T (I - h)^-1 r, with leverage h = Jt sigma Jt^T and its eigenvalues clipped at maxleverage.

    Parameters
    ----------
    jt : ndarray, shape (m, t)
        One group's model Jacobian with its own parameter directions projected out,
        restricted to the t model parameters it touches.
    resid : ndarray, shape (m,)
        That group's residuals.
    sigma : ndarray, shape (t, t)
        Inverse effective Hessian restricted to the same t parameters.
    maxleverage : float, optional
    method : {"auto", "residual", "parameter"}, optional
        "residual" diagonalizes the m x m leverage matrix; "parameter" works in the
        rank(Jt) <= t dimensional column space of Jt instead, using Jt = U L^T with
        U^T U = I, so that h = U (L^T sigma L) U^T. Both give the same result; "auto"
        picks the smaller of m and t.

    Returns
    -------
    gradient : ndarray, shape (t,)
    nclipped : int
        Number of leverage eigenvalues clipped at maxleverage.
    """
    m, t = jt.shape
    if method == "auto":
        method = "residual" if m <= t else "parameter"
    if method == "residual":
        leverage = jt @ sigma @ jt.T
        evals, evecs = linalg.eigh((leverage + leverage.T) / 2)
        nclipped = int((evals > maxleverage).sum())
        evals = np.clip(evals, None, maxleverage)
        return jt.T @ (evecs @ ((evecs.T @ resid) / (1 - evals))), nclipped
    elif method == "parameter":
        svals2, evecs = linalg.eigh(jt.T @ jt)
        keep = svals2 > svals2.max() * t * np.finfo(float).eps
        svals = np.sqrt(svals2[keep])
        evecs = evecs[:, keep]
        lfactor = evecs * svals  # L, so that Jt^T Jt = L L^T
        gradient = jt.T @ resid
        resid_u = (evecs.T @ gradient) / svals  # U^T r
        projected = lfactor.T @ sigma @ lfactor
        evals, q = linalg.eigh((projected + projected.T) / 2)
        nclipped = int((evals > maxleverage).sum())
        evals = np.clip(evals, None, maxleverage)
        # (I - h)^-1 = I + U Q diag(e/(1-e)) Q^T U^T, and Jt^T U = L
        return gradient + lfactor @ (q @ (evals / (1 - evals) * (q.T @ resid_u))), nclipped
    else:
        raise ValueError(f"Unknown method {method}")


def jackknifeparametershifts(
    jac, resids, modelcols, groupcols, grouprows, couplingrows=(), maxleverage=0.99
):
    """
    Model-parameter shifts from leaving out each group in turn.

    Parameters
    ----------
    jac : scipy.sparse matrix, shape (nrows, ncols)
        Jacobian of the residuals at the best fit.
    resids : ndarray, shape (nrows,)
        Residuals at the best fit.
    modelcols : array of int
        Columns of jac for the model (global) parameters.
    groupcols : list of arrays of int
        For each group, the columns of jac for that group's own parameters.
    grouprows : list of arrays of int
        For each group, the rows of jac that belong to it.
    couplingrows : array of int, optional
        Rows that depend on the parameters of more than one group.
    maxleverage : float, optional
        Eigenvalues of each group's leverage matrix h_i are clipped to this
        value, so a group that alone determines some direction gives a large
        but finite shift.

    Returns
    -------
    shifts : ndarray, shape (ngroups, len(modelcols))
        Change in the model parameters when each group is left out.
    heff : ndarray, shape (len(modelcols), len(modelcols))
        Effective Hessian of the model parameters, group parameters profiled out.
    influence : ndarray, shape (ngroups,)
        shifts[i]^T heff shifts[i]: the change in chi^2 of the other groups'
        fit when group i is removed, a Cook's-distance-like measure.
    nclipped : int
        Number of leverage eigenvalues clipped at maxleverage.
    """
    jac = scisparse.csr_matrix(jac)
    resids = np.asarray(resids, dtype=float)
    modelcols = np.asarray(modelcols, dtype=int)
    couplingrows = np.asarray(couplingrows, dtype=int)
    ngroups = len(groupcols)
    nmodel = modelcols.size

    jacmodel = jac[:, modelcols].tocsr()
    jacmodelcsc = jacmodel.tocsc()

    # Effective Hessian: H_MM - H_SM^T (D + U^T U)^-1 H_SM, where D is block diagonal over
    # groups, U are the coupling rows restricted to group columns, and
    # H_SM = Q + U^T V, with Q_i = A_i^T B_i and V the coupling rows restricted to model columns
    heff = (jacmodelcsc.T @ jacmodelcsc).toarray()

    allgroupcols = np.concatenate([np.asarray(c, dtype=int) for c in groupcols])
    ncoupling = couplingrows.size
    if ncoupling:
        u = jac[couplingrows][:, allgroupcols].toarray()
        v = jacmodel[couplingrows].toarray()
        z = np.zeros_like(u)  # U D^-1
        zq = np.zeros((ncoupling, nmodel))  # U D^-1 Q
    groupoffsets = np.cumsum([0] + [len(c) for c in groupcols])

    cache = []
    for i in range(ngroups):
        rows = np.asarray(grouprows[i], dtype=int)
        a = jac[rows][:, np.asarray(groupcols[i], dtype=int)].toarray()
        b = jacmodel[rows]
        touched = np.unique(b.indices)
        b = b[:, touched].toarray()
        dinv = _smallinverse(a.T @ a)
        q = a.T @ b
        heff[np.ix_(touched, touched)] -= q.T @ dinv @ q
        if ncoupling:
            sl = slice(groupoffsets[i], groupoffsets[i + 1])
            z[:, sl] = u[:, sl] @ dinv
            zq[:, touched] += z[:, sl] @ q
        cache.append((rows, touched, a, b, dinv))

    if ncoupling:
        g0 = z @ u.T
        w = zq.T  # Q^T D^-1 U^T
        heff -= w @ v + v.T @ w.T + v.T @ g0 @ v
        wt = w + v.T @ g0
        heff += wt @ linalg.solve(np.identity(ncoupling) + g0, wt.T, assume_a="pos")

    heff = (heff + heff.T) / 2
    sigma = _symmetricinverse(heff)

    shifts = np.empty((ngroups, nmodel))
    influence = np.empty(ngroups)
    nclipped = 0
    for i, (rows, touched, a, b, dinv) in enumerate(cache):
        # Project out the group's own parameter directions
        jt = b - a @ (dinv @ (a.T @ b))
        sigmatouched = sigma[np.ix_(touched, touched)]
        gradient, clipped = leaveoneoutgradient(jt, resids[rows], sigmatouched, maxleverage)
        nclipped += clipped
        shifts[i] = sigma[:, touched] @ gradient
        influence[i] = gradient @ sigmatouched @ gradient
    return shifts, heff, influence, nclipped


def jackknifecovariance(shifts):
    """
    Jackknife covariance from leave-one-out shifts.

    Parameters
    ----------
    shifts : ndarray, shape (ngroups, nparams)

    Returns
    -------
    ndarray, shape (nparams, nparams)
        (N-1)/N * sum_i (shift_i - mean)(shift_i - mean)^T
    """
    n = shifts.shape[0]
    centered = shifts - shifts.mean(axis=0)
    return (n - 1) / n * (centered.T @ centered)
