"""Small, replayable Conv3 representation controls; no Wang or observer fitting.

All designs use the same causal cumulative first events and fixed visual-TRAIN
RMS. The linear control removes the Fourier map, not temporal accumulation.
"""
from __future__ import annotations

import time
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.sparse.linalg import lsmr
from .cumulative_kernel import frequencies, project_prefixes, anchored_features


def nested_frequencies(features, dimensions):
    if dimensions not in (128, 256, 512):
        raise ValueError('Registered RFF output dimensions are 128, 256, 512')
    old = frequencies(features, 128, seed=0)
    count = dimensions // 2
    if count <= 128:
        return old[:, :count].copy()
    extra = np.random.default_rng(7919).standard_normal((features, count-128))
    return np.concatenate((old, extra), axis=1)


def design(times, indices, inverse, dimensions, gamma, prefixes=tuple(range(1, 31))):
    ids = np.asarray(indices, dtype=int)
    inverse = np.asarray(inverse)
    prefixes = tuple(prefixes)
    if (times.shape[1] != len(inverse) or not prefixes or
            tuple(sorted(set(prefixes))) != prefixes or prefixes[0] < 1 or prefixes[-1] > 30):
        raise ValueError('Aligned features and ordered causal prefixes required')
    if dimensions:
        omega = nested_frequencies(len(inverse), dimensions)
        p = project_prefixes(times, ids, inverse, omega, prefixes)
        return anchored_features(p, gamma).reshape(len(ids)*len(prefixes), dimensions)
    running = sparse.csr_matrix((len(ids), len(inverse)), dtype=float)
    blocks = []
    for t in range(30):
        running = running + times[ids*30+t]
        if t+1 in prefixes:
            blocks.append(running.multiply(inverse).tocsr())
    # Stack time-major blocks, then restore sample-major/time-minor row order.
    x = sparse.vstack(blocks, format='csr')
    order = (np.arange(len(ids))[:, None] + np.arange(len(prefixes))*len(ids)).ravel()
    return x[order]


def ridge(x, targets, alpha, *, prior=None, row_weights=None):
    """Weighted mean squared loss; direct and sparse solvers share the objective."""
    targets = np.asarray(targets, float)
    prior = np.zeros((x.shape[1], targets.shape[1])) if prior is None else np.asarray(prior, float)
    mass = np.full(x.shape[0], 1/x.shape[0]) if row_weights is None else np.asarray(row_weights, float)
    if (targets.shape[0] != x.shape[0] or prior.shape != (x.shape[1], targets.shape[1])
            or mass.shape != (x.shape[0],) or not np.isclose(mass.sum(), 1)
            or np.any(mass < 0) or not np.isfinite(alpha) or alpha <= 0):
        raise ValueError('Aligned weighted mean-loss Ridge required')
    start = time.perf_counter()
    right = np.asarray(x.T @ (mass[:, None]*targets)) + alpha*prior
    if sparse.issparse(x):
        a = x.multiply(np.sqrt(mass)[:, None]).tocsr()
        residual_target = targets - np.asarray(x @ prior)
        columns, stops = [], []
        for c in range(targets.shape[1]):
            fit = lsmr(a, np.sqrt(mass)*residual_target[:, c], damp=np.sqrt(alpha),
                       atol=1e-11, btol=1e-11, maxiter=2000)
            columns.append(prior[:, c]+fit[0]); stops.append(int(fit[1]))
        w = np.stack(columns, axis=1)
        solver_success = all(s in (0, 1, 2, 4, 5) for s in stops)
    else:
        system = x.T @ (mass[:, None]*x) + alpha*np.eye(x.shape[1])
        w = solve(system, right, assume_a='pos'); solver_success = True; stops = []
    residual = np.asarray(x.T @ (mass[:, None]*(x @ w-targets))) + alpha*(w-prior)
    relative = float(np.linalg.norm(residual)/max(np.linalg.norm(right), 1e-15))
    valid = bool(solver_success and np.isfinite(w).all() and relative <= 1e-8)
    return w, dict(status='converged' if valid else 'invalid_normal_equations',
                   relative_residual=relative, solver_stops=stops,
                   wall_seconds=time.perf_counter()-start)


def fractional_loss_gradient(w, x, counts, prior, alpha, lengths):
    k = counts.shape[1]
    w = np.asarray(w).reshape(prior.shape)
    z = np.asarray(x @ w).reshape(len(counts), len(lengths), k)
    s = np.sum(np.maximum(z, 0)*lengths[None, :, None], axis=1)
    eps = 1e-9
    den = s.sum(axis=1)+k*eps
    value = -float(np.sum(counts*(np.log(s+eps)-np.log(den)[:, None])))
    delta = w-prior
    value += alpha*float(np.sum(delta**2))
    ds = counts.sum(axis=1)[:, None]/den[:, None]-counts/(s+eps)
    dz = ds[:, None, :]*lengths[None, :, None]*(z > 0)
    gradient = np.asarray(x.T @ dz.reshape(-1, k))+2*alpha*delta
    return value, gradient


def fit_fractional(x, counts, prior, alpha, lengths, *, seconds=120):
    """Same fractional-choice CE/prior as the incumbent; strict common guards."""
    counts = np.asarray(counts, float)
    selected = np.flatnonzero(counts.sum(axis=1) > 0)
    nt = len(lengths)
    ids = (selected[:, None]*nt+np.arange(nt)).ravel()
    train_x = x[ids]
    c = counts[selected].copy(); c /= c.sum()
    prefix = np.array((5, 10, 15, 20, 25, 30))-1
    warm_x = train_x[(np.arange(len(selected))[:, None]*nt+prefix).ravel()]
    mass = c.sum(axis=1)
    warm, warm_record = ridge(warm_x, np.repeat(c/mass[:, None], 6, axis=0), alpha,
                              prior=prior, row_weights=np.repeat(mass/6, 6))
    if warm_record['status'] != 'converged':
        return None, dict(status='invalid_warm_fit', warm=warm_record)
    start = time.perf_counter(); initial, _ = fractional_loss_gradient(warm, train_x, c, prior, alpha, lengths)
    def fun(flat):
        if time.perf_counter()-start > seconds:
            raise TimeoutError('Per-attempt observation/save watchdog')
        loss, grad = fractional_loss_gradient(flat, train_x, c, prior, alpha, lengths)
        return loss, grad.ravel()
    try:
        fit = minimize(fun, warm.ravel(), jac=True, method='L-BFGS-B',
                       options=dict(ftol=1e-14, gtol=1e-7, maxiter=2000, maxls=50))
        w = fit.x.reshape(prior.shape)
        loss, grad = fractional_loss_gradient(w, train_x, c, prior, alpha, lengths)
        norm = float(np.max(np.abs(grad)))
        valid = bool(fit.success and np.isfinite(w).all() and np.isfinite(loss)
                     and loss <= initial+1e-12 and norm <= 1e-4)
        return w, dict(status='converged' if valid else 'invalid_nonconverged_or_worse',
                       initial_loss=initial, loss=loss, gradient_inf=norm,
                       solver_success=bool(fit.success), message=str(fit.message),
                       iterations=int(fit.nit), warm=warm_record,
                       wall_seconds=time.perf_counter()-start)
    except TimeoutError as exc:
        return None, dict(status='deadline', error=str(exc), warm=warm_record,
                          wall_seconds=time.perf_counter()-start)
