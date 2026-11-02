"""Fit the actual rectified/integrated evidence diagnostic to human TRAIN.

Normalized class evidence is used solely in the supervised objective. The
learned time-varying head output remains unnormalized sensory evidence.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import minimize

EPSILON = 1e-9


def loss_gradient(weights, phi, counts, prior, alpha, lengths):
    """Balanced fractional-label crossentropy plus a fixed visual-head prior."""
    weights = np.asarray(weights).reshape(prior.shape)
    z = np.asarray(phi) @ weights
    active = z > 0
    s = np.sum(np.maximum(z, 0.) * lengths[None, :, None], axis=1)
    mass = counts.sum(axis=1)
    denominator = s.sum(axis=1) + counts.shape[1]*EPSILON
    logp = np.log(s+EPSILON) - np.log(denominator)[:, None]
    delta = weights-prior
    value = -float(np.sum(counts*logp)) + alpha*float(np.sum(delta**2))
    ds = mass[:, None]/denominator[:, None] - counts/(s+EPSILON)
    dz = ds[:, None, :]*lengths[None, :, None]*active
    gradient = np.asarray(phi).reshape(-1, phi.shape[2]).T @ dz.reshape(-1, counts.shape[1])
    gradient += 2*alpha*delta
    return value, gradient


def crossentropy(weights, phi, counts, lengths):
    z = np.asarray(phi) @ weights
    s = np.sum(np.maximum(z, 0.) * lengths[None, :, None], axis=1)
    logp = np.log(s+EPSILON)-np.log(s.sum(axis=1)+counts.shape[1]*EPSILON)[:, None]
    return -float(np.sum(counts*logp)/counts.sum())


def fit(phi, counts, prior, warm_start, alpha, lengths, *, seconds=30.):
    phi, counts, prior, warm_start = map(np.asarray, (phi, counts, prior, warm_start))
    lengths = np.asarray(lengths, dtype=float)
    if (phi.ndim != 3 or counts.ndim != 2 or counts.shape[0] != phi.shape[0]
            or prior.shape != warm_start.shape or prior.shape != (phi.shape[2], counts.shape[1])
            or lengths.shape != (phi.shape[1],) or np.any(lengths <= 0)
            or not all(np.isfinite(v).all() for v in (phi, counts, prior, warm_start, lengths))
            or np.any(counts < 0) or counts.sum() <= 0 or not np.isfinite(alpha) or alpha <= 0
            or not np.isfinite(seconds) or seconds <= 0):
        raise ValueError('Finite aligned frozen features, TRAIN counts, prior and warm head required')
    selected = np.flatnonzero(counts.sum(axis=1) > 0)
    x = np.asarray(phi[selected], dtype=float)
    c = np.asarray(counts[selected], dtype=float); c /= c.sum()
    tick = time.monotonic(); deadline = tick+seconds
    first, _ = loss_gradient(warm_start, x, c, prior, alpha, lengths)
    calls = 0
    def fun(flat):
        nonlocal calls
        if time.monotonic() >= deadline:
            raise TimeoutError('Human bridge likelihood attempt watchdog')
        calls += 1
        value, gradient = loss_gradient(flat, x, c, prior, alpha, lengths)
        return value, gradient.ravel()
    try:
        result = minimize(fun, warm_start.ravel(), jac=True, method='L-BFGS-B',
            options=dict(maxiter=500, maxls=50, ftol=1e-11, gtol=1e-6))
        w = result.x.reshape(prior.shape)
        value, grad = loss_gradient(w, x, c, prior, alpha, lengths)
        norm = float(np.max(np.abs(grad)))
        valid = bool(result.success and np.isfinite(w).all() and np.isfinite(value)
            and value <= first+1e-12 and norm <= 1e-4)
        record = dict(status='converged' if valid else 'invalid_nonconverged_or_worse',
            alpha=float(alpha), initial_loss=first, loss=value, gradient_inf=norm,
            solver_success=bool(result.success), message=str(result.message), iterations=int(result.nit),
            evaluations=calls, process_seconds=time.monotonic()-tick, held_outcomes_used=False)
        return record, w
    except TimeoutError as exc:
        return dict(status='deadline', alpha=float(alpha), initial_loss=first, error=str(exc),
            evaluations=calls, process_seconds=time.monotonic()-tick, held_outcomes_used=False), None
