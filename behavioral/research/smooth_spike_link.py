"""A separately identified smooth, activity-gated sensory evidence model.

e_k(t) = ||phi(t)||_2 * softplus(phi(t) @ W_k).
Only the CPU training loss normalizes integrated evidence. Sensory output is
raw nonnegative evidence, not a class probability. phi is the frozen causal,
zero-anchored RFF representation of actual Conv3 first events. W alone is fit.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def evidence(phi, weights):
    x, w = np.asarray(phi), np.asarray(weights)
    if x.ndim != 3 or w.ndim != 2 or x.shape[-1] != w.shape[0] or not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError('Finite frozen causal features and shared no-intercept head required')
    amplitude = np.linalg.norm(x, axis=-1)
    return amplitude[..., None] * np.logaddexp(0., x @ w)


def loss_gradient(weights, phi, counts, prior, alpha, lengths):
    w = np.asarray(weights).reshape(prior.shape)
    x = np.asarray(phi)
    raw = x @ w
    amplitude = np.linalg.norm(x, axis=-1)
    positive = np.logaddexp(0., raw)
    total = np.sum(positive * (amplitude * lengths)[..., None], axis=1)
    mass = counts.sum(axis=1)
    denominator = total.sum(axis=1) + counts.shape[1] * 1e-9
    logp = np.log(total + 1e-9) - np.log(denominator)[:, None]
    delta = w-prior
    value = -float(np.sum(counts*logp)) + alpha*float(np.sum(delta*delta))
    ds = mass[:, None]/denominator[:, None] - counts/(total+1e-9)
    dz = ds[:, None, :] * (amplitude*lengths)[..., None] * expit(raw)
    gradient = x.reshape(-1, x.shape[-1]).T @ dz.reshape(-1, counts.shape[1]) + 2*alpha*delta
    return value, gradient


def fit(phi, counts, prior, alpha, lengths, *, seconds=120., progress=None):
    x, c, p, dt = map(np.asarray, (phi, counts, prior, lengths))
    if (x.ndim != 3 or c.ndim != 2 or c.shape[0] != len(x) or p.shape != (x.shape[-1], c.shape[1])
            or dt.shape != (x.shape[1],) or np.any(dt<=0) or np.any(c<0) or not c.sum()>0
            or alpha<=0 or seconds<=0 or not all(np.isfinite(v).all() for v in (x,c,p,dt))):
        raise ValueError('Aligned finite ownTRAIN features/targets, prior and clock required')
    ids = np.flatnonzero(c.sum(axis=1)>0)
    x, c = np.asarray(x[ids],float), np.asarray(c[ids],float)
    c = c/c.sum()
    tick, cpu = time.monotonic(), time.process_time()
    initial, _ = loss_gradient(p, x, c, p, alpha, dt)
    calls = 0; last = p.copy()
    def fun(flat):
        nonlocal calls, last
        if time.monotonic()-tick>=seconds:
            raise TimeoutError('Smooth-link attempt watchdog; save invalid iterate, never silently retry')
        calls+=1;last=flat.reshape(p.shape).copy()
        value, grad = loss_gradient(last,x,c,p,alpha,dt)
        if progress and calls%25==0:progress(dict(evaluations=calls,loss=value,gradient_inf=float(abs(grad).max())))
        return value, grad.ravel()
    try:
        result = minimize(fun,p.ravel(),method='L-BFGS-B',jac=True,
            options=dict(maxiter=2000,maxls=50,ftol=1e-14,gtol=1e-7))
        last = result.x.reshape(p.shape)
        loss, gradient = loss_gradient(last,x,c,p,alpha,dt)
        norm = float(abs(gradient).max())
        valid = bool(result.success and np.isfinite(last).all() and np.isfinite(loss)
                     and loss<=initial+1e-12 and norm<=1e-4)
        record = dict(status='converged' if valid else 'invalid_nonconverged_or_worse',
            solver_success=bool(result.success),message=str(result.message),iterations=int(result.nit),
            initial_loss=initial,loss=loss,gradient_inf=norm)
    except TimeoutError as exc:
        loss, gradient = loss_gradient(last,x,c,p,alpha,dt)
        record=dict(status='deadline_invalid',solver_success=False,message=str(exc),
            initial_loss=initial,loss=loss,gradient_inf=float(abs(gradient).max()))
    record.update(alpha=float(alpha),evaluations=calls,actual_process_seconds=time.process_time()-cpu,
                  wall_seconds=time.monotonic()-tick,initialization='exact fixed visualTRAIN prior; no held-selected warm head')
    return record, last
