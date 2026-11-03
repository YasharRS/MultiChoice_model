"""Small pre-ReLU head proposals through a frozen native-response helper.

The helper supplies a proposal loss, not a measured Wang/human-fit score.
No probabilities are ever sensory input. Real Wang gates remain mandatory.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from .native_physical_critic import features, rate_logit_vjp

ALPHAS = (.1, 1., 10.)
TRUST_NORM = .1


def mixing(theta, k):
    theta = np.asarray(theta, float)
    if theta.shape != (k*(k-1),) or not np.isfinite(theta).all():
        raise ValueError('Finite aligned off-diagonal coupling parameters required')
    result = np.eye(k)
    result[~np.eye(k, dtype=bool)] = theta
    return result


def input_rates(preactivation, theta, gain, scale, contrast):
    k = preactivation.shape[-1]
    evidence = np.maximum(np.asarray(preactivation)@mixing(theta, k), 0.)
    evidence = contrast*evidence+(1-contrast)*evidence.mean(axis=-1, keepdims=True)
    rates = evidence*40.*gain/scale
    if (not np.isfinite(rates).all() or (rates < 0).any() or (rates*.0001 > 1).any()
            or scale <= 0 or gain <= 0 or not 0 <= contrast <= 1):
        raise ValueError('Invalid extra sensory Hz/Bernoulli domain; never clip it')
    return rates


def objective(theta, preactivation, target, weight, helper, intrinsic, gain, scale, contrast, alpha):
    n, bins, k = preactivation.shape
    if bins != 30 or target.shape != (n, k) or weight.shape != (n,):
        raise ValueError('Aligned30-bin input and ownTRAIN fractional-choice targets required')
    pars = np.tile([0., 0., *intrinsic], (n, 1))
    rates = input_rates(preactivation, theta, gain, scale, contrast)
    design = features(rates, pars, 'physical')
    logits = design@(np.asarray(helper['theta'])/np.asarray(helper['rms']))
    logp = logits-logsumexp(logits, axis=1, keepdims=True)
    q = np.pad(target, ((0, 0), (0, 2)))
    loss = -float(np.sum(weight[:, None]*q*logp))+.5*alpha*float(theta@theta)
    adjoint = weight[:, None]*(np.exp(logp)-q)
    gradient = rate_logit_vjp(rates, pars, helper, adjoint)*40.*gain/scale
    gradient = contrast*gradient+(1-contrast)*gradient.mean(axis=-1, keepdims=True)
    pre = preactivation@mixing(theta, k)
    gradient *= pre > 0.
    matrix = np.einsum('nti,ntj->ij', preactivation, gradient)
    derivative = matrix[~np.eye(k, dtype=bool)]+alpha*theta
    return loss, derivative


def prediction(theta, preactivation, helper, intrinsic, gain, scale, contrast):
    pars = np.tile([0., 0., *intrinsic], (len(preactivation), 1))
    logits = features(input_rates(preactivation, theta, gain, scale, contrast), pars)@(np.asarray(helper['theta'])/helper['rms'])
    return np.exp(logits-logsumexp(logits, axis=1, keepdims=True))


def fit(preactivation, target, weight, helper, intrinsic, gain, scale, contrast, alpha, *, seconds=120., progress=None):
    if alpha not in ALPHAS or helper['status'] != 'converged':
        raise ValueError('Preregistered regularizer and independently verified technical helper required')
    x, q, w = map(np.asarray, (preactivation, target, weight))
    if (not np.isfinite(x).all() or not np.isfinite(q).all() or not np.isfinite(w).all()
            or (q < 0).any() or (w <= 0).any()):
        raise ValueError('Finite genuine ownTRAIN targets and positive weights required')
    np.testing.assert_allclose(q.sum(axis=1), 1., rtol=0, atol=1e-12)
    np.testing.assert_allclose(w.sum(), 1., rtol=0, atol=1e-12)
    tick, cpu, calls = time.monotonic(), time.process_time(), 0
    initial = np.zeros(x.shape[-1]*(x.shape[-1]-1))
    args = (x, q, w, helper, intrinsic, gain, scale, contrast, alpha)
    start, _ = objective(initial, *args)
    record = dict(alpha=alpha, initial_loss=start, status='started')
    last = tick
    def fun(theta):
        nonlocal calls, last
        if time.monotonic()-tick > seconds:
            raise TimeoutError('Native-aware coupling per-attempt operational watchdog')
        loss, gradient = objective(theta, *args)
        calls += 1
        if progress and time.monotonic()-last >= 5:
            progress(dict(evaluations=calls, theta=theta.tolist(), loss=loss,
                          gradient_inf=float(np.max(np.abs(gradient))), valid_convergence=False))
            last = time.monotonic()
        return loss, gradient
    try:
        result = minimize(fun, initial, jac=True, method='L-BFGS-B',
                  options=dict(ftol=1e-14, gtol=1e-7, maxls=100, maxiter=2000))
        loss, gradient = objective(result.x, *args)
        finite = np.isfinite(loss) and np.isfinite(result.x).all() and np.isfinite(gradient).all()
        valid = bool(result.success and finite and loss <= start+1e-12 and np.max(np.abs(gradient)) <= 1e-4)
        trusted = valid and np.linalg.norm(result.x) <= TRUST_NORM+1e-12
        record.update(status='converged' if trusted else 'outside_trust_region' if valid else 'invalid_convergence',
            numerical_convergence_valid=valid, theta=result.x.tolist(), loss=loss,
            gradient_inf=float(np.max(np.abs(gradient))), norm=float(np.linalg.norm(result.x)),
            solver_success=bool(result.success), iterations=int(result.nit), message=str(result.message))
    except (TimeoutError, ValueError) as exc:
        record.update(status='timeout' if isinstance(exc, TimeoutError) else 'invalid_domain', error=str(exc))
    record.update(evaluations=calls, process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    return record
