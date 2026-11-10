"""A shared causal head learned from two explicit, separately normalized losses.

Only the supervised loss normalizes integrated evidence. Wang receives raw
rectified evidence with the existing fixed visual TRAIN scale.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.optimize import minimize

from .human_spike_likelihood import loss_gradient, crossentropy


LAMBDAS = (0., .25, 1.)
ALPHA = .01
SOLVER_OPTIONS = dict(maxiter=2000, maxls=50, ftol=1e-14, gtol=1e-7)
GRADIENT_LIMIT = 1e-4


def visual_counts(labels, k):
    """Give each clean visual class equal mass, then equal mass to its images."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in 'iu' or k not in (3, 4):
        raise ValueError('Integer clean TRAIN labels and three/four classes required')
    if np.any((labels < 0) | (labels >= k)):
        raise ValueError('Clean TRAIN label outside the declared class order')
    support = np.bincount(labels, minlength=k)
    if np.any(support == 0):
        raise ValueError('Every visual TRAIN class is required')
    counts = np.zeros((len(labels), k), dtype=np.float64)
    counts[np.arange(len(labels)), labels] = 1. / (k * support[labels])
    return counts


def objective(weights, phi, human, clean_phi, visual, prior, alpha, mixing, lengths):
    """Human CE + mixing * visual CE + alpha * squared distance to visual prior."""
    value, gradient = loss_gradient(weights, phi, human, prior, alpha, lengths)
    if mixing:
        visual_value, visual_gradient = loss_gradient(weights, clean_phi, visual, prior, 0., lengths)
        value += mixing * visual_value
        gradient += mixing * visual_gradient
    return value, gradient


def fit(phi, human, clean_phi, labels, prior, *, mixing, alpha=ALPHA, lengths,
        seconds=120., warm_start=None):
    phi, human, clean_phi, prior = map(np.asarray, (phi, human, clean_phi, prior))
    lengths = np.asarray(lengths, dtype=np.float64)
    warm = prior.copy() if warm_start is None else np.asarray(warm_start)
    if (phi.ndim != 3 or clean_phi.ndim != 3 or human.ndim != 2 or prior.ndim != 2
            or prior.shape != (phi.shape[-1], human.shape[-1]) or warm.shape != prior.shape
            or human.shape[0] != len(phi) or clean_phi.shape[1:] != phi.shape[1:]
            or len(clean_phi) != len(labels) or lengths.shape != (phi.shape[1],)
            or not all(np.isfinite(a).all() for a in (phi, human, clean_phi, prior, warm, lengths))
            or np.any(human < 0) or human.sum() <= 0 or np.any(lengths <= 0)
            or not np.isfinite(mixing) or mixing not in LAMBDAS
            or not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(seconds) or seconds <= 0):
        raise ValueError('Aligned finite fixed features, nonnegative TRAIN targets and registered controls required')
    selected = np.flatnonzero(human.sum(axis=1) > 0)
    x = np.asarray(phi[selected], dtype=np.float64)
    counts = np.asarray(human[selected], dtype=np.float64).copy()
    counts /= counts.sum()
    visual = visual_counts(labels, human.shape[1])
    start = time.perf_counter()
    cpu_start = time.process_time()
    initial, _ = objective(warm, x, counts, clean_phi, visual, prior, alpha, mixing, lengths)
    evaluations = 0

    def fun(flat):
        nonlocal evaluations
        if time.perf_counter() - start >= seconds:
            raise TimeoutError('Dual-supervision attempt watchdog')
        evaluations += 1
        value, gradient = objective(flat, x, counts, clean_phi, visual, prior, alpha, mixing, lengths)
        return value, gradient.ravel()

    weights = None
    record = dict(mixing=float(mixing), alpha=float(alpha), initial_loss=initial,
                  normalized_loss_terms=True, initial_weights='exact_visual_prior' if warm_start is None else 'explicit_warm_head',
                  solver_options=SOLVER_OPTIONS, accepted_gradient_limit=GRADIENT_LIMIT,
                  held_outcomes_used=False, Wang_simulated=False)
    try:
        result = minimize(fun, warm.ravel(), jac=True, method='L-BFGS-B', options=SOLVER_OPTIONS)
        weights = result.x.reshape(prior.shape)
        value, gradient = objective(weights, x, counts, clean_phi, visual, prior, alpha, mixing, lengths)
        gradient_inf = float(np.max(np.abs(gradient)))
        valid = bool(result.success and np.isfinite(weights).all() and np.isfinite(value)
                     and value <= initial + 1e-12 and gradient_inf <= GRADIENT_LIMIT)
        record.update(status='converged' if valid else 'invalid_nonconverged_or_worse',
                      loss=float(value), gradient_inf=gradient_inf, solver_success=bool(result.success),
                      iterations=int(result.nit), message=str(result.message))
        if np.isfinite(weights).all():
            record.update(human_CE=crossentropy(weights, x, counts, lengths),
                          visual_CE=crossentropy(weights, clean_phi, visual, lengths),
                          prior_penalty=float(alpha * np.sum((weights-prior)**2)))
    except TimeoutError as exc:
        record.update(status='deadline', error=str(exc))
    record.update(evaluations=evaluations, wall_seconds=time.perf_counter()-start,
                  process_seconds=time.process_time()-cpu_start)
    return record, weights


def choose_mixing(attempts):
    """All three inner fits must converge. Exact CE ties favor more visual loss."""
    errors = {}
    for mixing in LAMBDAS:
        rows = [a for a in attempts if a['mixing'] == mixing and a.get('stage') == 'inner']
        if (len(rows) == 3 and {a.get('inner_fold') for a in rows} == {0, 1, 2}
                and all(a.get('status') == 'converged' and np.isfinite(a.get('validation_human_CE', np.nan)) for a in rows)):
            errors[mixing] = float(np.mean([a['validation_human_CE'] for a in rows]))
    if not errors:
        return None, errors
    best = min(errors.values())
    return max(m for m, error in errors.items() if error <= best + 1e-12), errors
