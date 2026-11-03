"""Technical emulator of actual native choices; never the decision model.

The shared selective-class score is permutation equivariant. All numerical
parameters describe a convex conditional softmax, not biological synapses.
Offline early/full/late input summaries are retrospective proposal features;
neither their probabilities nor future input replace the causal Wang circuit.
"""
from __future__ import annotations
import hashlib
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

ALPHAS = (.001, .01, .1, 1.)
PARAMETERS = ('log2_gain_relative_reference', 'contrast_minus1', 'w_plus_minus1p6', 'inhibition_minus1')


def features(rates, parameters, kind):
    rates, parameters = np.asarray(rates, float), np.asarray(parameters, float)
    if (rates.ndim != 3 or rates.shape[1] != 30 or rates.shape[2] not in (3, 4)
            or parameters.shape != (len(rates), 4) or not np.isfinite(rates).all()
            or not np.isfinite(parameters).all() or (rates < 0).any()):
        raise ValueError('Aligned finite physical rate programs and circuit parameters required')
    n, _, k = rates.shape
    ticks = np.diff(np.rint(np.linspace(50., 1050., 31)/.1).astype(int))
    means = np.stack([np.average(rates[:, selection], weights=ticks[selection], axis=1)
                      for selection in (slice(0, 5), slice(None), slice(20, 30))], axis=-1)
    if kind == 'temperature':
        result = np.zeros((n, k+2, 3))
        result[:, :k, 0] = means[:, :, 1]/40.
        result[:, k, 1] = 1.
        result[:, k+1, 2] = 1.
        return result
    if kind != 'conditional':
        raise ValueError('Unknown preregistered native emulator')
    logs = np.log1p(means/40.)
    maximum = np.stack([np.max(np.delete(logs, j, axis=1), axis=1) for j in range(k)], axis=1)
    rival_mean = np.stack([np.mean(np.delete(logs, j, axis=1), axis=1) for j in range(k)], axis=1)
    local = np.concatenate((logs, maximum, rival_mean, logs-maximum), axis=-1)
    interactions = (local[..., None]*parameters[:, None, None, :]).reshape(n, k, -1)
    selective = np.concatenate((local, interactions), axis=-1)
    global_values = np.column_stack((np.ones(n), logs.mean(axis=1), parameters))
    d, g = selective.shape[-1], global_values.shape[-1]
    result = np.zeros((n, k+2, d+2*g))
    result[:, :k, :d] = selective
    result[:, k, d:d+g] = global_values
    result[:, k+1, d+g:] = global_values
    return result


def weights(sources, labels, points, indices):
    """Equal point/class/source/noise mass; every actual R3 count retained."""
    indices = np.asarray(indices, int)
    if len(indices) == 0 or len(set(indices)) != len(indices):
        raise ValueError('Nonempty unique native row indices required')
    result = np.zeros(len(indices))
    groups = sorted({(str(points[i]), int(labels[i])) for i in indices})
    for point, label in groups:
        use = [at for at, i in enumerate(indices) if str(points[i]) == point and int(labels[i]) == label]
        names = sorted({str(sources[indices[at]]) for at in use})
        for source in names:
            selected = [at for at in use if str(sources[indices[at]]) == source]
            result[selected] = 1./(len(groups)*len(names)*len(selected))
    if not np.isclose(result.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError('Native weighting mass changed')
    return result


def objective(theta, design, target, weight, alpha):
    logits = design@theta
    logp = logits-logsumexp(logits, axis=1, keepdims=True)
    loss = -float(np.sum(weight[:, None]*target*logp))+.5*alpha*float(theta@theta)
    residual = weight[:, None]*(np.exp(logp)-target)
    gradient = np.einsum('nrd,nr->d', design, residual)+alpha*theta
    return loss, gradient


def fit(design, target, weight, alpha, *, attempt_seconds=120., maxiter=2000, progress=None):
    tick, cpu = time.monotonic(), time.process_time()
    x, q, w = np.asarray(design, float), np.asarray(target, float), np.asarray(weight, float)
    if (x.ndim != 3 or q.shape != x.shape[:2] or w.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isfinite(q).all() or not np.isfinite(w).all()
            or (q < 0).any() or (w <= 0).any() or alpha not in ALPHAS):
        raise ValueError('Finite aligned native design/targets and positive weights required')
    np.testing.assert_allclose(q.sum(axis=1), 1., rtol=0, atol=1e-12)
    np.testing.assert_allclose(w.sum(), 1., rtol=0, atol=1e-12)
    rms = np.sqrt(np.einsum('n,nrd,nrd->d', w, x, x)/x.shape[1])
    rms[rms == 0.] = 1.
    scaled = x/rms
    initial = np.zeros(x.shape[-1])
    start, _ = objective(initial, scaled, q, w, alpha)
    calls, last = 0, tick
    def fun(theta):
        nonlocal calls, last
        if time.monotonic()-tick > attempt_seconds:
            raise TimeoutError('Operational native-critic attempt watchdog')
        calls += 1
        value, gradient = objective(theta, scaled, q, w, alpha)
        if progress and time.monotonic()-last >= 5:
            progress(dict(evaluations=calls, loss=value, gradient_inf=float(np.max(np.abs(gradient))),
                          theta=theta.tolist(), rms=rms.tolist(), valid_convergence=False))
            last = time.monotonic()
        return value, gradient
    answer = dict(status='started', alpha=alpha, initial_loss=start, evaluations=0)
    try:
        result = minimize(fun, initial, jac=True, method='L-BFGS-B',
                          options=dict(maxiter=int(maxiter), ftol=1e-14, gtol=1e-7, maxls=100))
        loss, gradient = objective(result.x, scaled, q, w, alpha)
        valid = bool(result.success and np.isfinite(loss) and np.isfinite(gradient).all()
                     and loss <= start+1e-12 and np.max(np.abs(gradient)) <= 1e-4)
        answer.update(status='converged' if valid else 'invalid_convergence', theta=result.x.tolist(), rms=rms.tolist(),
                      loss=loss, gradient_inf=float(np.max(np.abs(gradient))), solver_success=bool(result.success),
                      iterations=int(result.nit), message=str(result.message))
    except TimeoutError as exc:
        answer.update(status='timeout', error=str(exc))
    answer.update(evaluations=calls, process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    return answer


def predict(record, design):
    if record['status'] != 'converged':
        raise ValueError('Invalid surrogate fit has no valid predictions')
    logits = (np.asarray(design)/np.asarray(record['rms']))@np.asarray(record['theta'])
    return np.exp(logits-logsumexp(logits, axis=1, keepdims=True))


def score(target, prediction, weight):
    q, p, w = map(np.asarray, (target, prediction, weight))
    if p.shape != q.shape or w.shape != (len(q),) or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError('Complete finite positive technical probabilities required')
    np.testing.assert_allclose(p.sum(axis=1), 1., rtol=0, atol=1e-12)
    # No clipping to hide impossible native predictions.
    return dict(NLL=-float(np.sum(w[:, None]*q*np.log(p))),
                Brier=float(np.sum(w[:, None]*(p-q)**2)))


def assignment(sources, labels, points, mode, nfolds):
    """Stable outcome-independent split; all noise/repeats stay together."""
    sources, labels, points = np.asarray(sources), np.asarray(labels), np.asarray(points)
    if mode == 'point':
        names = sorted(set(map(str, points)), key=lambda n: hashlib.sha256(('native-critic-point-seed0:'+n).encode()).hexdigest())
        lookup = {name: i % nfolds for i, name in enumerate(names)}
        return np.array([lookup[str(n)] for n in points])
    if mode != 'source':
        raise ValueError('Unknown native validation grouping')
    lookup = {}
    for label in sorted(set(map(int, labels))):
        names = sorted({str(s) for s, y in zip(sources, labels) if y == label},
                       key=lambda n: hashlib.sha256(('native-critic-source-seed0:'+n).encode()).hexdigest())
        lookup.update({name: i % nfolds for i, name in enumerate(names)})
    return np.array([lookup[str(n)] for n in sources])
