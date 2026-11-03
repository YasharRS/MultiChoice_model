"""Physical-rate native-response proposal helper; never a Wang replacement.

Gain and contrast describe how a rate schedule was made. Once that schedule
is fixed they cannot change this helper. Only w_plus and inhibition remain
as independently variable circuit inputs. Probabilities are technical outputs.
"""
from __future__ import annotations
import numpy as np
from behavioral.research.native_conditional_critic import features as old_features
from behavioral.research.native_conditional_critic import ALPHAS, assignment, weights, fit, predict, score

KINDS = ('temperature', 'conditional', 'physical')
SELECTIONS = (slice(0, 5), slice(None), slice(20, 30))
WIDTHS = np.diff(np.rint(np.linspace(50., 1050., 31)/.1).astype(int))


def features(rates, parameters, kind='physical'):
    if kind != 'physical':
        return old_features(rates, parameters, kind)
    rates, parameters = np.asarray(rates, float), np.asarray(parameters, float)
    if (rates.ndim != 3 or rates.shape[1] != 30 or rates.shape[2] not in (3, 4)
            or parameters.shape != (len(rates), 4) or not np.isfinite(rates).all()
            or not np.isfinite(parameters).all() or (rates < 0).any()):
        raise ValueError('Aligned finite nonnegative physical rates and circuit parameters required')
    n, _, k = rates.shape
    means = np.stack([np.average(rates[:, part], weights=WIDTHS[part], axis=1)
                      for part in SELECTIONS], axis=-1)
    logs = np.log1p(means/40.)
    rival_max = np.stack([np.delete(logs, j, axis=1).max(axis=1) for j in range(k)], axis=1)
    rival_mean = np.stack([np.delete(logs, j, axis=1).mean(axis=1) for j in range(k)], axis=1)
    local = np.concatenate((logs, rival_max, rival_mean, logs-rival_max), axis=-1)
    intrinsic = parameters[:, 2:]
    selective = np.concatenate((local, (local[..., None]*intrinsic[:, None, None, :]).reshape(n, k, 24)), axis=-1)
    common = np.column_stack((np.ones(n), logs.mean(axis=1), intrinsic))
    design = np.zeros((n, k+2, 48))
    design[:, :k, :36] = selective
    design[:, k, 36:42] = common
    design[:, k+1, 42:] = common
    return design


def rate_logit_vjp(rates, parameters, fitted, adjoint):
    """Gradient of summed physical logits wrt the actual Hz schedule.

    This is a proposal derivative, not a derivative of spiking Wang. Equal
    rival maxima share the subgradient; finite-difference checks avoid knots.
    """
    if fitted['status'] != 'converged':
        raise ValueError('An invalid helper has no accepted proposal gradients')
    features(rates, parameters, 'physical')  # enforce the same domain guard
    rates, pars, upstream = map(np.asarray, (rates, parameters, adjoint))
    n, _, k = rates.shape
    if upstream.shape != (n, k+2) or not np.isfinite(upstream).all():
        raise ValueError('Finite aligned native-logit adjoint required')
    theta = np.asarray(fitted['theta'])/np.asarray(fitted['rms'])
    if theta.shape != (48,) or not np.isfinite(theta).all():
        raise ValueError('A finite physical48 fit is required')
    means = np.stack([np.average(rates[:, part], weights=WIDTHS[part], axis=1)
                      for part in SELECTIONS], axis=-1)
    logs = np.log1p(means/40.)
    coef = theta[:12]+np.einsum('jp,np->nj', theta[12:36].reshape(12, 2), pars[:, 2:])
    gradient = np.zeros_like(logs)
    for j in range(k):
        gradient[:, j] += upstream[:, j, None]*(coef[:, :3]+coef[:, 9:12])
        others = [m for m in range(k) if m != j]
        rivals = logs[:, others]
        maximum = rivals.max(axis=1, keepdims=True)
        ties = rivals == maximum
        share = ties/ties.sum(axis=1, keepdims=True)
        add = upstream[:, j, None, None]*((coef[:, 3:6]-coef[:, 9:12])[:, None, :]*share
                    +coef[:, 6:9, None].transpose(0, 2, 1)/(k-1))
        gradient[:, others] += add
    gradient += (upstream[:, k, None, None]*theta[37:40]
                 +upstream[:, k+1, None, None]*theta[43:46])/k
    gradient /= 40.+means
    result = np.zeros_like(rates, dtype=float)
    for m, part in enumerate(SELECTIONS):
        result[:, part] += gradient[:, None, :, m]*WIDTHS[part][None, :, None]/WIDTHS[part].sum()
    return result
