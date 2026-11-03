"""Optimistic coordinate-box bounds on an empirical native parameter bank.

Any convex combination of the measured response matrices lies in this box.
Allowing each group/response coordinate to vary independently is deliberately
more permissive than any one shared parameter vector or global mixture. The
result is a diagnostic lower bound, not a fitted or simulated model. It says
nothing definitive about unmeasured settings or true probabilities beyond R3.
"""
import numpy as np
from scipy.special import xlogy


def js_terms(human, model):
    """Base-2 coordinate contributions, also defined for relaxed box masses."""
    h, q = np.asarray(human, dtype=float), np.asarray(model, dtype=float)
    total = h + q
    denominator = np.where(total > 0, total, 1.)
    return .5*(xlogy(h, 2*h/denominator)+xlogy(q, 2*q/denominator))/np.log(2.)


def bounds(human, models, labels):
    h, p, labels = np.asarray(human, float), np.asarray(models, float), np.asarray(labels, int)
    if (h.ndim != 2 or p.ndim != 3 or p.shape[1:] != h.shape or p.shape[0] == 0
            or labels.shape != (len(h),) or (labels < 0).any() or (labels >= h.shape[1]-2).any()
            or not np.isfinite(h).all() or not np.isfinite(p).all() or (h < 0).any() or (p < 0).any()):
        raise ValueError('Finite aligned human/native matrices including tie/timeout required')
    np.testing.assert_allclose(h.sum(axis=-1), 1., rtol=0, atol=1e-12)
    np.testing.assert_allclose(p.sum(axis=-1), 1., rtol=0, atol=1e-12)
    lo, hi = p.min(axis=0), p.max(axis=0)
    clipped = np.clip(h, lo, hi)
    js_lower = np.maximum(js_terms(h, clipped).sum(axis=-1), 0.)
    group = np.arange(len(h))
    correct = h[group, labels]
    accuracy_lower = np.maximum.reduce((lo[group, labels]-correct,
                                       correct-hi[group, labels], np.zeros(len(h))))
    measured_js = np.maximum(js_terms(h[None, ...], p).sum(axis=-1), 0.).mean(axis=-1)
    measured_acc = np.abs(p[:, group, labels]-correct).mean(axis=-1)
    if (float(js_lower.mean()) > float(measured_js.min())+1e-12
            or float(accuracy_lower.mean()) > float(measured_acc.min())+1e-12):
        raise ValueError('Relaxed lower bound exceeds an actually measured point')
    return dict(response_min=lo.tolist(), response_max=hi.tolist(),
        relaxed_clipped_mass=clipped.tolist(), clipped_mass_is_not_a_probability_model=True,
        group_JSD_lower_bound=js_lower.tolist(), group_accuracy_MAE_lower_bound=accuracy_lower.tolist(),
        choice_JSD_lower_bound=float(js_lower.mean()), accuracy_MAE_lower_bound=float(accuracy_lower.mean()),
        point_choice_JSD=measured_js.tolist(), point_accuracy_MAE=measured_acc.tolist(),
        empirical_bank_only=True, global_mixture_weights_fitted=False,
        true_probability_confidence_bound=False)
