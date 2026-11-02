"""Analytic calibration control; never a neural choice generator.

Mix only existing unique-choice mass toward a uniform class distribution.
Actual native tie/timeout probabilities stay exactly unchanged. This tests
whether a diagnostic gain can arise from generic softening alone.
"""
from __future__ import annotations
import numpy as np


def direction(native, k):
    q = np.asarray(native, float)
    if q.ndim != 2 or q.shape[1] != k+2 or not np.isfinite(q).all() or np.any(q < 0) or not np.allclose(q.sum(1), 1., atol=1e-12, rtol=0):
        raise ValueError('Actual complete native response distributions required')
    d = np.zeros_like(q); d[:, :k] = q[:, :k].sum(1, keepdims=True)/k-q[:, :k]
    return d


def soften(native, amount, k):
    if not np.isfinite(amount) or not 0 <= amount <= 1:
        raise ValueError('One bounded, task-shared control amount required')
    q = np.asarray(native, float); return q+amount*direction(q, k)


def fit_control(native, counts, k):
    """Closed-form minimum balanced one-hot Brier loss; no dropped images."""
    q = np.asarray(native, float); c = np.asarray(counts, float); d = direction(q, k)
    if c.shape != (len(q), k) or not np.isfinite(c).all() or np.any(c < 0) or c.sum() <= 0:
        raise ValueError('Positive balanced own-TRAIN response counts required')
    c = np.pad(c, ((0, 0), (0, 2))); mass = c.sum(1)
    a = float(np.sum(mass[:, None]*d*d)); b = float(np.sum((c-mass[:, None]*q)*d))
    amount = float(np.clip(b/a, 0., 1.)) if a > 0 else 0.
    def loss(p):
        return float((np.sum(mass[:, None]*p*p)-2*np.sum(c*p)+mass.sum())/mass.sum())
    p = soften(q, amount, k); start, end = loss(q), loss(p)
    if end > start+1e-12 or not np.array_equal(p[:, k:], q[:, k:]):
        raise ValueError('Control cannot worsen its objective or fill native missing choices')
    return dict(status='analytic_optimum', amount=amount, initial_Brier=start, fitted_Brier=end,
        derivative=float(2*(a*amount-b)/mass.sum()), curvature=float(2*a/mass.sum()),
        identifiable=bool(a > 0), no_native_omissions_filled=True, actual_Wang_fitted=False,
        objective='Balanced expected one-hot Brier; conservative smoothing control, different from evidence decoder CE.')
