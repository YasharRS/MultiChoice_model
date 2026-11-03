"""Restricted correction of actual native-choice residuals, not neural learning.

The supervised target is human ownTRAIN choice minus actual reference Wang
choice. It is class-centered only for regression. Runtime evidence is still
raw ReLU(phi @ W), with the original fixed visual-TRAIN scale.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

ALPHAS = (.01, .1, 1.)


def residual_target(counts, native_probabilities):
    counts = np.asarray(counts, dtype=np.float64)
    p = np.asarray(native_probabilities, dtype=np.float64)
    if (counts.ndim != 2 or p.shape != (len(counts), counts.shape[1] + 2)
            or not np.isfinite(counts).all() or np.any(counts < 0)
            or not np.isfinite(p).all() or np.any(p < 0)):
        raise ValueError('Aligned observed counts and disjoint native outcomes required')
    mass = counts.sum(axis=1)
    use = mass > 0
    if not use.any() or not np.allclose(p[use].sum(axis=1), 1., rtol=0, atol=1e-12):
        raise ValueError('Native reference must cover every observed TRAIN image')
    result = np.zeros_like(counts)
    r = counts[use] / mass[use, None] - p[use, :counts.shape[1]]
    result[use] = r - r.mean(axis=1, keepdims=True)
    return result, mass / mass.sum()


def weighted_mse(z, target, weights, direction):
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or not np.isclose(weights.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError('Normalized observed TRAIN/inner-validation mass required')
    return float(np.sum(weights * np.sum((np.asarray(z) @ direction - target) ** 2, axis=1)))


def rank1_ridge(z, target, weights, alpha):
    """Global optimum of weighted rank<=1 Ridge, without an intercept."""
    z, target, weights = (np.asarray(v, dtype=np.float64) for v in (z, target, weights))
    if (z.ndim != 2 or target.ndim != 2 or weights.shape != (len(z),)
            or len(z) != len(target) or not all(np.isfinite(v).all() for v in (z, target, weights))
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1., rtol=0, atol=1e-12)
            or not np.allclose(target.sum(axis=1), 0., rtol=0, atol=1e-12)
            or alpha not in ALPHAS):
        raise ValueError('Finite aligned centered residuals and registered positive alpha required')
    m = z.T @ (weights[:, None] * z) + alpha * np.eye(z.shape[1])
    t = z.T @ (weights[:, None] * target)
    full = cho_solve(cho_factor(m, lower=True), t)
    gram = t.T @ full
    eigenvalues, vectors = np.linalg.eigh((gram + gram.T) * .5)
    v = vectors[:, -1]
    direction = np.outer(full @ v, v)
    baseline = float(np.sum(weights * np.sum(target ** 2, axis=1)))
    loss = weighted_mse(z, target, weights, direction) + alpha * float(np.sum(direction ** 2))
    normal_residual = float(np.linalg.norm(m @ full - t) / max(np.linalg.norm(t), 1e-15))
    expected = baseline - float(max(eigenvalues[-1], 0.))
    valid = bool(np.isfinite(direction).all() and normal_residual <= 1e-8
                 and abs(loss - expected) <= 1e-10 * max(1., abs(expected))
                 and loss <= baseline + 1e-12)
    return direction, dict(status='algebraically_valid' if valid else 'invalid_solution',
        alpha=float(alpha), objective=float(loss), zero_correction_objective=baseline,
        rank1_optimal_objective=expected, full_normal_relative_residual=normal_residual,
        class_center_residual=float(np.max(np.abs(direction.sum(axis=1)))),
        top_eigenvalue=float(eigenvalues[-1]), direction_rank=int(np.linalg.matrix_rank(direction, tol=1e-10)))


def transport_head(prior, direction, reference_q95, *, gamma=1., maximum_step=.25):
    """A model-global norm constraint, never an image/noise normalization."""
    prior, direction = np.asarray(prior, float), np.asarray(direction, float)
    if (prior.ndim != 2 or direction.shape != prior.shape
            or not np.isfinite(prior).all() or not np.isfinite(direction).all()
            or not np.isfinite(reference_q95) or reference_q95 <= 0 or gamma != 1. or maximum_step != .25):
        raise ValueError('Frozen head/scale and prospective domain required')
    norm = float(np.linalg.norm(prior))
    if norm <= 0:
        raise ValueError('Nonzero fixed visual head required')
    delta = gamma * reference_q95 * direction
    step = float(np.linalg.norm(delta) / norm)
    updated = prior + delta
    updated_norm = float(np.linalg.norm(updated))
    if step > maximum_step or updated_norm <= 0 or not np.isfinite(updated_norm):
        return None, dict(status='outside_registered_update_domain', pre_norm_relative_update=step,
            maximum_pre_norm_relative_update=maximum_step)
    head = updated * (norm / updated_norm)
    return head, dict(status='within_registered_update_domain', pre_norm_relative_update=step,
        reference_head_norm=norm, final_head_norm=float(np.linalg.norm(head)),
        final_relative_squared_step=float(np.sum((head - prior) ** 2) / norm ** 2),
        reference_q95=float(reference_q95), reference_q95_recomputed=False,
        rank_claim='Only pre-normalization correction is rank<=1')


def select_alpha(scores):
    """Only three complete, domain-valid inner folds make an alpha eligible."""
    eligible = {float(a): float(np.mean(v)) for a, v in scores.items()
                if len(v) == 3 and all(x is not None and np.isfinite(x) and x >= 0 for x in v)}
    if not eligible:
        return None, eligible
    best = min(eligible.values())
    return max(a for a, value in eligible.items() if value <= best + 1e-12), eligible
