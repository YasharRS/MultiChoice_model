"""New scientific law: symmetric LOG-gain, not fixed arithmetic mean.

An analytical mixture of measured component response probabilities does not
create neural repetitions or identify persistent person-level random effects.
The completed fixed-arithmetic-mean producer is intentionally left unchanged.
"""
import numpy as np
from .population_gain_fit import checked, objective, subgradient

FAMILY = 'log_symmetric_0p5_1_2'


def weights(alpha):
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('One bounded population mass is required')
    return {.5: float(alpha / 2), 1.: float(1 - alpha), 2.: float(alpha / 2)}


def mixture(components, alpha, k):
    return checked(sum(w * checked(components[g], k) for g, w in weights(alpha).items()), k)


def fit_alpha(human, components, k, margins):
    """Convex one-parameter choice fit; all support is actually simulated."""
    h = checked(human, k)
    base, end = mixture(components, 0., k), mixture(components, 1., k)
    direction = end - base
    trace = []

    def interval(x):
        low, high = subgradient(h, base, direction, x, k, margins)
        trace.append(dict(alpha=float(x), gradient_low=float(low) if np.isfinite(low) else str(low),
                          gradient_high=float(high) if np.isfinite(high) else str(high)))
        return low, high

    if interval(0.)[1] >= 0:
        point = 0.
    elif interval(1.)[0] <= 0:
        point = 1.
    else:
        left, right = 0., 1.
        for _ in range(128):
            point = (left + right) / 2
            low, high = interval(point)
            if low <= 0 <= high or right - left < 1e-14:
                break
            if low > 0:
                right = point
            elif high < 0:
                left = point
            else:
                raise ValueError('Undefined convex derivative interval')
    index, labels = np.arange(5*k), np.tile(np.arange(k), 5)
    candidates = [point, 0., 1.]
    for residual, slope in zip(base[index, labels] - h[index, labels], direction[index, labels]):
        if slope and 0 <= -residual / slope <= 1:
            candidates.append(float(-residual / slope))
    loss, point = min((objective(h, (1-x)*base+x*end, k, margins), x) for x in candidates)
    low, high = subgradient(h, base, direction, point, k, margins)
    stationary = high >= -1e-7 if point == 0 else low <= 1e-7 if point == 1 else low <= 1e-7 and high >= -1e-7
    initial = objective(h, base, k, margins)
    valid = bool(np.isfinite(loss) and stationary and loss <= initial + 1e-12)
    return dict(status='converged' if valid else 'invalid_numerical_certificate', family=FAMILY,
                alpha=point, objective=loss, initial_objective=initial, convex_stationary=bool(stationary),
                subgradient=[float(x) if np.isfinite(x) else str(x) for x in (low, high)],
                mixture_weights={str(g): w for g, w in weights(point).items()},
                arithmetic_mean_gain=1+point/4, geometric_mean_gain=1.,
                trace=trace, evaluations=len(trace)+len(candidates), max_iterations=128,
                creates_neural_trajectories=False)
