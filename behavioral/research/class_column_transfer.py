"""Bounded class-shared diagonal evidence transfer, not neuronal learning.

The input to this module already includes the protected parent's contrast.
Two log multipliers determine the third; no image, label or noise metadata
enters the transformation. Acceptance still requires actual native Wang paths.
"""
from __future__ import annotations

import math
import numpy as np

ORDER = ('u_cow', 'u_dog')
CLASSES = ('cow', 'dog', 'horse')
LOG_BOUND = math.log(1.10)
REGULARIZATION_COEFFICIENT = .01


def parameters(value):
    """Validate the two coordinates and the dependent horse constraint."""
    if (not isinstance(value, dict) or set(value) != set(ORDER)
            or any(type(value[n]) not in (int, float) for n in ORDER)):
        raise ValueError('Exactly two finite class-shared log multipliers required')
    result = {name: float(value[name]) for name in ORDER}
    logs = (result['u_cow'], result['u_dog'],
            -result['u_cow'] - result['u_dog'])
    if not all(math.isfinite(x) and abs(x) <= LOG_BOUND for x in logs):
        raise ValueError('Every class log multiplier must remain within log(1.10)')
    return result


def log_multipliers(value):
    value = parameters(value)
    return np.array((value['u_cow'], value['u_dog'],
                     -value['u_cow'] - value['u_dog']), dtype=np.float64)


def multipliers(value):
    """Positive diagonal with geometric mean one, never an image normalizer."""
    return np.exp(log_multipliers(value))


def transform(parent_evidence, value):
    """Apply fixed column weights to ordered float64 (N,30,3) evidence."""
    settings = parameters(value)
    evidence = np.asarray(parent_evidence)
    if (evidence.dtype != np.float64 or evidence.ndim != 3
            or evidence.shape[1:] != (30, 3) or len(evidence) == 0
            or not np.isfinite(evidence).all() or np.any(evidence < 0)):
        raise ValueError('Finite nonnegative float64 ordered (N,30,3) parent evidence required')
    if settings == dict(u_cow=0., u_dog=0.):
        return evidence.copy()  # Neutral transform preserves the parent's bytes.
    result = evidence * multipliers(settings)[None, None, :]
    if not np.isfinite(result).all():
        raise ValueError('Class-column transfer overflow; never clip evidence')
    return result


def regularization(value):
    """Registered identity-centered proposal penalty, separate from raw J."""
    u = log_multipliers(value)
    return float(REGULARIZATION_COEFFICIENT * np.mean((u / LOG_BOUND) ** 2))
