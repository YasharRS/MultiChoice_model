"""Trial-persistent, exchangeable perturbations of the additional sensory input."""

import hashlib
from itertools import permutations
import json

import numpy as np


STRENGTH = .40
SIGN_BASIS = {3: (-1, 0, 1), 4: (-1, -1, 1, 1)}
STREAM = "goal37-sensory-composition-v1"


def sign_patterns(choices):
    """Enumerate the equally weighted, sign-symmetric class assignments."""
    if choices not in SIGN_BASIS:
        raise ValueError("Three or four choice populations required")
    return np.asarray(sorted(set(permutations(SIGN_BASIS[choices]))), dtype=np.int8)


def path_sign(choices, source_id, repeat):
    """One latent vector shared by a source and repeat across all noise levels."""
    if not isinstance(source_id, str) or not source_id or type(repeat) is not int or repeat < 0:
        raise ValueError("A source identifier and actual nonnegative repeat are required")
    bank = sign_patterns(choices)
    identity = json.dumps([STREAM, choices, source_id, repeat], ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
    index = int.from_bytes(hashlib.sha256(identity).digest(), "big") % len(bank)
    return bank[index]


def redistribute(rates, signs, strength, *, dt_s=.0001):
    """Shift composition per bin while preserving total input and expected class rates.

    If e is the nonnegative rate vector, p=e/sum(e), and s the frozen signs,
    the new vector is e*(1+strength*(s-p@s)). Only the current bin is used.
    The optional leading dimension batches paths with separate latent vectors.
    """
    rates = np.asarray(rates)
    signs = np.asarray(signs)
    if (rates.dtype != np.float64 or rates.ndim not in (2, 3) or not rates.size
            or rates.shape[-1] not in SIGN_BASIS or not np.isfinite(rates).all()
            or np.any(rates < 0) or not np.isfinite(strength) or not 0 <= strength <= .5
            or not np.isfinite(dt_s) or dt_s <= 0 or np.any(rates * dt_s > 1)):
        raise ValueError("Require finite nonnegative float64 input, valid strength and native Bernoulli rates")
    choices = rates.shape[-1]
    if (signs.shape not in ((choices,), rates.shape[:-2] + (choices,))
            or not np.all(np.sort(signs, axis=-1) == SIGN_BASIS[choices])):
        raise ValueError("Unbalanced or misaligned latent composition signs")
    if strength == 0:
        return rates.copy()
    signs = signs[..., None, :]
    total = rates.sum(axis=-1, keepdims=True)
    weighted_sign = np.divide((rates * signs).sum(axis=-1, keepdims=True), total,
                              where=total > 0, out=np.zeros_like(total))
    result = rates * (1. + strength * (signs - weighted_sign))
    if np.any(result < 0) or np.any(result * dt_s > 1) or not np.isfinite(result).all():
        raise ValueError("Composition perturbation leaves the native Bernoulli rate domain")
    return result
