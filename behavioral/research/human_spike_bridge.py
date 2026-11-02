"""Human-TRAIN supervision of an unchanged, causal spike feature basis.

The fixed zero-anchored RFF basis is the current visual model's basis. Only
its shared output head changes. Probability normalization below is a CPU
diagnostic; it is never the sensory input to Wang.
"""
from __future__ import annotations

import hashlib
import numpy as np
from scipy.linalg import solve
from scipy.special import rel_entr

from behavioral.pilot.observation import balanced_weights
from behavioral.research.pooled_observation import endpoint_valid, normalized_rows

PREFIXES = (5, 10, 15, 20, 25, 30)
LAMBDAS = (0.0001, 0.001, 0.01)


def human_counts(rows, samples, k):
    """Balanced TRAIN-only supervision, with no missing-outcome imputation."""
    rows = [r for r in normalized_rows(rows, k) if endpoint_valid(r, 'choice')]
    if not rows:
        raise ValueError('Observed TRAIN choices required')
    index = {(r['source_id'], float(r['noise_level'])): i for i, r in enumerate(samples)}
    if len(index) != len(samples):
        raise ValueError('Unique source/noise identities required')
    counts = np.zeros((len(samples), k), dtype=np.float64)
    for row, weight in zip(rows, balanced_weights(rows, True)):
        at = index[row['source_id'], float(row['noise_level'])]
        if samples[at]['label'] != row['true_label_vision']:
            raise ValueError('Human and frozen spike class order differ')
        counts[at, row['choice_vision']] += weight
    if not np.isclose(counts.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError('Balanced human weights must sum to one')
    return counts


def inner_assignment(rows, grouping, k, n=3):
    """Use identifiers/true stimulus classes, never observed responses."""
    if grouping not in ('source', 'subject') or n != 3:
        raise ValueError('Registered three-fold grouping required')
    rank = lambda s: hashlib.sha256(('human-spike-bridge|seed0|' + grouping + '|' + s).encode()).hexdigest()
    if grouping == 'subject':
        members = sorted({r['subject_id'] for r in rows}, key=rank)
        if len(members) < n:
            raise ValueError('Too few TRAIN subjects')
        return {s: i % n for i, s in enumerate(members)}
    labels = {}
    for r in rows:
        if r['source_id'] in labels and labels[r['source_id']] != r['true_label_vision']:
            raise ValueError('Source class changed')
        labels[r['source_id']] = r['true_label_vision']
    answer = {}
    for c in range(k):
        members = sorted((s for s, label in labels.items() if label == c), key=rank)
        if len(members) < n:
            raise ValueError('Too few TRAIN sources/class')
        answer.update({s: i % n for i, s in enumerate(members)})
    return answer


def ridge_grid(phi, counts, prior, lambdas=LAMBDAS):
    """Exact weighted mean-MSE plus lambda ||W-W_visual||²; no intercept."""
    phi, counts, prior = np.asarray(phi), np.asarray(counts, float), np.asarray(prior, float)
    if (phi.ndim != 3 or phi.shape[1] != 6 or counts.ndim != 2 or prior.ndim != 2
            or phi.shape[0] != counts.shape[0] or prior.shape != (phi.shape[2], counts.shape[1])
            or not np.isfinite(phi).all() or not np.isfinite(counts).all() or np.any(counts < 0)
            or not np.isfinite(prior).all()):
        raise ValueError('Finite aligned six-prefix features, counts and fixed prior required')
    mass = counts.sum(axis=1)
    ids = np.flatnonzero(mass > 0)
    if not len(ids):
        raise ValueError('No observed TRAIN mass')
    weights = np.repeat(mass[ids] / mass.sum() / 6., 6)
    x = np.asarray(phi[ids], dtype=np.float64).reshape(-1, phi.shape[2])
    target = np.repeat(counts[ids] / mass[ids, None], 6, axis=0)
    gram = x.T @ (weights[:, None] * x)
    rhs = x.T @ (weights[:, None] * target)
    results = []
    for alpha in lambdas:
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('Positive finite mean-loss regularizer required')
        system = gram + alpha * np.eye(len(gram))
        right = rhs + alpha * prior
        w = solve(system, right, assume_a='pos')
        residual = float(np.linalg.norm(system @ w - right) / max(np.linalg.norm(right), 1e-15))
        if not np.isfinite(w).all() or residual > 1e-8:
            raise RuntimeError('Human bridge normal equations did not converge')
        results.append(dict(alpha=float(alpha), weights=w, residual=residual))
    return results


def prediction_mse(phi, counts, weights):
    mass = np.asarray(counts).sum(axis=1)
    ids = np.flatnonzero(mass > 0)
    if not len(ids):
        raise ValueError('No validation observations')
    target = counts[ids] / mass[ids, None]
    errors = ((np.asarray(phi)[ids] @ weights - target[:, None, :]) ** 2).sum(axis=-1).mean(axis=1)
    return float(np.average(errors, weights=mass[ids]))


def choose_alpha(values):
    """Inner held MSE only; fixed 1e-12 tie tolerance favors stronger prior."""
    if set(values) != set(LAMBDAS) or not all(np.isfinite(v) and v >= 0 for v in values.values()):
        raise ValueError('All registered inner scores required')
    best = min(values.values())
    return max(a for a, v in values.items() if v <= best + 1e-12)


def evidence(phi, weights):
    if np.asarray(phi).ndim != 3 or np.asarray(phi).shape[-1] != np.asarray(weights).shape[0]:
        raise ValueError('Aligned causal feature/head arrays required')
    return np.maximum(np.asarray(phi) @ weights, 0.)


def diagnostic_probabilities(e, lengths):
    """Score class evidence without calling these probabilities neural choices."""
    e = np.asarray(e, float)
    lengths = np.asarray(lengths, float)
    if (e.ndim != 3 or lengths.shape != (e.shape[1],) or np.any(lengths <= 0)
            or np.any(e < 0) or not np.isfinite(e).all() or not np.isfinite(lengths).all()):
        raise ValueError('Finite nonnegative evidence and positive bin lengths required')
    x = np.einsum('ntk,t->nk', e, lengths)
    k = x.shape[1]
    p = np.zeros((len(e), k + 2))
    positive = x.sum(axis=1) > 0
    tied = positive & ((x == x.max(axis=1, keepdims=True)).sum(axis=1) != 1)
    valid = positive & ~tied
    p[valid, :k] = x[valid] / x[valid].sum(axis=1, keepdims=True)
    p[tied, k] = 1.
    p[~positive, k + 1] = 1.
    return p


def choice_summary(counts, p, labels, noise):
    """Condition-balanced choice errors and stimulus-label diagnostics."""
    counts, p = np.asarray(counts, float), np.asarray(p, float)
    labels, noise = np.asarray(labels), np.asarray(noise)
    n, k = counts.shape
    if (p.shape != (n, k + 2) or labels.shape != (n,) or noise.shape != (n,)
            or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-12)):
        raise ValueError('Aligned complete diagnostic probability distributions required')
    mass = counts.sum(axis=1)
    groups = sorted({(float(noise[i]), int(labels[i])) for i in np.flatnonzero(mass > 0)})
    human, model, correct = [], [], []
    winners = np.argmax(p, axis=1)
    recall = []
    for level, label in groups:
        ids = (noise == level) & (labels == label) & (mass > 0)
        h = np.pad(counts[ids].sum(axis=0) / mass[ids].sum(), (0, 2))
        m = np.average(p[ids], axis=0, weights=mass[ids])
        human.append(h)
        model.append(m)
        correct.append(abs(h[label] - m[label]))
    human, model = np.array(human), np.array(model)
    middle = .5 * (human + model)
    jsd = float(np.mean(np.sum(.5 * (rel_entr(human, middle) + rel_entr(model, middle)), axis=1)) / np.log(2))
    for c in range(k):
        ids = (labels == c) & (mass > 0)
        if not ids.any():
            raise ValueError('Every class required in TRAIN diagnostics')
        recall.append(float(np.average(winners[ids] == c, weights=mass[ids])))
    return dict(choice_jsd=jsd, accuracy_mae=float(np.mean(correct)), argmax_balanced_accuracy=float(np.mean(recall)),
        recall=recall, groups=[list(g) for g in groups], human_matrix=human.tolist(), model_matrix=model.tolist(),
        scope='Normalized-evidence CPU diagnostic only; not simulated Wang choices or a time/confidence fit')


def qualify(new, old, *, positive_scale, maximum_step_probability, k):
    return bool(new['choice_jsd'] < old['choice_jsd'] - 1e-12
        and new['accuracy_mae'] < old['accuracy_mae'] - 1e-12
        and new['argmax_balanced_accuracy'] > 1. / k and min(new['recall']) > 0
        and np.isfinite(positive_scale) and positive_scale > 0
        and np.isfinite(maximum_step_probability) and 0 <= maximum_step_probability <= 1)
