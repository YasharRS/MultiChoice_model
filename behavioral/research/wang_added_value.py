"""Unfitted, same-input controls for auditing Wang's incremental choice effect.

Analytic controls are different decision models, never simulated Wang paths.
They supply no fabricated latency or confidence. Full-window choices are
available only after the assumed evidence window, not at earlier neural times.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon


def integrated_evidence(evidence):
    e = np.asarray(evidence, dtype=np.float64)
    if (e.ndim != 3 or e.shape[1] != 30 or e.shape[2] not in (3, 4)
            or not np.isfinite(e).all() or np.any(e < 0)):
        raise ValueError('Finite nonnegative ordered30-bin evidence required')
    widths = np.diff(np.rint(np.linspace(50., 1050., 31)/.1)*.1)
    return np.sum(e*widths[None, :, None], axis=1)


def direct_controls(evidence):
    """No parameters fitted: exact unique max, or analytic evidence fractions."""
    total = integrated_evidence(evidence); n, k = total.shape
    winner = np.zeros((n, k+2)); fraction = np.zeros_like(winner)
    positive = total.sum(axis=1) > 0
    maxima = total.max(axis=1)
    tied = (total == maxima[:, None]).sum(axis=1) > 1
    unique = positive & ~tied
    winner[np.flatnonzero(unique), np.argmax(total[unique], axis=1)] = 1.
    winner[positive & tied, k] = 1.
    winner[~positive, k+1] = 1.
    fraction[positive, :k] = total[positive]/total[positive].sum(axis=1, keepdims=True)
    fraction[~positive, k+1] = 1.
    return dict(winner=winner, fraction=fraction)


def native_frequencies(rows, samples, k, policy, candidate):
    """Validate and count the preserved full R10; no new neural simulation."""
    n = len(samples); counts = np.zeros((n, k+2), dtype=np.int64)
    seen = set(); paths = set(); streams = {i: set() for i in range(n)}
    expected_policy = dict(threshold_hz=policy['threshold_hz'],
        readout_gate_fraction=policy['gate_fraction'], readout_rule=policy['rule'],
        readout_dwell_ms=policy['dwell_ms'], readout_margin_hz=policy['margin_hz'])
    for r in rows:
        i, repeat = r['index'], r['repeat']; key = i, repeat
        if (type(i) is not int or not 0 <= i < n or type(repeat) is not int
                or not 0 <= repeat < 10 or key in seen):
            raise ValueError('Missing, unexpected or duplicated R10 path')
        if (r['setting'] != candidate or r['candidate'] != candidate['id']
                or r['split'] != 'test_noisy' or r['native_seed'] != 2026110201
                or any(r[f] != samples[i][f] for f in ('source_id', 'label', 'noise_level'))
                or any(r[f] != v for f, v in expected_policy.items())):
            raise ValueError('Frozen model/input/readout alignment changed')
        choice, tie, timeout = r['choice'], r['tie'], r['timeout']
        if (type(choice) is not int or not -1 <= choice < k
                or type(tie) is not bool or type(timeout) is not bool
                or int(choice >= 0)+int(tie)+int(timeout) != 1):
            raise ValueError('Native decisions/ties/timeouts must remain disjoint')
        p = r['physical_native_path']; path = tuple(p[f] for f in ('ref', 'version', 'batch', 'slot', 'seed'))
        stream = p['seed'], p['slot']
        if (p['version'] != 1 or p['seed'] != 2026110201 or p['slot'] != r['slot']
                or p['batch'] != r['batch'] or path in paths or stream in streams[i]):
            raise ValueError('Physical native path/stream reused or changed')
        seen.add(key); paths.add(path); streams[i].add(stream)
        counts[i, choice if choice >= 0 else k if tie else k+1] += 1
    if (seen != {(i, r) for i in range(n) for r in range(10)}
            or not np.all(counts.sum(axis=1) == 10)):
        raise ValueError('Full actual R10 coverage required')
    return counts/10., dict(actual_paths=len(paths), actual_repeats_per_image=10,
                           distinct_streams_per_image=10, new_neural_paths=0)


def choice_metrics(counts, probabilities, samples):
    """Original balanced class/noise aggregation; keep omissions as outcomes."""
    c = np.asarray(counts, dtype=float); p = np.asarray(probabilities, dtype=float)
    if (c.ndim != 2 or p.shape != (len(c), c.shape[1]+2) or len(samples) != len(c)
            or not np.isfinite(c).all() or not np.isfinite(p).all()
            or np.any(c < 0) or np.any(p < 0)
            or not np.allclose(p.sum(axis=1), 1., atol=1e-12, rtol=0)):
        raise ValueError('Aligned TRAIN counts and complete response distributions required')
    mass = c.sum(axis=1); k = c.shape[1]; ids = np.flatnonzero(mass > 0)
    if not len(ids):
        raise ValueError('No actual TRAIN choices')
    conditions = sorted({(float(samples[i]['noise_level']), int(samples[i]['label'])) for i in ids})
    if len(conditions) != 5*k:
        raise ValueError('All five noises and classes required')
    records = []
    for noise, label in conditions:
        use = [i for i in ids if samples[i]['noise_level'] == noise and samples[i]['label'] == label]
        den = mass[use].sum(); h = np.r_[c[use].sum(axis=0)/den, 0., 0.]
        m = np.sum(p[use]*mass[use, None], axis=0)/den
        records.append(dict(noise_level=noise, label=label,
            choice_jsd=float(jensenshannon(h, m, base=2)**2),
            accuracy_mae=float(abs(h[label]-m[label])),
            human_accuracy=float(h[label]), model_accuracy=float(m[label]),
            tie=float(m[k]), timeout=float(m[k+1]),
            human_response=h.tolist(), model_response=m.tolist()))
    mean = lambda field: float(np.mean([r[field] for r in records]))
    return dict(choice_jsd=mean('choice_jsd'), accuracy_mae=mean('accuracy_mae'),
        human_accuracy=mean('human_accuracy'), model_accuracy=mean('model_accuracy'),
        tie_fraction=mean('tie'), timeout_fraction=mean('timeout'), images=len(ids), groups=records)
