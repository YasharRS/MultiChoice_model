"""A separate causal availability-gate + same-winner dwell hypothesis.

The preserved readout remains unchanged. This new family resets the observed
dwell at the availability gate, reports its END relative to sensory onset, and
cannot use a future bin to backdate a decision. Human folds must select a rule;
fixed-time TEST argmax diagnostics do not select one here.
"""
import numpy as np
from .sustained_readout import evaluate


def configurations():
    return [dict(id=f'g{g:g}-h{h:g}-d{d:g}', rule='gated_sustained_same_winner',
                 threshold_hz=h, margin_hz=0., dwell_ms=d, gate_fraction=g)
            for g in (0., .25, .5, .75) for h in (10., 20., 30., 40.) for d in (50., 100.)]


def evaluate_gated(ordered, time_ms, configs=None, *, window_ms, stimulus_on_ms=50.):
    configs = configurations() if configs is None else list(configs)
    clock = np.asarray(time_ms, dtype=float)
    if (not configs or not np.isfinite([window_ms, stimulus_on_ms]).all() or window_ms <= 0 or stimulus_on_ms < 0
            or len({c['id'] for c in configs}) != len(configs)):
        raise ValueError('Distinct causal policies and a finite positive sensory window required')
    for c in configs:
        if (c['rule'] != 'gated_sustained_same_winner' or c['gate_fraction'] not in (0., .25, .5, .75, 1.)
                or c['threshold_hz'] not in (10., 15., 20., 25., 30., 35., 40.)
                or c['dwell_ms'] not in (50., 100.) or c['margin_hz'] not in (0., 5.)):
            raise ValueError('Unregistered availability, threshold, margin or dwell')
    parts = {}
    for gate_fraction in sorted({c['gate_fraction'] for c in configs}):
        gate = stimulus_on_ms + gate_fraction*window_ms
        if clock.ndim != 1 or not len(clock) or gate > clock[-1]:
            raise ValueError('Decision availability gate is outside the actual simulated interval')
        selected = [i for i, c in enumerate(configs) if c['gate_fraction'] == gate_fraction]
        internal = [dict(configs[i], rule='sustained_same_winner', gate_fraction=0.) for i in selected]
        values = evaluate(ordered, clock, internal, stimulus_on_ms=gate)
        if not parts:
            parts = {key:np.empty((len(configs),)+value.shape[1:], dtype=value.dtype)
                     for key, value in values.items()}
            parts['availability_gate_ms'] = np.empty_like(values['neural_latency_ms'], shape=(len(configs), values['choice'].shape[1]))
        values['neural_latency_ms'] = values['crossing_time_ms']-stimulus_on_ms
        for j, i in enumerate(selected):
            # Keep the physical sensory onset for prestimulus diagnostics;
            # ignoring an early response does not redefine sensory onset.
            above = ((ordered['largest'] > configs[i]['threshold_hz']) &
                     (ordered['largest']-ordered['runner_up'] > configs[i]['margin_hz']))
            values['pre_stimulus_crossing'][j] = np.any(above[:, clock < stimulus_on_ms], axis=1)
            for key, value in values.items():
                parts[key][i] = value[j]
            parts['availability_gate_ms'][i] = gate
    return parts
