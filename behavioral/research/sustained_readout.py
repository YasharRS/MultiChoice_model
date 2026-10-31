"""Causal, same-winner dwell rules on unchanged Wang population trajectories.

The decision is registered at the END of the observed dwell, never backdated
to its beginning. Equal maxima and unresolved competition produce no choice.
"""
from __future__ import annotations
import numpy as np


def configurations():
    return [dict(id=f'h{h:g}-m{m:g}-d{d:g}', rule='sustained_same_winner',
                 threshold_hz=h, margin_hz=m, dwell_ms=d, gate_fraction=0.)
            for h in (10., 20., 30.) for m in (0., 5.) for d in (0., 50., 100.)]


def evaluate(ordered, time_ms, configs=None, *, stimulus_on_ms=50.):
    configs=configurations() if configs is None else list(configs)
    clock=np.asarray(time_ms, dtype=float)
    largest=np.asarray(ordered['largest'], dtype=float)
    runner=np.asarray(ordered['runner_up'], dtype=float)
    winner=np.asarray(ordered['winner'])
    if (largest.ndim != 2 or min(largest.shape) < 1 or runner.shape != largest.shape
            or winner.shape != largest.shape or winner.dtype.kind not in 'iu'
            or np.any(winner < 0) or clock.shape != (largest.shape[1],)
            or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0)
            or not np.isfinite(largest).all() or not np.isfinite(runner).all()
            or np.any(runner < 0) or np.any(largest < runner)
            or not np.isfinite(stimulus_on_ms) or stimulus_on_ms < 0 or not configs):
        raise ValueError('Finite ordered rates, population indices and increasing clock required')
    if len({c['id'] for c in configs}) != len(configs):
        raise ValueError('Distinct readout identities required')
    n, ticks=largest.shape; shape=(len(configs), n); rows=np.arange(n)
    result={key:np.full(shape, np.nan) for key in
            ('crossing_time_ms', 'neural_latency_ms', 'confidence_rate_gap_hz',
             'winner_rate_hz', 'runner_up_rate_hz', 'dwell_start_ms')}
    result.update(choice=np.full(shape, -1, np.int16), tie=np.zeros(shape, bool),
                  timeout=np.ones(shape, bool), pre_stimulus_crossing=np.zeros(shape, bool))
    gap=largest-runner; tick=np.arange(ticks)[None, :]; cache={}
    for v, config in enumerate(configs):
        h, m, dwell=(float(config[key]) for key in ('threshold_hz', 'margin_hz', 'dwell_ms'))
        if (not np.isfinite([h, m, dwell]).all() or h <= 0 or m < 0 or dwell < 0
                or config['rule'] != 'sustained_same_winner' or config['gate_fraction'] != 0.):
            raise ValueError('Positive activity, nonnegative margin/dwell and zero gate required')
        key=h, m
        if key not in cache:
            above=(largest > h) & (gap > m)
            passed=above & (clock >= stimulus_on_ms)[None, :]
            restart=np.ones_like(passed)
            restart[:, 1:]=(~passed[:, :-1]) | (winner[:, 1:] != winner[:, :-1])
            starts=np.maximum.accumulate(np.where((~passed) | restart, tick, 0), axis=1)
            elapsed=clock[None, :]-clock[starts]
            pre=np.any(above[:, clock < stimulus_on_ms], axis=1)
            cache[key]=passed, starts, elapsed, pre
        passed, starts, elapsed, pre=cache[key]
        eligible=passed & (elapsed + 1e-9 >= dwell)
        at=np.argmax(eligible, axis=1); present=eligible[rows, at]
        ids=rows[present]; selected=at[present]
        result['choice'][v, ids]=winner[ids, selected]
        result['timeout'][v]=~present; result['pre_stimulus_crossing'][v]=pre
        result['crossing_time_ms'][v, ids]=clock[selected]
        result['neural_latency_ms'][v, ids]=clock[selected]-stimulus_on_ms
        result['confidence_rate_gap_hz'][v, ids]=gap[ids, selected]
        result['winner_rate_hz'][v, ids]=largest[ids, selected]
        result['runner_up_rate_hz'][v, ids]=runner[ids, selected]
        result['dwell_start_ms'][v, ids]=clock[starts[ids, selected]]
    return result
