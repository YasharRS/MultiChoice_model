"""One causal, time-dependent population-rate threshold on actual Wang rates.

No neuron, spike, input or stored trajectory is changed. The rate threshold is
20Hz through the first half of evidence, then falls to10Hz by its end. A fresh
50ms same-winner dwell is required after the original task availability gate.
"""
from __future__ import annotations
import numpy as np
from .dominance_readout import population_order


def threshold_schedule(time_ms, *, start_hz=20., floor_hz=10., plateau_fraction=.5,
                       floor_fraction=1., window_ms=1000., stimulus_on_ms=50.):
    clock = np.asarray(time_ms, dtype=float)
    values = np.array([start_hz, floor_hz, plateau_fraction, floor_fraction, window_ms, stimulus_on_ms])
    if (clock.ndim != 1 or not len(clock) or not np.isfinite(clock).all()
            or np.any(np.diff(clock) <= 0) or not np.isfinite(values).all()
            or not 0 < floor_hz <= start_hz or not 0 <= plateau_fraction < floor_fraction <= 1
            or window_ms <= 0 or stimulus_on_ms < 0):
        raise ValueError('Finite ordered clocks and a positive nonincreasing bound required')
    start = stimulus_on_ms+plateau_fraction*window_ms
    end = stimulus_on_ms+floor_fraction*window_ms
    fraction = np.clip((clock-start)/(end-start), 0., 1.)
    return start_hz+(floor_hz-start_hz)*fraction


def apply_collapsing(rates, time_ms, *, gate_fraction, start_hz=20., floor_hz=10.,
                     plateau_fraction=.5, floor_fraction=1., window_ms=1000.,
                     stimulus_on_ms=50., dwell_ms=50.):
    clock = np.asarray(time_ms, dtype=float); ordered = population_order(rates)
    largest, runner, winner = (np.asarray(ordered[n]) for n in ('largest', 'runner_up', 'winner'))
    if (largest.ndim != 2 or clock.shape != (largest.shape[-1],) or gate_fraction not in (0., .25)
            or dwell_ms != 50. or not np.isfinite(largest).all() or not np.isfinite(runner).all()
            or np.any(runner < 0) or np.any(largest < runner)):
        raise ValueError('Preserved task gates,50msdwell and finite nonnegative native rates required')
    bound = threshold_schedule(clock, start_hz=start_hz, floor_hz=floor_hz,
        plateau_fraction=plateau_fraction, floor_fraction=floor_fraction,
        window_ms=window_ms, stimulus_on_ms=stimulus_on_ms)
    gate = stimulus_on_ms+gate_fraction*window_ms
    if gate > clock[-1]:
        raise ValueError('Availability gate outside the actual native recording')
    gap = largest-runner; above = (largest > bound[None, :]) & (gap > 0.)
    passed = above & (clock >= gate)[None, :]
    restart = np.ones_like(passed)
    restart[:, 1:] = (~passed[:, :-1]) | (winner[:, 1:] != winner[:, :-1])
    ticks = np.arange(len(clock))[None, :]
    starts = np.maximum.accumulate(np.where((~passed) | restart, ticks, 0), axis=1)
    eligible = passed & (clock[None, :]-clock[starts]+1e-9 >= dwell_ms)
    rows = np.arange(len(largest)); at = np.argmax(eligible, axis=1); present = eligible[rows, at]
    ids, selected = rows[present], at[present]
    result = {key: np.full(len(rows), np.nan) for key in ('crossing_time_ms', 'neural_latency_ms',
        'confidence_rate_gap_hz', 'winner_rate_hz', 'runner_up_rate_hz', 'dwell_start_ms')}
    result.update(choice=np.full(len(rows), -1, dtype=np.int16), tie=np.zeros(len(rows), bool),
        timeout=~present, pre_stimulus_crossing=np.any(above[:, clock < stimulus_on_ms], axis=1),
        availability_gate_ms=np.full(len(rows), gate))
    result['choice'][ids] = winner[ids, selected]
    result['crossing_time_ms'][ids] = clock[selected]
    result['neural_latency_ms'][ids] = clock[selected]-stimulus_on_ms
    result['confidence_rate_gap_hz'][ids] = gap[ids, selected]
    result['winner_rate_hz'][ids] = largest[ids, selected]
    result['runner_up_rate_hz'][ids] = runner[ids, selected]
    result['dwell_start_ms'][ids] = clock[starts[ids, selected]]
    return result
