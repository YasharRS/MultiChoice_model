"""Compact causal dominance views of the same real Wang spike trajectories.

This changes a diagnostic observation rule, never the neural simulation or its
repetition count. Equal largest rates cannot produce a pool-index tie breaker.
"""
from __future__ import annotations
import numpy as np

THRESHOLDS=(5.,10.,15.,20.,25.,30.,35.,40.)
MARGINS=(1/24,1.,2.,5.,10.,20.)
GATES=(0.,.25,.5,.75,1.)


def configuration_grid():
    return [dict(id=f'h{h:g}-m{m:.12g}-g{g:g}',rule='causal_activity_and_dominance',
        threshold_hz=h,margin_hz=m,gate_fraction=g) for h in THRESHOLDS for m in MARGINS for g in GATES]


def evaluate(ordered,time_ms,window_ms,configs=None):
    configs=configuration_grid() if configs is None else list(configs)
    clock=np.asarray(time_ms,dtype=float);largest=np.asarray(ordered['largest']);runner=np.asarray(ordered['runner_up']);winner=np.asarray(ordered['winner'])
    if (largest.ndim!=2 or runner.shape!=largest.shape or winner.shape!=largest.shape or clock.shape!=(largest.shape[1],)
            or not len(clock) or not np.isfinite(clock).all() or np.any(np.diff(clock)<=0)
            or not np.isfinite(largest).all() or not np.isfinite(runner).all() or np.any(runner<0) or np.any(largest<runner)
            or not np.isfinite(window_ms) or window_ms<=0 or not configs):
        raise ValueError('Finite population order, increasing physical clock and positive evidence window required')
    if len({c['id'] for c in configs})!=len(configs):raise ValueError('Distinct registered view identities required')
    n=len(largest);shape=(len(configs),n);row=np.arange(n);gap=largest-runner
    result={key:np.full(shape,np.nan) for key in ('crossing_time_ms','neural_latency_ms','confidence_rate_gap_hz','winner_rate_hz','runner_up_rate_hz')}
    result.update(choice=np.full(shape,-1,dtype=np.int16),tie=np.zeros(shape,bool),timeout=np.ones(shape,bool),
        pre_stimulus_crossing=np.zeros(shape,bool),at_availability_gate=np.zeros(shape,bool))
    cache={}
    for index,c in enumerate(configs):
        h,m,g=c['threshold_hz'],c['margin_hz'],c['gate_fraction']
        if (not np.isfinite([h,m,g]).all() or h<=0 or m<=0 or not 0<=g<=1 or c['rule']!='causal_activity_and_dominance'):
            raise ValueError('Positive activity/margin and an explicit0-to1 availability gate required')
        gate=50.+g*window_ms;offset=int(np.searchsorted(clock,gate))
        if offset>=len(clock):raise ValueError('Availability gate exceeds the simulated interval')
        key=h,m
        if key not in cache:
            passed=(largest>h)&(gap>m)
            cache[key]=(passed,np.any(passed[:,clock<50.],axis=1))
        passed,pre=cache[key]
        ticks=np.argmax(passed[:,offset:],axis=1)+offset
        # bool argmax stops at the first True. Checking that element avoids a
        # second full any() scan and still distinguishes an all-False suffix.
        present=passed[row,ticks];ids=row[present];at=ticks[present]
        result['choice'][index,ids]=winner[ids,at]
        result['timeout'][index]=~present;result['pre_stimulus_crossing'][index]=pre
        result['at_availability_gate'][index]=present&(ticks==offset)
        result['crossing_time_ms'][index,ids]=clock[at]
        result['neural_latency_ms'][index,ids]=clock[at]-50.
        result['confidence_rate_gap_hz'][index,ids]=gap[ids,at]
        result['winner_rate_hz'][index,ids]=largest[ids,at];result['runner_up_rate_hz'][index,ids]=runner[ids,at]
    return result
