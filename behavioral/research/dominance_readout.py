"""A separate causal decision rule on the unchanged full-Wang spike traces.

A choice requires both activity and a positive winner/runner-up rate margin.
Equal maxima cannot produce a choice; unresolved competition is a timeout.
This rule never changes a neuron or manufactures a response for zero activity.
"""
from __future__ import annotations
import numpy as np

MARGINS_HZ=(5.,10.,20.)


def population_order(rates_hz):
    rates=np.asarray(rates_hz,dtype=float)
    if rates.ndim!=3 or min(rates.shape)<1 or rates.shape[1]<2 or not np.isfinite(rates).all() or np.any(rates<0):
        raise ValueError('Finite nonnegative replica/population/time rates required')
    top=np.partition(rates,-2,axis=1)
    return dict(winner=np.argmax(rates,axis=1),largest=top[:,-1,:],runner_up=top[:,-2,:])


def dominance_readout(ordered,time_ms,*,threshold_hz,margin_hz,stimulus_on_ms=50.):
    times=np.asarray(time_ms,dtype=float);largest=ordered['largest'];runner=ordered['runner_up']
    if (times.shape!=(largest.shape[-1],) or not np.isfinite(times).all() or np.any(np.diff(times)<=0) or
            not np.isfinite([threshold_hz,margin_hz,stimulus_on_ms]).all() or
            threshold_hz<=0 or margin_hz<=0 or stimulus_on_ms<0):
        raise ValueError('Increasing physical times and positive activity/margin thresholds required')
    gap=largest-runner;crossed=(largest>threshold_hz)&(gap>margin_hz)
    eligible=crossed&(times>=stimulus_on_ms)[None,:];present=np.any(eligible,axis=1);index=np.argmax(eligible,axis=1)
    n=len(present);choice=np.full(n,-1,dtype=np.int16);clock=np.full(n,np.nan);measured_gap=np.full(n,np.nan)
    winner_rate=np.full(n,np.nan);runner_rate=np.full(n,np.nan);rows=np.flatnonzero(present);ticks=index[present]
    choice[rows]=ordered['winner'][rows,ticks];clock[rows]=times[ticks];measured_gap[rows]=gap[rows,ticks]
    winner_rate[rows]=largest[rows,ticks];runner_rate[rows]=runner[rows,ticks]
    return dict(choice=choice,crossing_time_ms=clock,neural_latency_ms=clock-stimulus_on_ms,
        confidence_rate_gap_hz=measured_gap,tie=np.zeros(n,dtype=bool),timeout=~present,
        pre_stimulus_crossing=np.any(crossed&(times<stimulus_on_ms)[None,:],axis=1),
        winner_rate_hz=winner_rate,runner_up_rate_hz=runner_rate)
