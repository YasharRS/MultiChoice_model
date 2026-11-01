"""Prospective causal output rule on unchanged Wang population activity.

Input rates are the existing causal 50 ms population rates in Hz, with physical
clock values in milliseconds. A unique leader must stay above-or-equal to the
rate threshold with strictly positive winner/runner-up gap. Its evidence area
starts at zero at the streak's first eligible sample. Each later interval uses
the previous sample's gap (left hold), in Hz*seconds. Leader changes, ties and
ineligibility reset both dwell and area. Decisions occur at the first END tick
meeting 50 ms dwell and the registered area, never at the streak's start.

An undecided path is a tie only if its final above-threshold equal-leading
streak lasts at least 50 ms; every other undecided path is a timeout. Past ties
do not censor a later choice. Tie/timeout clocks and gaps remain NaN.

This is a new observation rule, not a change to Wang's neuronal equations.
The fixed comparison tolerances only absorb floating-point integration error;
they are not adjustable behavioral parameters. No hard availability gate,
image/input labels, human outcomes, classifier probability or fallback choice
enters this computation.
"""
from __future__ import annotations
import numpy as np

RATE_THRESHOLDS_HZ=(10.,20.,30.,40.)
AREAS_HZ_S=(.5,1.,2.,4.,8.,16.)
DWELL_MS=50.
TIME_EPS_MS=1e-9
AREA_EPS_HZ_S=1e-10
RULE='gap_integral_same_winner'


def configurations():
    return [dict(id=f'gapint-h{h:g}-a{area:g}',rule=RULE,threshold_hz=h,
                 area_hz_s=area,dwell_ms=DWELL_MS,margin_hz=0.,gate_fraction=0.)
            for h in RATE_THRESHOLDS_HZ for area in AREAS_HZ_S]


def _registered(config):
    if not isinstance(config,dict):
        raise ValueError('A registered readout configuration dictionary required')
    keys=('threshold_hz','area_hz_s','dwell_ms','margin_hz','gate_fraction')
    values=[config.get(key) for key in keys]
    if (config.get('rule')!=RULE or not isinstance(config.get('id'),str) or not config['id']
            or any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.integer,np.floating)) for v in values)
            or not np.isfinite(values).all() or config['threshold_hz'] not in RATE_THRESHOLDS_HZ
            or config['area_hz_s'] not in AREAS_HZ_S or config['dwell_ms']!=DWELL_MS
            or config['margin_hz']!=0. or config['gate_fraction']!=0.):
        raise ValueError('Registered rate/area grid, 50 ms dwell, zero margin and no availability gate required')


def evaluate_integral(ordered,time_ms,configs=None,*,stimulus_on_ms=50.):
    """Return arrays(view, replica); derive all 24 views without neural simulation.

    Work is shared across the six area thresholds at each activity threshold.
    Only a contiguous streak long enough for the fixed dwell needs a local
    cumulative sum; this avoids cancellation from preceding unrelated streaks.
    Diagnostic area/dwell clocks are returned only for unique decisions.
    """
    configs=configurations() if configs is None else list(configs)
    largest=np.asarray(ordered['largest']);runner=np.asarray(ordered['runner_up']);winner=np.asarray(ordered['winner'])
    clock=np.asarray(time_ms)
    onset_valid=(not isinstance(stimulus_on_ms,(bool,np.bool_))
                 and isinstance(stimulus_on_ms,(int,float,np.integer,np.floating))
                 and np.isfinite(stimulus_on_ms) and stimulus_on_ms>=0)
    if (not configs or not np.isrealobj(largest) or not np.isrealobj(runner) or not np.isrealobj(clock)
            or largest.ndim!=2 or min(largest.shape)<1 or runner.shape!=largest.shape or winner.shape!=largest.shape
            or winner.dtype.kind not in 'iu' or np.any(winner<0) or np.any(winner>np.iinfo(np.int16).max)
            or clock.shape!=(largest.shape[1],)
            or not np.isfinite(largest).all() or not np.isfinite(runner).all() or np.any(runner<0) or np.any(largest<runner)
            or not np.isfinite(clock).all() or np.any(np.diff(clock)<=0)
            or not onset_valid):
        raise ValueError('Finite ordered population rates,integer leaders and increasing physical clock required')
    for config in configs:_registered(config)
    if len({c['id'] for c in configs})!=len(configs):raise ValueError('Distinct readout identities required')
    clock=clock.astype(float,copy=False);gap=largest.astype(float)-runner.astype(float)
    n,ticks=largest.shape;shape=len(configs),n
    result={name:np.full(shape,np.nan) for name in ('neural_latency_ms','confidence_rate_gap_hz',
             'crossing_time_ms','dwell_start_ms','integrated_gap_hz_s')}
    result.update(choice=np.full(shape,-1,dtype=np.int16),tie=np.zeros(shape,dtype=bool),timeout=np.ones(shape,dtype=bool))
    for h in sorted({c['threshold_hz'] for c in configs}):
        views=np.array([i for i,c in enumerate(configs) if c['threshold_hz']==h]);areas=np.array([configs[i]['area_hz_s'] for i in views])
        eligible=(largest>=h)&(gap>0)&(clock>=stimulus_on_ms)[None,:]
        tied=(largest>=h)&(gap==0)&(clock>=stimulus_on_ms)[None,:]
        for replica in range(n):
            passed=eligible[replica];same=winner[replica,1:]==winner[replica,:-1]
            starts=np.flatnonzero(passed & np.r_[True,(~passed[:-1])|(~same)])
            ends=np.flatnonzero(passed & np.r_[(~passed[1:])|(~same),True])
            unfinished=np.ones(len(views),dtype=bool)
            for start,end in zip(starts,ends):
                if clock[end]-clock[start]+TIME_EPS_MS<DWELL_MS:continue
                local_clock=clock[start:end+1]
                # Area at the first sample is exactly0; never count an interval
                # before the new eligible leader has actually been observed.
                integral=np.r_[0.,np.cumsum(gap[replica,start:end]*np.diff(local_clock)/1000.)]
                first_dwell=np.searchsorted(local_clock,clock[start]+DWELL_MS-TIME_EPS_MS,side='left')
                first_area=np.searchsorted(integral,areas-AREA_EPS_HZ_S,side='left')
                at=np.maximum(first_dwell,first_area);present=unfinished & (at<len(local_clock))
                if np.any(present):
                    selected=views[present];positions=at[present];indices=start+positions
                    result['choice'][selected,replica]=winner[replica,indices]
                    result['timeout'][selected,replica]=False
                    result['crossing_time_ms'][selected,replica]=clock[indices]
                    result['neural_latency_ms'][selected,replica]=clock[indices]-stimulus_on_ms
                    result['confidence_rate_gap_hz'][selected,replica]=gap[replica,indices]
                    result['dwell_start_ms'][selected,replica]=clock[start]
                    result['integrated_gap_hz_s'][selected,replica]=integral[positions]
                    unfinished[present]=False
                if not np.any(unfinished):break
            if np.any(unfinished) and tied[replica,-1]:
                not_tied=np.flatnonzero(~tied[replica]);start=int(not_tied[-1]+1) if len(not_tied) else 0
                if clock[-1]-clock[start]+TIME_EPS_MS>=DWELL_MS:
                    unresolved=views[unfinished];result['tie'][unresolved,replica]=True;result['timeout'][unresolved,replica]=False
    return result
