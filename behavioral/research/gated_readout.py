"""Prespecified causal decision-availability gates on unchanged Wang trajectories."""
import numpy as np
from decision.readout import threshold_readout

GATE_FRACTIONS=(0.,.25,.5,.75,1.)


def gated_readout(rates,time_ms,*,threshold_hz,window_ms,gate_fraction,stimulus_on_ms=50.):
    if gate_fraction not in GATE_FRACTIONS or not np.isfinite(window_ms) or window_ms<=0:raise ValueError('Unregistered input-relative readout gate')
    gate=stimulus_on_ms+gate_fraction*window_ms
    if gate>np.asarray(time_ms)[-1]:raise ValueError('Readout gate is outside the simulated interval')
    result=threshold_readout(rates,time_ms,threshold_hz=threshold_hz,stimulus_on_ms=gate)
    # Preserve the physical input-onset latency origin and the meaning of
    # prestimulus activity. Early crossings are ignored by an explicit gate;
    # no rate argmax or arbitrary tie breaker replaces the threshold rule.
    result['neural_latency_ms']=result['crossing_time_ms']-stimulus_on_ms
    result['pre_stimulus_crossing']=np.any(np.asarray(rates)[...,np.asarray(time_ms)<stimulus_on_ms]>threshold_hz,axis=(1,2))
    return result
