"""Prospective exact-policy dispatch for frozen SNN/Wang confirmation.

The preserved locked_readout and neuronal executors remain unchanged. Legacy
and ungated sustained rules delegate to the preserved implementation. The new
gated rule observes a fresh dwell after availability and reports its END relative
to physical sensory onset50ms, using the existing registered causal algorithm.
This helper alone is neither parallel-backend adoption nor a new neural run.
"""
import numpy as np
from behavioral.pilot.common import THRESHOLDS
from . import locked_readout as preserved
from .dominance_readout import population_order
from .gated_sustained_readout import evaluate_gated

GATED_RULE='gated_sustained_same_winner'


def validate_policy(spec):
    rule=spec.get('rule','threshold_gate')
    if rule!=GATED_RULE:return preserved.validate_policy(spec)
    values=[spec.get(key) for key in ('threshold_hz','margin_hz','dwell_ms','gate_fraction')]
    if (any(isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)) for value in values)
            or not np.isfinite(values).all() or spec['threshold_hz'] not in THRESHOLDS
            or spec['margin_hz'] not in (0.,5.) or spec['dwell_ms'] not in (50.,100.)
            or spec['gate_fraction'] not in (0.,.25,.5,.75,1.)):
        raise ValueError('Unregistered gated threshold, margin, dwell or availability')
    return rule


def apply_policy(rates,time_ms,spec,*,window_ms):
    rule=validate_policy(spec)
    if rule!=GATED_RULE:return preserved.apply_policy(rates,time_ms,spec,window_ms=window_ms)
    rates=np.asarray(rates);clock=np.asarray(time_ms)
    if rates.ndim!=3 or clock.ndim!=1 or rates.shape[-1]!=len(clock):
        raise ValueError('Aligned native population trajectory and physical clock required')
    values=evaluate_gated(population_order(rates),clock,[dict(spec,id='locked')],
                          window_ms=window_ms,stimulus_on_ms=50.)
    return {key:value[0] for key,value in values.items()}


def row_metadata(spec):
    rule=validate_policy(spec)
    if rule!=GATED_RULE:return preserved.row_metadata(spec)
    return dict(readout_rule=rule,readout_dwell_ms=spec['dwell_ms'],readout_margin_hz=spec['margin_hz'])


def require_row_policy(row,spec):
    rule=validate_policy(spec)
    if rule!=GATED_RULE:return preserved.require_row_policy(row,spec)
    if row['threshold_hz']!=spec['threshold_hz'] or row['readout_gate_fraction']!=spec['gate_fraction']:
        raise ValueError('Locked gated activity threshold or availability changed')
    if any(row.get(key)!=value for key,value in row_metadata(spec).items()):
        raise ValueError('Locked gated sustained rule, margin or dwell changed')
