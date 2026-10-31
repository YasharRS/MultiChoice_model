"""Apply the declared fixed policy to a complete native population trajectory.

No threshold-gate approximation of a sustained policy is permitted. Dwell
decisions occur at the end of the observed interval, without backdating.
"""
import numpy as np
from behavioral.pilot.common import THRESHOLDS
from behavioral.research.gated_readout import gated_readout,GATE_FRACTIONS
from behavioral.research.sustained_readout import evaluate
from behavioral.research.dominance_readout import population_order


def validate_policy(spec):
    rule=spec.get('rule','threshold_gate');h=spec['threshold_hz']
    if h not in THRESHOLDS:raise ValueError('Unregistered fixed threshold')
    if rule in ('threshold_gate','legacy_threshold_gate'):
        if spec['gate_fraction'] not in GATE_FRACTIONS or spec.get('dwell_ms',0.)!=0. or spec.get('margin_hz') not in (None,0.):
            raise ValueError('A threshold gate cannot stand in for a sustained policy')
    elif rule=='sustained_same_winner':
        if spec.get('gate_fraction')!=0. or spec.get('dwell_ms') not in (50.,100.) or spec.get('margin_hz') not in (0.,5.):
            raise ValueError('Unregistered same-winner margin/dwell or nonzero availability gate')
    else:raise ValueError('Unknown locked decision policy')
    return rule


def apply_policy(rates,time_ms,spec,*,window_ms):
    rule=validate_policy(spec)
    rates=np.asarray(rates);clock=np.asarray(time_ms)
    if rates.ndim!=3 or rates.shape[-1]!=len(clock):raise ValueError('Aligned native population trajectory required')
    if rule in ('threshold_gate','legacy_threshold_gate'):
        return gated_readout(rates,clock,threshold_hz=spec['threshold_hz'],window_ms=window_ms,gate_fraction=spec['gate_fraction'])
    result=evaluate(population_order(rates),clock,[dict(spec,id='locked')])
    return {key:value[0] for key,value in result.items()}


def row_metadata(spec):
    rule=validate_policy(spec)
    if rule!='sustained_same_winner':return {}
    return dict(readout_rule=rule,readout_dwell_ms=spec['dwell_ms'],readout_margin_hz=spec['margin_hz'])


def require_row_policy(row,spec):
    validate_policy(spec)
    if row['threshold_hz']!=spec['threshold_hz'] or row['readout_gate_fraction']!=spec['gate_fraction']:
        raise ValueError('Locked decision readout changed')
    if any(row.get(key)!=value for key,value in row_metadata(spec).items()):
        raise ValueError('Locked sustained readout margin, dwell or rule changed')
