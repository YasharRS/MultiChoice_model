"""One acquisition observation per physical Wang circuit, profiling readout.

Gated views share a neural path. They are nuisance readout choices, never extra
circuits or independent replications. Coarse CV ranks acquisition proposals;
only converged calibration and new native trials can establish model quality.
"""
from __future__ import annotations
import copy
import numpy as np
from .gated_readout import GATE_FRACTIONS
from .extended_plan import PARAMETER_ORDER


def profile_cases(report):
    if report.get('status')!='complete' or report.get('calibration_status')!='coarse_only':
        raise ValueError('Completed coarse TRAIN-fold CV is required for acquisition')
    groups={}
    for case in report['cases']:
        setting=case['setting'];physical=setting.get('physical_candidate_id')
        if physical is None or setting.get('readout_gate_fraction') not in GATE_FRACTIONS:
            raise ValueError('Require the identical prespecified causal gate family')
        groups.setdefault(physical,[]).append(case)
    result=copy.deepcopy(report);result['cases']=[];result.pop('nominees',None)
    for physical,cases in groups.items():
        identities={tuple(c['setting']['circuit'][p] for p in PARAMETER_ORDER) for c in cases}
        sensory={tuple(c['setting'].get(p) for p in ('gain','contrast','window_ms','evidence_case','mapping_sha256')) for c in cases}
        if len(identities)!=1 or len(sensory)!=1:raise ValueError('A physical circuit has conflicting parameters or sensory input')
        valid=[]
        for c in cases:
            if 'aggregate' not in c:continue
            folds=c.get('folds',[])
            if c.get('status')!='coarse_only' or len(folds)!=10 or any('validation' not in f for f in folds):
                raise ValueError('Acquisition score requires all ten validation folds')
            if not np.isfinite(c['aggregate']['total']):raise ValueError('Nonfinite CV score')
            valid.append(c)
        chosen=min(valid,key=lambda c:(c['aggregate']['total'],c['setting']['readout_gate_fraction'],abs(c['threshold_hz']-25))) if valid else cases[0]
        row=copy.deepcopy(chosen);row['profiled_candidate_id']=row['setting']['id'];row['setting']['id']=physical
        if not valid:row.pop('aggregate',None)
        result['cases'].append(row)
    result.update(schema='profiled_causal_wang_acquisition_cv_v1',
        acquisition_only=True,readout_gate_fractions=list(GATE_FRACTIONS),new_neural_simulations=0,
        physical_circuit_observations=len(groups),views_are_not_independent_repetitions=True,
        final_model_fit_claimed=False)
    return result
