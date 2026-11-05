"""Declared mean-matched shot-noise change, preserving the class evidence.

Old capsule and fixed-parent guards are invoked unmodified for the retained
input. A separately registered physical intervention then changes event size
by a and event rate by 1/a. This is a new stochastic model, not a technical retry.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from behavioral.research import class_shared_coupling_input as old
from behavioral.research.class_shared_coupling_input import compare_fixed_parent,verify_fixed_parent
from behavioral.research.incumbent_precision_plan import CURRENT_PHASE,DATA_PHASE,AMPLITUDES
from decision.synaptic_precision import SynapticCircuit
from behavioral.pilot.common import sha


def metadata_capsule(capsule,batch):return old.metadata_capsule(capsule,batch)


def batch_input(capsule,batch,cfg):
    phase=batch['phase'];precision=phase in (DATA_PHASE,'background_control','rotating_control') and batch['index']>=4
    if not precision:
        e,g,slots,p,r,audit=old.batch_input(capsule,batch,cfg)
        if phase==CURRENT_PHASE:audit=dict(audit,technical_current_connection_anchor=True,scored_new_trial=False)
        return e,g,slots,p,r,audit
    physical=SynapticCircuit.from_dict(batch['setting']['circuit']);a=physical.sensory_event_scale
    retained=dict(physical.to_dict(),sensory_event_scale=1.)
    if a not in AMPLITUDES or retained!=capsule.manifest['parent']['circuit']:
        raise ValueError('Only registered event variance on exact fixed parent intrinsic parameters')
    neutral=deepcopy(batch);neutral['setting']['circuit']=retained
    e,g,slots,parent,r,audit=old.batch_input(capsule,neutral,cfg)
    if parent.to_dict()!=retained:raise ValueError('Parent physical input reconstruction differs')
    rates=r/a
    if not np.isfinite(rates).all() or np.any(rates<0) or np.any(rates*cfg.dt_ms/1000>1):
        raise ValueError('Invalid Poisson Hz domain; never clip')
    audit=dict(audit,declared_intervention='mean_matched_native_sensory_shot_noise',
        sensory_event_scale=a,compensating_rate_divisor=a,
        mean_sensory_conductance_preserved=True,nominal_shot_variance_ratio=a,
        no_added_Gaussian_noise=True,raw_evidence_unchanged=True)
    return e,g/a,slots,physical,rates,audit


def verify_current_anchor(raw,evidence,gain,job):
    spec=job['precision_input_anchor'];root=Path(__file__).resolve().parents[2]
    path=(root/spec['relative_path']).resolve()
    if not path.is_relative_to(root) or sha(path)!=spec['sha256'] or spec['version']!=1:
        raise ValueError('Current effective input anchor changed')
    with np.load(path,allow_pickle=False) as z:reference={n:z[n] for n in z.files}
    checks=compare_fixed_parent(reference,raw,evidence,gain)
    return dict(status='verified',anchor_sha256=spec['sha256'],checks=checks,
        source_ref=spec['ref'],source_version=1,source_batch=spec['batch'],
        technical_anchor_not_a_scored_new_trial=True)
