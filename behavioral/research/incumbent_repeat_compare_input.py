"""Declared frozen a1/a1.5 conversion, retaining both original input guards."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from behavioral.research.class_shared_coupling_input import metadata_capsule,compare_fixed_parent,verify_fixed_parent
from behavioral.research import incumbent_repeat_input as static
from behavioral.research import incumbent_precision_input as precision
from behavioral.research import incumbent_precision_plan as precision_plan
from behavioral.research.incumbent_repeat_compare_plan import CURRENT_PHASE,VARIANCE_ANCHOR_PHASE,DATA_PHASE
from behavioral.pilot.common import sha


def batch_input(capsule,batch,cfg):
    a=batch['setting']['circuit']['sensory_event_scale']
    if a==1.:
        return static.batch_input(capsule,batch,cfg)
    if a!=1.5 or batch['phase'] not in (DATA_PHASE,VARIANCE_ANCHOR_PHASE):
        raise ValueError('Only locked a1.5 image conversion, no extra precision grid')
    neutral=deepcopy(batch);neutral['phase']=precision_plan.DATA_PHASE
    e,g,slots,p,r,audit=precision.batch_input(capsule,neutral,cfg)
    audit=dict(audit,frozen_comparative_precision_condition=1.5,
        technical_a1p5_anchor_not_extra_repeat=batch['phase']==VARIANCE_ANCHOR_PHASE)
    return e,g,slots,p,r,audit


def verify_current_anchor(raw,evidence,gain,job):
    return static.verify_current_anchor(raw,evidence,gain,job)


def verify_variance_anchor(raw,evidence,gain,job):
    root=Path(__file__).resolve().parents[2];spec=job['repeat_compare_variance_anchor']
    path=(root/spec['relative_path']).resolve()
    if not path.is_relative_to(root) or spec['version']!=1 or sha(path)!=spec['sha256']:
        raise ValueError('Bound measured a1.5 R0 fixture changed')
    with np.load(path,allow_pickle=False) as z:reference={n:z[n] for n in z.files}
    checks=compare_fixed_parent(reference,raw,evidence,gain)
    return dict(status='verified',anchor_sha256=spec['sha256'],checks=checks,
        source_ref=spec['ref'],source_version=1,source_batch=spec['batch'],
        technical_anchor_not_a_scored_new_trial=True,precision_condition=1.5)
