"""Unmodified class-shared sensory transformation, new technical R0 anchor."""
from pathlib import Path
import numpy as np
from behavioral.research.class_shared_coupling_input import (
    metadata_capsule,compare_fixed_parent,verify_fixed_parent,batch_input as original_input)
from behavioral.research.incumbent_repeat_plan import CURRENT_PHASE
from behavioral.pilot.common import sha


def batch_input(capsule,batch,cfg):
    values=original_input(capsule,batch,cfg)
    if batch['phase']!=CURRENT_PHASE:return values
    e,g,slots,p,r,audit=values
    return e,g,slots,p,r,dict(audit,technical_current_connection_anchor=True,
        technical_anchor_not_a_scored_new_repeat=True)


def verify_current_anchor(raw,evidence,gain,job):
    spec=job['repeat_input_anchor'];root=Path(__file__).resolve().parents[2]
    path=(root/spec['relative_path']).resolve()
    if not path.is_relative_to(root) or sha(path)!=spec['sha256'] or spec['version']!=1:
        raise ValueError('Bound original K4t5 actual R0 anchor changed')
    with np.load(path,allow_pickle=False) as z:reference={n:z[n] for n in z.files}
    check=compare_fixed_parent(reference,raw,evidence,gain)
    return dict(status='verified',anchor_sha256=spec['sha256'],checks=check,
        source_ref=spec['ref'],source_version=1,source_batch=spec['batch'],
        technical_anchor_not_a_scored_new_trial=True)
