"""Unchanged frozen visual sensory schedule plus explicit background metadata."""
from copy import deepcopy
import numpy as np
from .frozen_case_capsule import FrozenCaseEvidenceCapsule as EvidenceCapsule
from behavioral.research.connector_gpu import batch_input as preserved_input
from decision.background_variance import BackgroundVarianceCircuit


def batch_input(capsule,batch,cfg):
    setting=batch['setting'];spec=setting['background_variance'];eta=spec['eta']
    params=BackgroundVarianceCircuit(background_jump_scale=eta)
    if (set(spec)!={'eta'} or eta not in (1.,1.5,2.) or setting['circuit']!=params.to_dict()
            or setting['evidence_case']!='causal-kernel' or setting['contrast']!=1.
            or setting['gain']!={3:16.,4:8.}[cfg.n_choices] or setting['window_ms']!=1000.
            or cfg.dt_ms!=.1 or cfg.duration_ms!=3000. or cfg.stim_on_ms!=50.
            or cfg.stim_off_ms!=1050. or cfg.batch_size!=20):
        raise ValueError('Only background variance may change on the exact frozen input/clock')
    neutral=deepcopy(batch);neutral['setting']['circuit']=params.extended().to_dict()
    e,gain,valid,base,schedule=preserved_input(capsule,neutral,cfg)
    if (base!=params.extended() or set(capsule.cases)!={'causal-kernel'}
            or np.any(schedule[:500]) or np.any(schedule[10500:])
            or not np.isfinite(schedule).all() or np.any(schedule<0) or np.max(schedule)*.0001>1):
        raise ValueError('Frozen evidence, sensory clock or physical Hz domain differs')
    audit=dict(spec=dict(eta=float(eta)),human_supervision_used=False,visual_TRAIN_only=True,
        sensory_transform_applied=False,per_image_normalization=False,probabilities_used_as_sensory_input=False,
        original_mapping_sha256=capsule.cases['causal-kernel']['mapping_sha256'],
        static_visual_TRAIN_q95=capsule.cases['causal-kernel']['positive_scale95'],
        trials=[dict(slot=slot,**batch['items'][slot]) for slot in valid])
    return e,gain,valid,params,schedule,audit
