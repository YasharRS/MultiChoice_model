"""Registered mean-preserving compression through the neutral legacy input.

The legacy helper accepts only its historical expansion grid. Keep it intact;
apply the registered compression to raw evidence first, and call the preserved
schedule/slot/physical-parameter program at its bit-exact neutral contrast1.
"""
from copy import deepcopy
import math
import numpy as np
from .frozen_case_capsule import FrozenCaseEvidenceCapsule as EvidenceCapsule
from behavioral.research.connector_gpu import batch_input as preserved_batch_input


class MeanPreservingEvidence:
    def __init__(self,base,fraction):
        self.base=base;self.fraction=float(fraction)
        if not math.isfinite(self.fraction) or not 1/16<=self.fraction<=1:
            raise ValueError('Registered continuous compression domain is[1/16,1]')
    def __getattr__(self,name):return getattr(self.base,name)
    def evidence(self,name,item):
        e=self.base.evidence(name,item)
        if self.fraction==1:return e.copy()
        result=self.fraction*e+(1-self.fraction)*e.mean(axis=1,keepdims=True)
        if not np.allclose(result.sum(1),e.sum(1),rtol=1e-12,atol=1e-12):
            raise ValueError('Registered per-bin total was not preserved')
        return result


def batch_input(capsule,batch,cfg):
    view=MeanPreservingEvidence(capsule,batch['setting']['contrast'])
    neutral=deepcopy(batch);neutral['setting']['contrast']=1.
    e,gain,valid,params,schedule=preserved_batch_input(view,neutral,cfg)
    if (e.max()*gain*cfg.dt_ms/1000>1 or schedule.min()<0
            or set(capsule.cases)!={'causal-kernel'}):
        raise ValueError('Frozen reference or native Poisson domain changed')
    name=batch['setting']['evidence_case']
    audit=dict(spec=dict(evidence_case=name,mapping_sha256=capsule.cases[name]['mapping_sha256']),
        human_supervision_used=False,visual_TRAIN_only=True,per_image_normalization=False,
        probabilities_used_as_sensory_input=False,static_visual_TRAIN_q95=capsule.cases[name]['positive_scale95'],
        input_program='registered_mean_preserving_compression_then_neutral_legacy_schedule_v2',
        trials=[dict(slot=slot,**batch['items'][slot]) for slot in valid])
    return e,gain,valid,params,schedule,audit
