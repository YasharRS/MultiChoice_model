"""Same frozen visual evidence; explicit input audit for native Wang BO."""
from .frozen_case_capsule import FrozenCaseEvidenceCapsule as EvidenceCapsule
from behavioral.research.connector_gpu import batch_input as preserved_batch_input


def batch_input(capsule,batch,cfg):
    e,gain,valid,params,schedule=preserved_batch_input(capsule,batch,cfg)
    if (e.max()*gain*cfg.dt_ms/1000>1 or schedule.min()<0
            or set(capsule.cases)!={'causal-kernel'}):
        raise ValueError('Frozen reference or native Poisson domain changed')
    name=batch['setting']['evidence_case']
    audit=dict(spec=dict(evidence_case=name,mapping_sha256=capsule.cases[name]['mapping_sha256']),
        human_supervision_used=False,visual_TRAIN_only=True,per_image_normalization=False,
        probabilities_used_as_sensory_input=False,static_visual_TRAIN_q95=capsule.cases[name]['positive_scale95'],
        trials=[dict(slot=slot,**batch['items'][slot]) for slot in valid])
    return e,gain,valid,params,schedule,audit
