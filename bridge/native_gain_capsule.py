"""One task-wide quarter-gain intervention on the fixed ten K4 human heads."""
from copy import deepcopy
from .input_compression_capsule import InputCompressionCapsule,checked_spec
from .native_link_capsule import NativeLinkEvidenceCapsule


class NativeGainCapsule(InputCompressionCapsule):
    def __init__(self,base,setting):
        self.base=base;self.setting=deepcopy(setting);self.spec=checked_spec(setting['input_compression']);self.audits=[]
        name=setting.get('evidence_case');expected=1. if name=='causal-kernel' else .25
        if (base.task!='4class' or tuple(base.classes)!=('car','cow','cup','pear')
                or name not in ('causal-kernel',*base.human_contexts) or setting.get('gain')!=8.
                or setting.get('window_ms')!=1000. or setting.get('contrast')!=1.
                or self.spec!=dict(gain_fraction=expected,contrast_fraction=1.)):
            raise ValueError('Only exact K4 controls or the registered quarter-gain human heads')


def batch_input(capsule,batch,cfg):
    from behavioral.research.connector_gpu import batch_input as original
    if (cfg.n_choices!=4 or cfg.dt_ms!=.1 or cfg.duration_ms!=3000. or cfg.stim_on_ms!=50.
            or cfg.stim_off_ms!=1050. or cfg.batch_size!=20):raise ValueError('Exact full K4 clock required')
    wrapped=NativeGainCapsule(capsule,batch['setting']);e,g,valid,p,schedule=original(wrapped,batch,cfg)
    pending=iter(wrapped.audits);trials=[]
    for slot,item in enumerate(batch['items']):
        if item is None:continue
        trials.append(dict(slot=slot,control=item['control'],input_compression_applied=False) if 'control' in item else dict(next(pending),slot=slot,input_compression_applied=True))
    return e,g,valid,p,schedule,dict(spec=wrapped.spec,trials=trials,original_mapping_sha256=capsule.cases[batch['setting']['evidence_case']]['mapping_sha256'],
        neural_equations_changed=False,background_changed=False,image_normalization=False,head_weights_changed=False,
        deterministic_class_symmetric_transform=True,human_supervision_used=batch['setting']['evidence_case']!='causal-kernel')
