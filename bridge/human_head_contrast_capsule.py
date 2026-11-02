"""Fixed-total-drive compression of the four registered K3 human heads.

Keep the original pilot's contrast guard intact. The separately registered
compression uses the already qualified deterministic compression formula.
"""
from copy import deepcopy
from .input_compression_capsule import InputCompressionCapsule,checked_spec


class HumanHeadCompressionCapsule(InputCompressionCapsule):
    def __init__(self,base,setting):
        self.base=base;self.setting=deepcopy(setting);self.spec=checked_spec(setting['input_compression']);self.audits=[]
        name=setting.get('evidence_case')
        if (base.task!='3class' or tuple(base.classes)!=('cow','dog','horse')
                or name not in ('causal-kernel',*base.human_contexts)
                or setting.get('gain')!=16. or setting.get('window_ms')!=1000. or setting.get('contrast')!=1.
                or self.spec['gain_fraction']!=1. or self.spec['contrast_fraction'] not in (1.,.5,.25)
                or name=='causal-kernel' and self.spec['contrast_fraction']!=1.):
            raise ValueError('Only registered K3humanheads and fixed-drive contrasts0.5/0.25 or exactreference1 are permitted')


def batch_input(capsule,batch,cfg):
    from behavioral.research.connector_gpu import batch_input as original
    if (cfg.n_choices!=3 or cfg.dt_ms!=.1 or cfg.duration_ms!=3000. or cfg.stim_on_ms!=50.
            or cfg.stim_off_ms!=1050. or cfg.batch_size!=20):raise ValueError('Exact full-K3 circuit clock required')
    wrapped=HumanHeadCompressionCapsule(capsule,batch['setting'])
    e,g,valid,p,schedule=original(wrapped,batch,cfg);pending=iter(wrapped.audits);audits=[]
    for slot,item in enumerate(batch['items']):
        if item is None:continue
        if 'control' in item:audits.append(dict(slot=slot,control=item['control'],input_compression_applied=False))
        else:audits.append(dict(next(pending),slot=slot,input_compression_applied=True))
    return e,g,valid,p,schedule,dict(spec=wrapped.spec,trials=audits,
        original_mapping_sha256=capsule.cases[batch['setting']['evidence_case']]['mapping_sha256'],
        neural_equations_changed=False,background_changed=False,image_normalization=False,
        deterministic_class_symmetric_transform=True,human_supervision_used=batch['setting']['evidence_case']!='causal-kernel')
