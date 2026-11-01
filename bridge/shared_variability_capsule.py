"""Explicit input-variability intervention around an unchanged frozen capsule.

No neural graph, image normalization, source mapping, gain, evidence window or
readout is changed. Direct circuit controls bypass the visual capsule as before;
their known deterministic input is an explicit circuit test, not a noisy-image
prediction. GPU qualification remains separate from these CPU input checks.
"""
from __future__ import annotations
from copy import deepcopy
import math
from behavioral.research.sensory_variability import CONDITIONS,transform


def checked_spec(value):
    if not isinstance(value,dict) or set(value)!={'condition','relative_sigma','seed'}:
        raise ValueError('An explicit condition, relative_sigma and fixed seed are required')
    condition=value['condition'];amplitude=value['relative_sigma'];seed=value['seed']
    if condition not in CONDITIONS:raise ValueError('Unknown sensory-variability intervention')
    if type(amplitude) not in (int,float) or not math.isfinite(amplitude) or not 0<=amplitude<=1.5:
        raise ValueError('One finite task-wide amplitude in[0,1.5] required')
    if (condition=='unchanged')!=(amplitude==0):raise ValueError('Zero amplitude is the unique unchanged reference')
    if type(seed) is not int or seed<0:raise ValueError('A nonnegative fixed integer seed is required')
    return dict(condition=condition,relative_sigma=float(amplitude),seed=seed)


class SharedVariabilityCapsule:
    def __init__(self,base,setting):
        self.base=base;self.setting=deepcopy(setting);self.spec=checked_spec(setting['sensory_variability']);self.audits=[]
        orders={'3class':('cow','dog','horse'),'4class':('car','cow','cup','pear')}
        if base.task not in orders or tuple(base.classes)!=orders[base.task]:
            raise ValueError('Explicit locked task/class order required')
        if (setting.get('evidence_case')!='causal-kernel' or setting.get('window_ms')!=1000.
                or setting.get('contrast')!=1. or setting.get('gain')!=({'3class':16.,'4class':8.}[base.task])):
            raise ValueError('This intervention changes input variability only; keep the registered current drive fixed')

    def __getattr__(self,name):return getattr(self.base,name)

    def evidence(self,name,item):
        if name!=self.setting['evidence_case']:raise ValueError('Wrong frozen evidence case')
        original=self.base.evidence(name,item)
        output,audit=transform(original,self.spec['condition'],task=self.base.task,source_id=item['source_id'],
            noise_level=item['noise_level'],repeat=item['repeat'],seed=self.spec['seed'],
            relative_sigma=self.spec['relative_sigma'],gain_hz=self.base.gain_hz(name,self.setting['gain']),
            dt_ms=.1,class_order=tuple(self.base.classes))
        self.audits.append(dict(audit,source_id=item['source_id'],split=item['split'],index=item['index'],repeat=item['repeat']))
        return output


def batch_input(capsule,batch,cfg):
    """Same five physical return arrays plus explicit image/control audit data."""
    from behavioral.research.connector_gpu import batch_input as original_batch_input
    if cfg.dt_ms!=.1 or cfg.duration_ms!=3000. or cfg.stim_on_ms!=50. or cfg.batch_size!=20:
        raise ValueError('The validated native clock and twenty isolated circuits remain fixed')
    wrapped=SharedVariabilityCapsule(capsule,batch['setting'])
    evidence,gain,valid,parameters,schedule=original_batch_input(wrapped,batch,cfg)
    audits=[];next_image=iter(wrapped.audits)
    for slot,item in enumerate(batch['items']):
        if item is None:continue
        if 'control' in item:
            audits.append(dict(slot=slot,control=item['control'],sensory_variability_applied=False,
                interpretation='Known direct circuit-drive control; no image/vision-uncertainty transformation'))
        else:
            audit=next(next_image);audits.append(dict(audit,slot=slot,sensory_variability_applied=True))
    return evidence,gain,valid,parameters,schedule,dict(spec=wrapped.spec,trials=audits,
        original_mapping_sha256=capsule.cases[batch['setting']['evidence_case']]['mapping_sha256'],
        neural_equations_changed=False,background_changed=False,image_normalization=False)
