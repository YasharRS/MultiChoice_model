"""Leave the frozen sensory input unchanged while varying native background."""
import numpy as np
from behavioral.research.background_drive_plan import input_setting,checked_scale


def batch_input(capsule,batch,cfg):
    from behavioral.research.connector_gpu import batch_input as preserved_batch
    from decision.extended import ExtendedCircuit
    if cfg.dt_ms!=.1 or cfg.duration_ms!=3000. or cfg.stim_on_ms!=50. or cfg.batch_size!=20:
        raise ValueError('Preserve the validated full native clock and replica count')
    setting=batch['setting'];scale=checked_scale(setting['background_drive']['scale'],reference=True)
    expected=ExtendedCircuit(background_scale=scale)
    if setting['circuit']!=expected.to_dict():raise ValueError('Only the background coefficient may change')
    e,gain,valid,parameters,schedule=preserved_batch(capsule,batch,cfg)
    if parameters!=expected:raise ValueError('Actual runtime circuit parameter differs')
    if not np.isfinite(schedule).all() or np.any(schedule<0) or np.max(schedule)*.0001>1:
        raise ValueError('Native sensory rate outside generator domain')
    if np.any(schedule[:500]) or np.any(schedule[10500:]):raise ValueError('Sensory window changed')
    return e,gain,valid,parameters,schedule,dict(spec=dict(scale=scale),
        trials=[dict(slot=s,control=batch['items'][s].get('control'),sensory_transform_applied=False) for s in valid],
        original_mapping_sha256=capsule.cases[setting['evidence_case']]['mapping_sha256'],
        sensory_transform_applied=False,background_changed=scale!=1.,
        neural_equation_forms_changed=False,intrinsic_coefficient_changed=scale!=1.,
        image_normalization=False,full2000neuron_circuits_retained=True)
