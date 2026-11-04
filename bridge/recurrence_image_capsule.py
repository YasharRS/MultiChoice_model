"""True recurrent ablation with unchanged guarded visual/human input capsules.

Only the physical recurrent switches differ. Evidence, static TRAIN scale,
sensory programs, training declarations and zero/causal rules are retained.
"""
from copy import deepcopy
from dataclasses import fields
from decision.extended import ExtendedCircuit as RetainedCircuit
from decision.recurrence_ablation import RecurrenceCircuit
from .nmda_charge_capsule import input_backend


def split_circuit(value):
    physical=RecurrenceCircuit.from_dict(value)
    if physical.nmda_conductance_scale!=1.:
        raise ValueError('Recurrent ablation does not introduce a new NMDA-amplitude parameter')
    base=RetainedCircuit(**{f.name:getattr(physical,f.name) for f in fields(RetainedCircuit)})
    return physical,base


def batch_input(capsule,batch,cfg):
    physical,base=split_circuit(batch['setting']['circuit'])
    retained,scope=input_backend(capsule);neutral=deepcopy(batch)
    neutral['setting']['circuit']=base.to_dict()
    evidence,gain,slots,returned,schedule,audit=retained(capsule,neutral,cfg)
    if returned.to_dict()!=base.to_dict():raise ValueError('Sensory dispatch changed retained physical parameters')
    if scope=='visual_TRAIN_only':
        if not audit.get('visual_TRAIN_only') or audit.get('human_supervision_used'):
            raise ValueError('Visual-only scope changed')
    elif not (audit.get('visual_TRAIN_only') is False and audit.get('human_supervision_used') is True):
        # A human-aware capsule can also contain its explicitly visual control.
        if not(audit.get('visual_TRAIN_only') is True and audit.get('human_supervision_used') is False):
            raise ValueError('Human-aware capsule has no explicit training declaration')
    audit=deepcopy(audit)
    audit['circuit_extension']=dict(family='true_recurrent_transmission_ablation_full2000_v30',
        recurrent_E_switch=physical.recurrent_E_switch,recurrent_I_switch=physical.recurrent_I_switch,
        input_interface=scope,evidence_or_TRAIN_scale_changed=False,
        normalization_depends_on_image_or_noise=False,human_probabilities_used_as_rates=False)
    return evidence,gain,slots,physical,schedule,audit
