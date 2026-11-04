"""Explicit mean-matched sensory event size on guarded frozen current inputs."""
from copy import deepcopy
from dataclasses import fields
from decision.extended import ExtendedCircuit as RetainedCircuit
from decision.synaptic_precision import SynapticCircuit,mean_matched_schedule
from decision.inputs import RateSchedule
from .nmda_charge_capsule import input_backend


def split_circuit(value):
    physical=SynapticCircuit.from_dict(value)
    if value!=physical.to_dict():raise ValueError('Complete canonical physical synaptic identity required')
    base=RetainedCircuit(**{f.name:getattr(physical,f.name) for f in fields(RetainedCircuit)})
    return physical,base


def batch_input(capsule,batch,cfg):
    physical,base=split_circuit(batch['setting']['circuit'])
    retained,scope=input_backend(capsule);neutral=deepcopy(batch);neutral['setting']['circuit']=base.to_dict()
    e,reference_gain,slots,returned,reference_schedule,audit=retained(capsule,neutral,cfg)
    if returned.to_dict()!=base.to_dict():raise ValueError('Frozen input changed retained parameters')
    if scope=='visual_TRAIN_only':
        if not audit.get('visual_TRAIN_only') or audit.get('human_supervision_used'):raise ValueError('Wrong visual training scope')
    elif not((audit.get('visual_TRAIN_only') is False and audit.get('human_supervision_used') is True)
            or (audit.get('visual_TRAIN_only') is True and audit.get('human_supervision_used') is False)):
        raise ValueError('Missing explicit human-aware training declaration')
    divisor=physical.sensory_event_scale*physical.ampa_decay_ms/2.
    schedule=mean_matched_schedule(RateSchedule(reference_schedule),cfg,physical).rates_hz
    physical_gain=reference_gain/divisor
    audit=deepcopy(audit)
    audit['circuit_extension']=dict(family='mean_matched_sensory_event_precision_full2000_v30',
        sensory_event_scale=physical.sensory_event_scale,ampa_decay_ms=physical.ampa_decay_ms,
        reference_gain_hz=reference_gain,physical_rate_gain_hz=physical_gain,
        physical_rate_divisor=divisor,input_interface=scope,
        isolated_expected_sensory_AMPA_area_matched=True,network_firing_or_decisions_matched=False,
        normalization_depends_on_image_or_noise=False,human_probabilities_used_as_rates=False,
        evidence_or_TRAIN_scale_changed=False)
    return e,physical_gain,slots,physical,schedule,audit
