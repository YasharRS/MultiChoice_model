"""Explicit circuit-only NMDA extension of independently guarded frozen inputs.

Visual-only, protected-human and bounded-human links retain separate capsule
types and training declarations. Gamma changes the circuit, never evidence,
TRAIN scale, rate normalization, clock or class/source/slot alignment.
"""
from copy import deepcopy
from dataclasses import fields
from decision.extended import ExtendedCircuit as RetainedCircuit
from decision.nmda_charge import ExtendedCircuit as ChargeCircuit
from .frozen_case_capsule import FrozenCaseEvidenceCapsule
from .incumbent_wang_capsule import EvidenceCapsule as ProtectedHumanCapsule
from .native_aware_capsule import EvidenceCapsule as BoundedHumanCapsule
from . import wang_bo_capsule_v2, incumbent_wang_capsule, native_aware_capsule


def split_circuit(value):
    """Reject unknown fields instead of silently dropping the new amplitude."""
    physical = ChargeCircuit.from_dict(value)
    if value != physical.to_dict():
        raise ValueError('Explicit complete NMDA circuit identity required; unknown or inconsistent field')
    base = RetainedCircuit(**{f.name:getattr(physical,f.name) for f in fields(RetainedCircuit)})
    return physical, base


def input_backend(capsule):
    # Most-specific classes first. Human supervision cannot enter visual-only
    # routing by pretending to have a visual-only case name or matching shapes.
    if type(capsule) is BoundedHumanCapsule:
        return native_aware_capsule.batch_input, 'bounded_human_TRAIN'
    if type(capsule) is ProtectedHumanCapsule:
        return incumbent_wang_capsule.batch_input, 'protected_human_TRAIN'
    if type(capsule) is FrozenCaseEvidenceCapsule:
        return wang_bo_capsule_v2.batch_input, 'visual_TRAIN_only'
    raise TypeError('An exact independently guarded frozen capsule type is required')


def batch_input(capsule, batch, cfg):
    physical, base = split_circuit(batch['setting']['circuit'])
    preserved, declared_scope = input_backend(capsule)
    neutral = deepcopy(batch)
    neutral['setting']['circuit'] = base.to_dict()
    evidence, gain, slots, returned_base, schedule, audit = preserved(capsule, neutral, cfg)
    if returned_base.to_dict() != base.to_dict():
        raise ValueError('Retained neuronal parameters changed during sensory transport')
    audit = deepcopy(audit)
    if audit.get('visual_TRAIN_only') is True and audit.get('human_supervision_used') is False:
        actual_scope = 'visual_TRAIN_only'
    elif (audit.get('human_supervision_used') is True and audit.get('visual_TRAIN_only') is False
          and declared_scope != 'visual_TRAIN_only'):
        actual_scope = declared_scope
    else:
        raise ValueError('Actual input training scope is absent or inconsistent')
    audit['circuit_extension'] = dict(family='explicit_NMDA_conductance_full_Wang_v29',
        tau_nmda_ms=physical.tau_nmda_ms, nmda_conductance_scale=physical.nmda_conductance_scale,
        input_interface=declared_scope, upstream_training_scope=actual_scope, evidence_or_TRAIN_scale_changed=False,
        normalization_depends_on_image_or_noise=False, human_probabilities_used_as_rates=False)
    return evidence, gain, slots, physical, schedule, audit
