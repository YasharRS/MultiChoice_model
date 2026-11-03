import numpy as np
import pytest

from decision.config import WangConfig
from decision.nmda_charge import ExtendedCircuit
from bridge import nmda_charge_capsule as adapter
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from bridge.incumbent_wang_capsule import EvidenceCapsule as ProtectedHumanCapsule
from bridge.native_aware_capsule import EvidenceCapsule as BoundedHumanCapsule


@pytest.mark.parametrize('capsule_type,scope', [
    (FrozenCaseEvidenceCapsule,'visual_TRAIN_only'),
    (ProtectedHumanCapsule,'protected_human_TRAIN'),
    (BoundedHumanCapsule,'bounded_human_TRAIN'),
])
def test_training_scopes_remain_explicit(capsule_type,scope):
    # Synthetic type routing only: no constructor/model proof is claimed here.
    capsule=object.__new__(capsule_type)
    _,declared=adapter.input_backend(capsule)
    assert declared==scope
    class Impersonator(capsule_type):
        pass
    with pytest.raises(TypeError):adapter.input_backend(object.__new__(Impersonator))


def test_unknown_circuit_knobs_are_not_silently_ignored():
    parameters=ExtendedCircuit(tau_nmda_ms=75.,nmda_conductance_scale=1.3294215237444917)
    value=parameters.to_dict()
    physical,base=adapter.split_circuit(value)
    assert physical==parameters
    assert base.tau_nmda_ms==75.
    with pytest.raises(ValueError):adapter.split_circuit(dict(value,unregistered_parameter=1.))
    with pytest.raises(ValueError):adapter.split_circuit(dict(value,effective_w_plus=1.9))


def test_circuit_change_leaves_all_thirty_bins_rates_slots_and_audit_unchanged(monkeypatch):
    cfg=WangConfig(3,stim_off_ms=1050.)
    physical=ExtendedCircuit(tau_nmda_ms=75.,nmda_conductance_scale=1.3294215237444917)
    batch=dict(setting=dict(circuit=physical.to_dict()))
    evidence=np.arange(20*30*3,dtype=np.float64).reshape(20,30,3)
    schedule=np.arange(30000*20*3,dtype=np.float64).reshape(30000,20,3)
    audit=dict(human_supervision_used=False,visual_TRAIN_only=True,
               static_visual_TRAIN_q95=.8100139739149754,probabilities_used_as_sensory_input=False)
    def preserved(capsule,neutral,actual_cfg):
        assert 'nmda_conductance_scale' not in neutral['setting']['circuit']
        assert actual_cfg is cfg
        _,base=adapter.split_circuit(batch['setting']['circuit'])
        return evidence,42.,[0,3],base,schedule,audit
    # A human-capable capsule can carry the original visual replay anchor.
    # Its actual selected input, not the wrapper class, determines supervision.
    monkeypatch.setattr(adapter,'input_backend',lambda c:(preserved,'bounded_human_TRAIN'))
    output=adapter.batch_input(object(),batch,cfg)
    assert output[0] is evidence and output[4] is schedule
    assert output[1:3]==(42.,[0,3])
    assert output[3]==physical
    assert all(output[5][k]==v for k,v in audit.items())
    assert output[5]['circuit_extension']['upstream_training_scope']=='visual_TRAIN_only'
    assert output[5]['circuit_extension']['input_interface']=='bounded_human_TRAIN'
    assert 'circuit_extension' not in audit
