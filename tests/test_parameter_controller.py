from copy import deepcopy
import pytest
from behavioral.pilot.common import sha
from tools.finish_parameter_screen_stage import common_control_gates


def test_human_fitting_requires_the_same_measured_control_gate_for_both_circuits(tmp_path):
    endpoints=tmp_path/'native.jsonl';endpoints.write_text('actual measured outcomes')
    bank=dict(schema='verified_intrinsic_R3_dominance_bank_v1',status='verified',
              registered_views=[dict(id='early',gate_fraction=0.),dict(id='late',gate_fraction=.75)],
              jobs=[dict(endpoint_path=str(endpoints),endpoint_sha256=sha(endpoints),threshold_eligibility={
                  'original-early':{'25.0':True},'original-late':{'25.0':True},
                  'candidate-early':{'25.0':False},'candidate-late':{'25.0':True}})])
    assert common_control_gates(bank,['original','candidate'])==[.75]
    bad=deepcopy(bank);bad['jobs'][0]['threshold_eligibility']['candidate-late']['25.0']=False
    assert common_control_gates(bad,['original','candidate'])==[]
    endpoints.write_text('changed outcomes')
    with pytest.raises(ValueError,match='endpoints changed'):common_control_gates(bank,['original','candidate'])


def test_control_only_results_cannot_supply_a_human_fit(tmp_path):
    with pytest.raises(ValueError,match='paired R3'):
        common_control_gates(dict(schema='verified_intrinsic_control_dominance_bank_v1',status='verified',jobs=[{}]),['a','b'])


def test_each_common_control_gate_also_requires_the_identical_threshold(tmp_path):
    endpoints=tmp_path/'native.jsonl';endpoints.write_text('measured')
    bank=dict(schema='verified_intrinsic_R3_dominance_bank_v1',status='verified',
              registered_views=[dict(id='h10',threshold_hz=10.,gate_fraction=.5),dict(id='h20',threshold_hz=20.,gate_fraction=.5)],
              jobs=[dict(endpoint_path=str(endpoints),endpoint_sha256=sha(endpoints),threshold_eligibility={
                  'a-h10':{'10.0':True},'a-h20':{'20.0':False},'b-h10':{'10.0':False},'b-h20':{'20.0':True}})])
    assert common_control_gates(bank,['a','b'])==[]
