import json
from copy import deepcopy
import pytest
from behavioral.pilot.common import sha
from tools.evaluate_kernel_sampling import validate_component
from tools.kernel_sampling_data import checked_subset


def test_kernel_confirmation_cannot_change_policy_or_confidence_while_loading_native_samples():
    policy=dict(rule='sustained_same_winner',threshold_hz=10.,margin_hz=0.,dwell_ms=50.,gate_fraction=0.)
    part=dict(view=dict(setting={'id':'kernel'},**policy),confidence='parametric',calibration={'status':'converged'})
    lock=dict(task='4class',calibrations={'selected':part},source_ids=['image'])
    entry=dict(task='4class',locked_candidate={'id':'kernel'},decision_readout=policy,
               allowed_confidence=['parametric'],subset_repeated_coverage={'source_ids':['image']})
    assert validate_component(lock,entry,'selected','locked','locked') is part
    for field,value in [('decision_readout',{**policy,'dwell_ms':0.}),
                         ('allowed_confidence',['histogram']),('locked_candidate',{'id':'other'})]:
        with pytest.raises(ValueError):validate_component(lock,{**entry,field:value},'selected','locked','locked')
    with pytest.raises(ValueError):validate_component(lock,entry,'selected','locked','changed')


def test_old_or_unknown_native_proof_cannot_masquerade_as_verified_kernel_repetitions(tmp_path):
    raw=tmp_path/'raw.json';raw.write_text(json.dumps(dict(schema='robust_wang_verified_bank_v1',status='verified')))
    proof=tmp_path/'merged.json';proof.write_text(json.dumps(dict(schema='robust_wang_subset_repeated_bank_v1',status='verified',
        inputs=[dict(version=1,proof=str(raw),sha256=sha(raw))])))
    with pytest.raises(ValueError,match='Kernel raw-spike verification'):
        checked_subset(proof,'4class')
