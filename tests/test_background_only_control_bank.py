"""Eligibility sensitivity cannot change native outcomes or hide spontaneous decisions."""
import pytest
from behavioral.pilot.common import read,write,sha
from tools.derive_background_only_control_bank import derive


def fixture(tmp_path):
    native=tmp_path/'native.json';write(native,dict(status='verified'))
    endpoints=tmp_path/'paths.jsonl';endpoints.write_text('one preserved actual path\n')
    parent=tmp_path/'strict.json'
    write(parent,dict(schema='verified_gated_wang_readout_bank_v1',status='verified',
        native_source_proof=str(native),native_source_proof_sha256=sha(native),
        require_preferred_control=True,jobs=[dict(status='verified',endpoint_path=str(endpoints),endpoint_sha256=sha(endpoints),
            threshold_eligibility=dict(quiet={'25':False},spontaneous={'25':False},responsive={'25':True}),
            background_crossings=dict(quiet={'25':0},spontaneous={'25':20},responsive={'25':0}),
            preferred_controls=dict(quiet={'25':dict(eligible=False)},spontaneous={'25':dict(eligible=True)},responsive={'25':dict(eligible=True)}))]))
    return parent,endpoints


def test_weak_cue_diagnostic_does_not_erase_spontaneous_or_rewrite_native_paths(tmp_path):
    parent,endpoints=fixture(tmp_path);before=sha(parent);payload=sha(endpoints)
    result=derive(parent,tmp_path/'exploratory.json');entry=result['jobs'][0]
    assert entry['threshold_eligibility']==dict(quiet={'25':True},spontaneous={'25':False},responsive={'25':True})
    assert entry['preferred_controls']['quiet']['25']['eligible'] is False
    assert sha(parent)==before and sha(endpoints)==payload
    assert not result['human_fit_acceptance_criterion_changed'] and result['goal_complete'] is False


def test_changed_outcomes_or_an_undeclared_parent_policy_are_rejected(tmp_path):
    parent,endpoints=fixture(tmp_path);endpoints.write_text('changed')
    with pytest.raises(ValueError,match='payload changed'):derive(parent,tmp_path/'bad.json')
    parent,endpoints=fixture(tmp_path);v=read(parent);v['jobs'][0]['threshold_eligibility']['spontaneous']['25']=True;write(parent,v)
    with pytest.raises(ValueError,match='declared strict'):derive(parent,tmp_path/'bad.json')
