import numpy as np
import pytest
from tools.audit_goal33_observed_choice_envelope import envelope


def test_cell_oracle_can_match_when_no_single_measured_model_matches():
    human=np.array([[.7,.2,.1,0,0],[.2,.7,.1,0,0]])
    points=np.array([[[.7,.2,.1,0,0],[.1,.8,.1,0,0]],
                     [[.8,.1,.1,0,0],[.2,.7,.1,0,0]]])
    r=envelope(human,points,[0,1])
    assert min(r['sampled_point_accuracy_MAE'])>0
    assert r['separate_cell_oracle_accuracy_MAE']==0
    assert r['separate_cell_oracle_choice_JSD']==0
    assert not r['cell_oracle_is_one_realizable_model']


def test_tie_and_timeout_mass_remain_response_errors():
    h=np.array([[.7,.2,.1,0,0]])
    p=np.array([[[0,0,0,0,1]],[[0,0,0,1,0]]])
    r=envelope(h,p,[0])
    np.testing.assert_allclose(r['sampled_point_accuracy_MAE'],[.7,.7])
    assert r['observed_human_accuracy_outside_range']==[True]
    assert r['separate_cell_oracle_choice_JSD']>0


def test_unbalanced_or_empty_responses_cannot_enter_envelope():
    with pytest.raises(ValueError,match='complete'):
        envelope([[.7,.2,.1,0,0]],[[[0,0,0,0,0]]],[0])
