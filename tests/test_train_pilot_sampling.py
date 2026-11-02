import numpy as np
import pytest
from tools.check_train_pilot_sampling import oracle_reference


def test_deterministic_human_oracle_has_zero_sampling_error():
    r=oracle_reference([[20,0,0],[0,20,0],[0,0,20]],0)
    assert r['expected_R1_choice_JSD']==0 and r['expected_R1_accuracy_MAE']==0
    assert r['actual_native_repetitions']==0 and not r['universal_lower_bound_claimed']


def test_single_uniform_image_matches_analytic_three_class_result():
    r=oracle_reference([[1,1,1]],0)
    assert r['expected_R1_choice_JSD']==pytest.approx(.4591479170272448)
    assert r['expected_R1_accuracy_MAE']==pytest.approx(4/9)
    assert r['probability_mass']==pytest.approx(1.)


def test_image_and_class_permutations_preserve_weighted_reference():
    x=np.array([[15,4,1],[2,9,1],[3,2,8.]])
    a=oracle_reference(x,0);b=oracle_reference(x[::-1,[1,2,0]],2)
    assert a['expected_R1_choice_JSD']==pytest.approx(b['expected_R1_choice_JSD'])
    assert a['expected_R1_accuracy_MAE']==pytest.approx(b['expected_R1_accuracy_MAE'])
