import copy
import pytest
from tools.review_shared_variability_adaptive import mean_control,joint_score,replay_joint


def test_selected_stochastic_input_requires_same_amplitude_and_seed_mean_control():
    cases={'trial':dict(specification=dict(condition='bounded_normal_per_trial',relative_sigma=.3515625,seed=20261102)),
           'own_mean':dict(specification=dict(condition='mean_matched',relative_sigma=.3515625,seed=20261102)),
           'foreign_mean':dict(specification=dict(condition='mean_matched',relative_sigma=1.39453125,seed=20261102))}
    assert mean_control('trial',cases)=='own_mean'
    assert mean_control('own_mean',cases)=='own_mean'
    changed=copy.deepcopy(cases);changed['own_mean']['specification']['seed']=7
    with pytest.raises(ValueError,match='own analytic-mean'):mean_control('trial',changed)
    del changed['own_mean']
    with pytest.raises(ValueError):mean_control('trial',changed)


def test_partial_or_missing_endpoint_folds_cannot_yield_a_joint_comparison_score():
    arm=dict(all_required_folds_valid=True,all_observed_groups_predicted=True,valid_folds=5,expected_folds=5,
        oof={'verified':'predictions'},folds=[dict(total=i,validation_rows=i) for i in range(1,6)])
    assert joint_score(arm)==pytest.approx(55/15)
    for key in ('all_required_folds_valid','all_observed_groups_predicted'):
        bad=dict(arm);bad[key]=False
        assert joint_score(bad) is None
    assert joint_score(dict(arm,valid_folds=4)) is None


def test_selection_objective_replay_penalizes_missing_reports_and_rejects_changed_scores():
    norms=dict(choice_jsd=.1,DT=.2,RT=.4,C=10.)
    curves=[dict(human=dict(DT=.6,RT=1.6,C=70.),model=dict(DT=.5,RT=1.4,C=65.)),
            dict(human=dict(DT=.8,RT=1.8,C=50.),model=dict(DT=None,RT=None,C=None))]
    record=dict(choice_jsd=.05,curves=curves,total=(.5+.75+.75)/3)
    assert replay_joint(record,norms)==pytest.approx(2/3)
    with pytest.raises(AssertionError):replay_joint(dict(record,total=.1),norms)
