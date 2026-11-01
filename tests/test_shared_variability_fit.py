"""Synthetic optimizer tests; these scores are not research fit results."""
from copy import deepcopy
import pytest
from behavioral.research.shared_variability_fit import select_train,propose,REFERENCE


def case(condition,amplitude,total,jsd=.1,accuracy=.15):
    return dict(status='converged',train_signature='only-this-TRAIN',
        specification=dict(condition=condition,relative_sigma=amplitude,seed=20261102),
        training=dict(total=total,choice_jsd=jsd,accuracy_mae=accuracy))


def initial():
    return {REFERENCE:case('unchanged',0.,3.),'mean':case('mean_matched',1.,2.8,.095,.14),
        'bin':case('bounded_normal_per_bin',1.,2.,.08,.12),
        'trial':case('bounded_normal_per_trial',1.,2.3,.09,.13)}


def test_actual_TRAIN_guard_and_own_candidate_allowlist_are_mandatory():
    cases=initial();allowed=set(cases)
    cases['another_outer_folds_proposal']=case('bounded_normal_per_trial',.7,.01,.001,.001)
    assert select_train(cases,allowed)['selected']=='bin'
    first=propose(cases,allowed)
    cases['another_outer_folds_proposal']['training']['total']=1000.
    assert first==propose(cases,allowed)
    assert first['status']=='native_forward_required' and 0<first['proposal']['relative_sigma']<=1.5
    assert first['proposal']['relative_sigma']!=1.
    assert first['paired_control']['condition']=='mean_matched'
    assert not first['held_outcomes_used']
    cases['bin']['training']['choice_jsd']=.2
    assert select_train(cases,allowed)['selected']=='trial'
    cases['trial']['training']['accuracy_mae']=.5
    assert select_train(cases,allowed)['selected']=='mean'


def test_failed_fits_never_yield_scores_or_surrogate_observations():
    cases=initial();cases['bin']['status']='failed_calibration'
    a=propose(cases,set(cases));cases['bin']['training']['total']=-999.
    assert a==propose(cases,set(cases))
    cases[REFERENCE]['status']='failed_calibration'
    assert select_train(cases,set(cases))['status']=='no_valid_candidate'
    assert propose(cases,set(cases))['proposal'] is None


def test_equal_objective_prefers_zero_variability_and_missing_reference_fails():
    cases=initial()
    for c in cases.values():c['training']['total']=3.
    assert select_train(cases,set(cases))['selected']==REFERENCE
    with pytest.raises(ValueError):select_train(cases,{'mean'})
