from copy import deepcopy
import pytest
from tools.profile_parameter_screen_humans import policy_plan,same_protocol,prior_profile_cost
from behavioral.pilot.common import write,sha


def case(physical,h,loss,status='coarse_only'):
    return dict(status=status,setting=dict(id=physical+str(h),physical_candidate_id=physical,gain=8.,contrast=1.,window_ms=1000.),
                threshold_hz=h,confidence='parametric',aggregate={'total':loss})


def test_predictive_comparison_does_not_handicap_original_by_alternative_low_threshold():
    coarse={'cases':[case('original',10.,.3),case('original',30.,.1),case('alternate',10.,.2)]}
    matched={'cases':[case('original',10.,.3,'converged'),case('alternate',10.,.2,'converged')]}
    nominees,missing,selected=policy_plan(coarse,matched)
    assert {r['setting']['id'] for r in nominees}=={'original30.0','alternate10.0'}
    assert [r['setting']['id'] for r in missing]==['original30.0']
    assert selected=={'original30.0','alternate10.0'}


def test_reused_conditional_fits_require_identical_humans_native_data_and_numerics():
    keys=('cohort_sha256','trials_sha256','bank_sha256','endpoint_sha256','folds','observation_sha256','calibration_sha256','screen_sha256')
    a={k:k for k in keys};b=dict(a,coarse_shortlist_sha256='new-selection-only')
    same_protocol(a,b)
    for key in keys:
        changed=dict(b,**{key:'changed'})
        with pytest.raises(ValueError,match='protocol changed'):same_protocol(a,changed)


def test_failed_local_attempt_remains_charged_and_bound_to_its_preserved_failure(tmp_path):
    source=tmp_path/'matched';write(source/'result.json',{'status':'complete'})
    failure=tmp_path/'failure/progress.json';write(failure,{'status':'failed_or_incomplete'})
    receipt=tmp_path/'cost.json';write(receipt,dict(schema='local_profile_failed_attempt_cost_v1',charged_seconds=210.,
        source_matched_fit_sha256=sha(source/'result.json'),failed_progress_path=str(failure),failed_progress_sha256=sha(failure)))
    assert prior_profile_cost(receipt,source)==210. and prior_profile_cost(None,source)==0.
    write(failure,{'status':'changed'})
    with pytest.raises(ValueError,match='existing-stage cost'):prior_profile_cost(receipt,source)
