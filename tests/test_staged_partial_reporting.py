from copy import deepcopy
import pytest
from tools.summarize_staged_pooled_fit import complete_arm,full_plot_arm,paired_comparison,continuation_case


def arm(folds):
    return dict(expected_folds=5,valid_folds=folds,all_required_folds_valid=folds==5,
        all_observed_groups_predicted=True,oof={'curves':list(range(folds))},
        metrics={'weighted':{'choice_jsd':.1,'accuracy_mae':.2,'DT_mean_mae_s':.1,'RT_mean_mae_s':.1,'C_mean_mae':10.}})


def test_incomplete_parametric_folds_never_replace_full_histogram_coverage():
    arms={'parametric':arm(3),'histogram':arm(5)}
    kind,oof=full_plot_arm(arms)
    assert kind=='histogram' and len(oof['curves'])==5
    assert not complete_arm(arms['parametric'])
    arms['histogram']=arm(4)
    assert full_plot_arm(arms)==(None,None)


def test_partial_calibrations_cannot_claim_full_paired_control_improvement():
    partial=paired_comparison(arm(3),arm(3),arm(5))
    assert partial['paired_comparison_valid'] is False
    assert 'better_than_noimage' not in partial
    complete=paired_comparison(arm(5),arm(5),arm(5))
    assert complete['paired_comparison_valid'] is True
    assert not any(complete['better_than_noimage'].values())


def test_missing_predicted_endpoints_also_prevent_full_plotting():
    value=arm(5);value['all_observed_groups_predicted']=False
    assert not complete_arm(value)


def test_numerical_continuation_cannot_replace_a_valid_fit_or_change_selection():
    failed=dict(status='confidence_fit_failed',confidence='parametric',point='staged-reference',roles=['selected','reference'],
        calibration={'confidence_attempt':dict(status='nonconverged_or_regressed',evaluations=1000,
            message='Maximum number of function evaluations has been exceeded.')})
    new=deepcopy(failed);new.update(status='converged',numerical_continuation={'max_nfev':2000})
    assert continuation_case(failed,new)==new
    changed=deepcopy(new);changed['point']='staged-wp155'
    with pytest.raises(ValueError):continuation_case(failed,changed)
    with pytest.raises(ValueError):continuation_case(new,new)
