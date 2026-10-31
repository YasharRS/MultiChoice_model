import copy
import pytest
from tools.summarize_coupling_human_study import combine


def report(task):
    a=dict(total=.2,choice_jsd=.1,time_quantile=.3,confidence_quantile=.2)
    return dict(task=task,schema='verified_nested_coupling_human_review_v1',status='verified',
        coverage=dict(subjects=20,native_repeats_per_image=1),proof=dict(outer_scores_reconstructed=20,outer_selections_checked=10),
        full_human_fit_acceptance_met=False,goal_complete=False,aggregate=dict(reference=a,selected=dict(a,total=.1)),
        noise_only_null=a,within_human_bounds=dict(choice_jsd=False,time_quantile=True,confidence_quantile=True),
        registered_human_bounds={},heldout_patterns={},selections=[])


def test_large_total_improvement_does_not_promote_an_r1_pilot_or_hide_failed_choice_acceptance():
    r=combine([report('3class'),report('4class')])
    assert r['status']=='complete_verified' and not r['goal_complete']
    assert all(not t['promoted'] and not t['within_human_bounds']['choice_jsd'] for t in r['tasks'].values())
    assert r['tasks']['3class']['relative_total_error_increase']==-.5


def test_summary_requires_two_distinct_independently_reconstructed_tasks():
    with pytest.raises(ValueError):combine([report('3class'),report('3class')])
    broken=copy.deepcopy(report('4class'));broken['proof']['outer_scores_reconstructed']=19
    with pytest.raises(ValueError):combine([report('3class'),broken])


def test_component_bands_cannot_turn_an_r1_subset_into_full_acceptance_or_a_predetermined_failure():
    three,four=report('3class'),report('4class')
    for r in (three,four):r['within_human_bounds']={k:True for k in r['within_human_bounds']}
    result=combine([three,four])
    assert not result['goal_complete'] and not any(r['promoted'] for r in result['tasks'].values())
    assert 'Neither task meets' not in result['decision'] and 'repeated confirmation' in result['decision']
