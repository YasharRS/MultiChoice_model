from copy import deepcopy
import pytest
from tools.review_class_shared_coupling_wave import deltas_and_status,comparison_values,GUARDS


def fixture():
    parameters=dict(mix=.4,gain=.9,temporal_tilt=.1)
    models={arm:{n:1. for n in GUARDS} for arm in ('candidate','reference')}
    score=dict(parameters=parameters,actual_output_head_sha256='new-human-head',human_supervised_connector=True,
        choice_metrics=models,choice_guard_deltas={n:-1e-12 for n in GUARDS},native_controls_eligible=True,
        status='valid',choice_feasible=True,objective=.7,observer_fits_started=True)
    data=dict(entry=dict(coupling_point=dict(parameters=parameters),candidate=dict(mapping_sha256='new-human-head')),
        models=models,gate=dict(controls_eligible=True))
    return deepcopy(score),deepcopy(data)


def test_lower_error_than_center_can_still_be_worse_than_best_parent():
    result=comparison_values(.74,.75,.72)
    assert result['relative_J_improvement_vs_reference']>0
    assert result['relative_J_improvement_vs_fixed_parent']<0


def test_observer_improvement_cannot_rescue_choice_or_control_failure():
    score,data=fixture();deltas,eligible=deltas_and_status(score,data)
    assert eligible and all(x<0 for x in deltas.values())
    data['models']['candidate']['choice_jsd']=1.1
    score['choice_metrics']=deepcopy(data['models']);score['choice_guard_deltas']['choice_jsd']=.1-1e-12
    score['objective']=.01
    with pytest.raises(ValueError,match='choice guard'):deltas_and_status(score,data)
    score['status']='measured_infeasible';score['choice_feasible']=False
    assert deltas_and_status(score,data)[0]['choice_jsd']>0
    data['gate']['controls_eligible']=False;score['native_controls_eligible']=False
    with pytest.raises(ValueError,match='Failed controls'):deltas_and_status(score,data)
    score.update(status='native_control_infeasible',objective=None,observer_fits_started=False)
    assert deltas_and_status(score,data)[1] is False


def test_foreign_transfer_or_undeclared_human_supervision_is_rejected():
    score,data=fixture()
    for edit in (lambda s:s.update(actual_output_head_sha256='foreign'),
                 lambda s:s.update(human_supervised_connector=False),
                 lambda s:s['parameters'].update(mix=.7)):
        wrong=deepcopy(score);edit(wrong)
        with pytest.raises(ValueError,match='identity'):deltas_and_status(wrong,data)
