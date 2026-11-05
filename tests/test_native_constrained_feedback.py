"""Real Ax persistence of actual versus partial observations; synthetic data."""
from copy import deepcopy
import json

import pytest

from behavioral.research import goal33_ax_search as ax
from behavioral.research import native_constrained_ax as partial
from tools.fit_native_feasibility_gp import training_rows
from tools.propose_native_feasible_ax import prior_reservations


def reserved():
    state=ax.new_state(dict(task='3class',context='source_0',head_sha256='a'*64,
        objective_sha256='b'*64,support_sha256='c'*64),'d'*64,{})
    client=ax._restore(state)
    for u in ([.5]*6,[.6]*6):
        _,trial=client.attach_trial(parameters=ax._physical(u))
        state['records'].append(dict(trial_index=trial,unit_point=u,status='pending',
            parameter_key=ax.key('3class','source_0',u),objective=None))
    state.update(schema=partial.SCHEMA,search_registration=dict(path='synthetic',sha256='e'*64),
        parent_state=dict(path='synthetic',sha256='f'*64),withdrawn_unsubmitted_trials=[],
        ax_snapshot=client.to_json_snapshot())
    return state


def observation(tmp_path, row, status='valid'):
    failed=status=='native_control_infeasible'
    score=dict(status=status,task='3class',context='source_0',unit_point=row['unit_point'],
        parameter_key=row['parameter_key'],registration=dict(sha256='b'*64),
        actual_output_head_sha256='a'*64,actual_native_objective=True,
        score_is_surrogate_prediction=False,held_human_outcomes_read=False,
        independent_observer_replay_passed=not failed,all_required_mean_groups_predicted=not failed,
        native_controls_eligible=not failed,native_bank=dict(path='synthetic',sha256='1'*64),
        objective=None if failed else 1.25,
        choice_guard_deltas={n:(.1 if status=='measured_infeasible' else -.01) for n in ax.CONSTRAINTS},
        noise_variance=None,constraint_noise_variances=None)
    path=tmp_path/(row['parameter_key']+'.json');path.write_text(json.dumps(score))
    binding=ax.bind(path)
    native=dict(task='3class',unit_point=row['unit_point'],parameter_key=row['parameter_key'],
        actual_score=binding,bank=score['native_bank'],J=score['objective'],
        native_control_margin=.2 if failed else -.1,control_eligible=not failed)
    return score,binding,native


def test_actual_and_failed_control_feedback_remains_partial_and_idempotent(tmp_path):
    state=reserved()
    score,binding,native=observation(tmp_path,state['records'][0],'measured_infeasible')
    updated=partial.tell(state,score,binding,native)
    assert state['records'][0]['status']=='pending'
    assert partial.tell(updated,score,binding,native)==updated
    score,binding,native=observation(tmp_path,state['records'][1],'native_control_infeasible')
    updated=partial.tell(updated,score,binding,native)
    assert partial.audit_snapshot(updated)['actual_metric_observations']==6
    assert updated['records'][1]['objective'] is None
    assert updated['records'][1]['native_observation']['native_control_margin']==.2
    assert updated['records'][0]['data_SEM']['J'] is None
    assert partial.tell(updated,score,binding,native)==updated
    assert updated['schema']==partial.SCHEMA
    with pytest.raises(ValueError,match='contract changed'): ax.validate(updated)


def test_wrong_control_binding_foreign_head_and_terminal_overwrite_rejected(tmp_path):
    state=reserved();score,binding,native=observation(tmp_path,state['records'][0])
    wrong=deepcopy(native);wrong['control_eligible']=False
    with pytest.raises(ValueError,match='matched actual'):partial.tell(state,score,binding,wrong)
    updated=partial.tell(state,score,binding,native)
    score['actual_output_head_sha256']='c'*64
    path=tmp_path/(state['records'][0]['parameter_key']+'.json');path.write_text(json.dumps(score))
    binding=ax.bind(path);native['actual_score']=binding
    with pytest.raises(ValueError,match='matched actual'):partial.tell(state,score,binding,native)
    score['actual_output_head_sha256']='a'*64;score['objective']=1.3;path.write_text(json.dumps(score))
    binding=ax.bind(path);native.update(actual_score=binding,J=1.3)
    with pytest.raises(ValueError,match='cannot be overwritten'):partial.tell(updated,score,binding,native)


def test_pending_fork_cannot_propose_and_corrupted_state_cannot_import():
    state=reserved()
    with pytest.raises(ValueError,match='Resolve actual pending'):prior_reservations(state,{},'3class')
    state['records'][0]['objective']=5.
    with pytest.raises(ValueError,match='fabricated'):partial.validate(state)


def test_gp_requires_registered_growing_distinct_native_support():
    data=dict(records=[dict(task='3class',parameter_key=str(i)) for i in range(9)])
    assert len(training_rows(data,'3class',9))==9
    with pytest.raises(ValueError,match='Registered number'):training_rows(data,'3class',6)
    data['records'][-1]['parameter_key']='0'
    with pytest.raises(ValueError,match='Registered number'):training_rows(data,'3class',9)


def test_live_native_controller_cannot_trigger_feedback_or_output(tmp_path):
    from tools.update_native_constrained_ax import update
    controller=tmp_path/'controller.json';controller.write_text(json.dumps(dict(status='running')))
    reg=tmp_path/'registration.json';reg.write_text(json.dumps(dict(
        schema='registered_partial_native_Ax_feedback_v1',source_sha256={},
        terminal_controller=ax.bind(controller),handoff=dict(path='not_yet_created',sha256='0'*64))))
    output=tmp_path/'output'
    with pytest.raises(ValueError,match='Wait for genuine terminal'):update(reg,output)
    assert not output.exists()


def test_finite_followup_requires_actual_native_process_exit_and_verified_handoff():
    from tools.finish_goal33_partial_feedback import ready
    assert not ready(dict(status='running'),True)
    assert not ready(dict(status='Ax_native_results_ready_for_tell'),True)
    assert ready(dict(status='Ax_native_results_ready_for_tell'),False)
    for status in ('running','needs_cause_review','technical_failure_preserved'):
        with pytest.raises(RuntimeError,match='cause review'):ready(dict(status=status),False)


def test_finite_followup_explicit_growing_support_keeps_old_default():
    from tools.finish_goal33_partial_feedback import expected_support
    assert expected_support({})==9
    assert expected_support(dict(expected_points_per_task=12))==12
    for n in (6,True,12.,None):
        with pytest.raises(ValueError,match='complete growing'):expected_support(dict(expected_points_per_task=n))
