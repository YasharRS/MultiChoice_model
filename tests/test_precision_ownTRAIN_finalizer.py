"""Terminal process and scientific measurement boundaries, without real fits."""
from copy import deepcopy
import pytest
from tools import finalize_incumbent_precision_ownTRAIN as stage


def identity():
    binding=lambda name:dict(path=name,sha256=name+'-hash')
    reg=dict(stage1_pid=3808,stage1_registration=binding('execution'),jobs_manifest=binding('manifest'),
        objective_registration=binding('objective'),reference_bank=binding('reference'),
        reference_observer_caches={'3class':binding('cache3')})
    record=dict(schema='finite_goal34_incumbent_precision_native_controller_v34',pid=3808,
        registration=reg['stage1_registration'],jobs_manifest=reg['jobs_manifest'],status='native_bank_verified',
        phase='awaiting_registered_ownTRAIN_behavioral_review',all_available_outputs_preserved=True,
        children=[dict(status='terminal')])
    return reg,record,binding


def test_verified_record_does_not_unlock_a_still_live_stage1(monkeypatch):
    reg,record,_=identity();row=dict(ProcessId=3808)
    monkeypatch.setattr(stage,'matching_processes',lambda *args:[row])
    ready,proof=stage.stage1_terminal(record,reg,rows=[row],active=True)
    assert not ready and proof['actual_command_verified'] and proof['handle_active']
    ready,_=stage.stage1_terminal(record,reg,rows=[row],active=False)
    assert ready


def test_missing_or_reused_pid_never_signals_an_unrelated_process(monkeypatch):
    reg,record,_=identity();monkeypatch.setattr(stage,'matching_processes',lambda *args:[])
    ready,proof=stage.stage1_terminal(record,reg,rows=[],active=False)
    assert ready and proof['CIM_process_missing']
    ready,proof=stage.stage1_terminal(record,reg,rows=[dict(ProcessId=3808,CommandLine='python unrelated.py')],active=True)
    assert ready and proof['unrelated_process_untouched']
    with pytest.raises(ValueError,match='command unavailable'):
        stage.stage1_terminal(record,reg,rows=[],active=True)
    with pytest.raises(ValueError,match='Cannot verify the live PID command'):
        stage.stage1_terminal(record,reg,rows=[dict(ProcessId=3808,CommandLine=None)],active=True)


def test_other_matching_controller_or_missing_native_proof_blocks(monkeypatch):
    reg,record,_=identity()
    monkeypatch.setattr(stage,'matching_processes',lambda *args:[dict(ProcessId=999)])
    with pytest.raises(ValueError,match='Another matching'):
        stage.stage1_terminal(record,reg,rows=[],active=False)
    record['status']='running'
    assert stage.stage1_terminal(record,reg,rows=[],active=False)[0] is False
    record['status']='needs_cause_review'
    with pytest.raises(RuntimeError,match='without a verified'):
        stage.stage1_terminal(record,reg,rows=[],active=False)


def actual(monkeypatch):
    reg,_,binding=identity();bank=binding('bank');costs=binding('native-costs')
    objective=dict(prior_objective=binding('shared'),precision_registration=binding('physical'),
        source_sha256={'f':'hash'},confidence_families={'3class':'M1'})
    values={'objective':objective,'shared':dict(families={'3class':dict(TRAIN_signature='train')}),
        'physical':dict(tasks={'3class':dict(parent_measurement=binding('parent'))})}
    monkeypatch.setattr(stage,'bound',lambda spec:values[spec['path']])
    job=dict(job='K3a',tasks=['3class'],native_plan=dict(point=dict(parameter_key='key',parameters={'sensory_event_scale':1.5})))
    result=dict(schema=stage.RESULT_SCHEMA,task='3class',context='source_0',parameter_key='key',
        registration=reg['objective_registration'],native_bank=bank,reference_bank=reg['reference_bank'],
        actual_native_objective=True,score_is_surrogate_prediction=False,held_human_outcomes_read=False,
        status='valid',objective=.75,parameters=job['native_plan']['point']['parameters'],native_costs=costs,
        choice_guard_deltas={n:-.01 for n in stage.GUARDS},choice_feasible=True,
        independent_observer_replay_passed=True,all_required_mean_groups_predicted=True,
        native_controls_eligible=True,reference_observer_reused=True,
        reference_observer_cache=reg['reference_observer_caches']['3class'],source_sha256=objective['source_sha256'],
        original_TRAIN_signature='train',parent_measurement=binding('parent'),primary_confidence='M1',
        full_presented_native_images=540,human_TRAIN_rows=8400,ownTRAIN_native_paths=420,
        relative_J_improvement_vs_parent=.02,noise_variance=None,
        noise_variance_status='unresolved_single_actual_repeat_not_zero_variance',actual_process_seconds=1.,wall_seconds=2.)
    return job,result,binding('result'),reg,bank,costs


def test_all_five_measured_constraints_define_feasibility(monkeypatch):
    args=list(actual(monkeypatch));value=stage.measurement(*args)
    assert value['objective']==.75 and not value['human_fit_accepted']
    args[1]['choice_guard_deltas']['timeout_fraction']=.01
    with pytest.raises(ValueError,match='feasibility'):
        stage.measurement(*args)
    args[1].update(status='measured_infeasible',choice_feasible=False)
    value=stage.measurement(*args)
    assert value['objective']==.75 and not value['choice_feasible']


@pytest.mark.parametrize('fault',['surrogate','coverage','cache','source','held','missing_guard'])
def test_unmeasured_foreign_or_incomplete_receipt_never_gets_a_J(monkeypatch,fault):
    args=list(actual(monkeypatch));r=args[1]
    if fault=='surrogate':r['score_is_surrogate_prediction']=True
    elif fault=='coverage':r['ownTRAIN_native_paths']=419
    elif fault=='cache':r['reference_observer_cache']={'path':'foreign','sha256':'x'}
    elif fault=='source':r['source_sha256']={}
    elif fault=='held':r['held_human_outcomes_read']=True
    else:r['choice_guard_deltas'].pop('timeout_fraction')
    with pytest.raises(ValueError):stage.measurement(*args)


def test_invalid_attempt_preserves_cost_but_has_no_objective(monkeypatch):
    args=list(actual(monkeypatch));args[1].update(status='invalid',objective=None,error='failed calibration')
    value=stage.measurement(*args)
    assert value['objective'] is None and value['action']=='preserve_failure_no_valid_J'
    args[1]['objective']=.75
    with pytest.raises(ValueError,match='cannot supply'):
        stage.measurement(*args)
