"""Actual Ax trial/native physics identities and the no-fabricated-J boundary."""
from copy import deepcopy
import json

import pytest

from behavioral.research.joint_intrinsic_domain import key
from tools import build_goal33_ax_native_jobs as builder
from tools import monitor_goal33_ax_native as monitor


def test_bulk_backup_requires_explicit_choice_and_all_dependencies_bound():
    assert monitor.backup_script({})=='tools/backup_vision_outputs.py'
    reg=dict(artifact_backup_script='tools/backup_vision_outputs_zip.py',source_sha256={})
    with pytest.raises(ValueError,match='dependency'):monitor.backup_script(reg)
    reg['source_sha256']={n:'a'*64 for n in ('tools/backup_vision_outputs_zip.py',
        'tools/backup_zip_transport.py','tools/backup_vision_outputs.py')}
    assert monitor.backup_script(reg)=='tools/backup_vision_outputs_zip.py'
    with pytest.raises(ValueError,match='Unregistered'):monitor.backup_script(dict(artifact_backup_script='arbitrary.py'))


def save(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')
    return builder.bind(path)


def receipt(tmp_path):
    old = save(tmp_path/'native-objective.json', {})
    new = save(tmp_path/'Ax-objective.json', {'native_objective_registration': old})
    native_histories, task_requests, bank_entries = {}, {}, []
    for task in ('3class', '4class'):
        native_identity = dict(task=task, context='source_0', head_sha256=task[0]*64,
            objective_sha256=old['sha256'], support_sha256='c'*64)
        native_histories[task] = save(tmp_path/(task+'-native.json'), {'identity': native_identity})
        identity = dict(native_identity, objective_sha256=new['sha256'])
        identity_sha = builder.fingerprint(identity)
        candidates = []
        for trial in range(3):
            point = [.2+.2*trial, .25, .35, .45, .55, .65]
            parameter = key(task, 'source_0', point)
            evaluation = builder.fingerprint(dict(identity_sha256=identity_sha, parameter_key=parameter))
            candidates.append(dict(trial_index=trial+3, unit_point=point, parameter_key=parameter,
                evaluation_key=evaluation, status='pending', objective=None))
        bank_entries.append(dict(task=task, parameter_key=key(task, 'source_0', [.5]*6)))
        task_requests[task] = dict(context='source_0', identity=identity, identity_sha256=identity_sha,
            ax_state_binding=save(tmp_path/(task+'-Ax-state.json'), {'pending_trials': [3, 4, 5]}),
            history_binding=save(tmp_path/(task+'-history.json'), {'identity_sha256': identity_sha,
                'records': [dict(c, status='pending') for c in candidates]}), candidates=candidates)
    stage = dict(manifest_binding=dict(path='initial-jobs', sha256='a'*64), objective=old,
        design=dict(reserved_histories=native_histories), bank=save(tmp_path/'bank.json', {'candidates': bank_entries}))
    value = dict(schema=builder.SCHEMA, optimizer='Ax', initial_jobs=stage['manifest_binding'],
        native_objective_registration=old, analysis_registration=new, tasks=task_requests)
    return value, stage


def test_explicit_Ax_batch_preserves_two_objective_identities_and_does_not_propose(tmp_path):
    value, stage = receipt(tmp_path); before = deepcopy(value)
    result = builder.validate_requests(value, stage)
    assert value == before and set(result) == {'3class', '4class'}
    for task in result:
        history = builder.native_reservations(task, value['tasks'][task]['candidates'], result[task]['original_identity'])
        assert history['identity']['objective_sha256'] == stage['objective']['sha256']
        assert history['identity']['objective_sha256'] != value['analysis_registration']['sha256']
        assert len(history['records']) == 3
        assert all(r['objective'] is None and r['status'] == 'pending' for r in history['records'])


def test_actual_collector_bank_nests_the_parameter_key_under_kinetic_point(tmp_path):
    value, stage = receipt(tmp_path)
    bank = builder.bound(stage['bank'])
    bank['candidates'] = [dict(task=r['task'], kinetic_point=dict(parameter_key=r['parameter_key']))
                          for r in bank['candidates']]
    stage['bank'] = save(tmp_path/'bank.json', bank)
    assert set(builder.validate_requests(value, stage)) == {'3class', '4class'}
    bank['candidates'].append(dict(task='3class', kinetic_point=dict(
        parameter_key=value['tasks']['3class']['candidates'][0]['parameter_key'])))
    stage['bank'] = save(tmp_path/'bank.json', bank)
    with pytest.raises(ValueError, match='measured'):
        builder.validate_requests(value, stage)


def test_pending_native_proof_envelope_satisfies_immutable_original_preflight(tmp_path):
    from tools.goal32_native_api import history_bindings
    value, stage = receipt(tmp_path); histories = {}; jobs = []
    for task, item in value['tasks'].items():
        original = builder.bound(stage['design']['reserved_histories'][task])['identity']
        envelope = builder.native_reservations(task, item['candidates'], original)
        histories[task] = save(tmp_path/(task+'-reserved-native.json'), envelope)
        for request, row in zip(item['candidates'], envelope['records']):
            jobs.append(dict(tasks=[task], GP_pending_record_id=row['id'],
                GP_history_identity_sha256=envelope['identity_sha256'],
                GP_support_sha256=original['support_sha256'],
                GP_evaluation_key=row['evaluation_key'],
                objective_registration_sha256=stage['objective']['sha256'],
                native_plan=dict(candidates=[dict(mapping_sha256=original['head_sha256'])]),
                joint_intrinsic_design=dict(parameter_key=row['parameter_key'], unit_point=row['unit_point']),
                Ax_trial_index=request['trial_index'], Ax_analysis_registration=value['analysis_registration']))
    history_bindings(dict(jobs=jobs), dict(bindings=dict(objective_registration=stage['objective'])),
        dict(bindings=dict(objective_registration=stage['objective']), reserved_histories=histories))
    assert all(j['Ax_analysis_registration'] != stage['objective'] for j in jobs)


def test_rewritten_Ax_receipt_cannot_duplicate_an_existing_trial_preparation(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, 'WORK', tmp_path/'work')
    first = {'3class':dict(item=dict(candidates=[dict(evaluation_key='a'*64)]))}
    builder.reserve_trial_intents(first, 'first', dict(path='receipt1', sha256='b'*64))
    overlap = dict(first, **{'4class':dict(item=dict(candidates=[dict(evaluation_key='c'*64)]))})
    with pytest.raises(FileExistsError, match='already has a native preparation'):
        builder.reserve_trial_intents(overlap, 'second', dict(path='rewritten-receipt', sha256='d'*64))
    assert not (builder.WORK/'goal33_ax_trial_preparation_intents'/('c'*64+'.json')).exists()


@pytest.mark.parametrize('change', ['center', 'duplicate', 'fabricated_objective', 'foreign_objective', 'wrong_trial'])
def test_Ax_dispatch_rejects_center_replays_duplicates_fantasies_and_foreign_scope(tmp_path, change):
    value, stage = receipt(tmp_path); task = value['tasks']['3class']; row = task['candidates'][0]
    if change == 'center':
        row['unit_point'] = [.5]*6; row['parameter_key'] = key('3class', 'source_0', row['unit_point'])
        row['evaluation_key'] = builder.fingerprint(dict(identity_sha256=task['identity_sha256'], parameter_key=row['parameter_key']))
    elif change == 'duplicate': task['candidates'][1] = deepcopy(row)
    elif change == 'fabricated_objective': row['objective'] = .25
    elif change == 'foreign_objective': task['identity']['objective_sha256'] = 'f'*64
    else: row['trial_index'] = True
    with pytest.raises(ValueError): builder.validate_requests(value, stage)


def scored_fixture():
    job = dict(tasks=['3class'], joint_intrinsic_design=dict(parameter_key='a'*64, unit_point=[.6]*6),
        Ax_trial_index=12, Ax_evaluation_key='b'*64, Ax_identity_sha256='c'*64)
    analysis, bank, reference = ({'path': n, 'sha256': h*64} for n, h in [('analysis', 'd'), ('bank', 'e'), ('reference', 'f')])
    result = dict(schema='goal33_actual_native_ownTRAIN_point_objective_v1', task='3class', context='source_0',
        parameter_key='a'*64, unit_point=[.6]*6, registration=analysis, native_bank=bank, reference_bank=reference,
        actual_native_objective=True, score_is_surrogate_prediction=False, held_human_outcomes_read=False,
        status='measured_infeasible', objective=1.1, choice_guard_deltas={n:.001 for n in monitor.CONSTRAINTS},
        independent_observer_replay_passed=True, all_required_mean_groups_predicted=True,
        native_controls_eligible=True, choice_feasible=False, noise_variance=None,
        noise_variance_status='unresolved_single_actual_repeat_not_zero_variance')
    return job, result, analysis, bank, reference


def test_infeasible_but_real_J_is_retained_for_constrained_Ax_not_promoted():
    job, result, analysis, bank, reference = scored_fixture()
    item = monitor.actual_measurement(job, result, {'path': 'result', 'sha256': '1'*64}, analysis, bank, reference)
    assert item['action'] == 'tell_measured' and item['objective'] == 1.1
    assert not item['scientific_feasibility'] and not item['final_model_accepted']
    assert item['objective_noise_variance'] is None


@pytest.mark.parametrize('change', ['surrogate', 'held', 'missing_constraint', 'failed_observer', 'nonfinite_J'])
def test_native_to_Ax_boundary_rejects_invalid_measurements(change):
    job, result, analysis, bank, reference = scored_fixture()
    if change == 'surrogate': result['score_is_surrogate_prediction'] = True
    elif change == 'held': result['held_human_outcomes_read'] = True
    elif change == 'missing_constraint': result['choice_guard_deltas'].pop('timeout_fraction')
    elif change == 'failed_observer': result['independent_observer_replay_passed'] = False
    else: result['objective'] = float('nan')
    with pytest.raises(ValueError): monitor.actual_measurement(job, result, {}, analysis, bank, reference)


def test_native_control_failure_is_scientific_infeasibility_with_no_fake_J_or_retry():
    job, result, analysis, bank, reference = scored_fixture()
    result.update(status='native_control_infeasible', objective=None, reason='native_controls_ineligible')
    item = monitor.actual_measurement(job, result, {}, analysis, bank, reference)
    assert item['action'] == 'mark_native_control_infeasible' and item['objective'] is None
    assert item['technical_retry_allowed'] is False
