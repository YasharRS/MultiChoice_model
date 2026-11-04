"""The host advances real native feedback, never a surrogate or blind retry."""
from copy import deepcopy
import hashlib
import json

import pytest

from tools import run_goal33_ax_loop as host


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return host.bind(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def state_fixture(tmp_path, task='3class'):
    ident = dict(task=task, context='source_0', head_sha256='a'*64,
        objective_sha256='b'*64, support_sha256='c'*64)
    measured = write(tmp_path/(task+'-center-result.json'), dict(status='valid', objective=1.,
        actual_native_objective=True, score_is_surrogate_prediction=False, held_human_outcomes_read=False))
    state = dict(identity=ident, identity_sha256=fingerprint(ident), records=[
        dict(trial_index=0, status='valid', objective=1., measurement=measured),
        dict(trial_index=3, status='pending'), dict(trial_index=4, status='pending'), dict(trial_index=5, status='pending')])
    return state


def handoff_fixture(tmp_path):
    analysis = write(tmp_path/'analysis.json', {})
    reference = write(tmp_path/'reference.json', dict(status='verified'))
    bank = write(tmp_path/'bank.json', dict(status='verified'))
    requests = dict(tasks={task:dict(identity_sha256=task, candidates=[]) for task in host.TASKS})
    measurements = []
    for task in host.TASKS:
        for trial in (3, 4, 5):
            candidate = dict(trial_index=trial, evaluation_key=task+str(trial), parameter_key=task+'p'+str(trial),
                unit_point=[.3+trial/20]*6)
            requests['tasks'][task]['candidates'].append(candidate)
            score = write(tmp_path/(task+str(trial)+'.json'), dict(native_bank=bank, registration=analysis))
            measurements.append(dict(candidate, task=task, identity_sha256=task, actual_native_measurement=True,
                surrogate_prediction=False, held_outcomes_used=False, action='tell_measured', objective=1.,
                constraints={k:0. for k in host.CONSTRAINTS}, result=score))
    reg = dict(analysis_registration=analysis, reference_bank=reference,
        jobs_manifest=write(tmp_path/'jobs.json', {}), Ax_requests=write(tmp_path/'requests.json', requests))
    handoff = dict(schema='goal33_Ax_verified_native_tell_handoff_v1', status='ready_for_Ax_host_tell',
        analysis_registration=analysis, reference_bank=reference, jobs_manifest=reg['jobs_manifest'],
        Ax_requests=reg['Ax_requests'], native_bank=bank, measurements=measurements,
        held_outcomes_used=False, Ax_tell_performed=False, Ax_ask_performed=False)
    return reg, requests, handoff


def policy_fixture():
    return {'3class':dict(identity_sha256='ident', best_objective=1., consecutive_low_improvement_valid_rounds=0)}


def measured_rows(count=24):
    return [dict(action='tell_measured', objective=.99, constraints={k:0. for k in host.CONSTRAINTS}) for _ in range(count)]


def test_two_tiny_waves_are_not_two_scientific_rounds():
    policy = policy_fixture()
    first = host.update_round(policy, '3class', measured_rows(3), .99, 'ident')
    second = host.update_round({'3class':first}, '3class', measured_rows(3), .98, 'ident')
    assert not first['comparable_valid_round'] and not second['scientific_review_required']
    assert second['consecutive_low_improvement_valid_rounds'] == 0


def test_two_complete_comparable_low_gain_rounds_require_review():
    first = host.update_round(policy_fixture(), '3class', measured_rows(), .99, 'ident')
    second = host.update_round({'3class':first}, '3class', measured_rows(), .98, 'ident')
    assert first['comparable_valid_round'] and not first['scientific_review_required']
    assert second['scientific_review_required'] and second['consecutive_low_improvement_valid_rounds'] == 2


def test_real_five_percent_improvement_resets_low_gain_count():
    first = host.update_round(policy_fixture(), '3class', measured_rows(), .99, 'ident')
    second = host.update_round({'3class':first}, '3class', measured_rows(), .90, 'ident')
    assert second['relative_improvement'] > .05 and second['consecutive_low_improvement_valid_rounds'] == 0


def test_unscored_failure_or_foreign_identity_cannot_be_a_comparable_round():
    rows = measured_rows(); rows[0] = dict(action='mark_native_control_infeasible', objective=None)
    result = host.update_round(policy_fixture(), '3class', rows, 1., 'ident')
    assert not result['comparable_valid_round'] and not result['scientific_review_required']
    with pytest.raises(ValueError, match='combine'):
        host.update_round(policy_fixture(), '3class', measured_rows(), .9, 'different-objective')


def test_native_controller_pid_command_and_uniqueness_are_revalidated(tmp_path):
    jobs = tmp_path/'jobs manifest.json'
    row = dict(ProcessId=123, CommandLine='python.exe -u monitor_goal33_ax_native.py --jobs "'+str(jobs.resolve())+'"', CreationDate='time1')
    assert host.native_process_guard([row], jobs, dict(pid=123, process_creation_time='time1'))
    assert not host.native_process_guard([], jobs, dict(pid=123))
    for rows, record in (([row, dict(row, ProcessId=124)], dict(pid=123)),
                          ([row], dict(pid=124)), ([row], dict(pid=123, process_creation_time='reused'))):
        with pytest.raises(RuntimeError): host.native_process_guard(rows, jobs, record)


def test_windows_venv_launcher_and_actual_child_are_one_controller_tree(tmp_path):
    jobs = tmp_path/'jobs.json'
    import subprocess
    command = subprocess.list2cmdline(['python.exe', 'monitor_goal33_ax_native.py', '--jobs', str(jobs.resolve())])
    launcher = dict(ProcessId=10, ParentProcessId=1, CommandLine=command, CreationDate='launcher')
    actual = dict(ProcessId=11, ParentProcessId=10, CommandLine=command, CreationDate='actual')
    assert host.native_process_guard([launcher, actual], jobs, dict(pid=11, process_creation_time='actual'))
    assert host.native_process_guard([launcher], jobs, dict(pid=11, status='Ax_native_results_ready_for_tell', known_launcher_pids=[10]))
    with pytest.raises(RuntimeError, match='Multiple'):
        host.native_process_guard([launcher, actual, dict(actual, ProcessId=12, ParentProcessId=10)], jobs, dict(pid=11))


@pytest.mark.parametrize('style', ['absolute', 'relative', 'relative_equals', 'absolute_slashes'])
def test_manifest_argument_matches_actual_relative_and_quoted_absolute_launches(tmp_path, monkeypatch, style):
    monkeypatch.setattr(host, 'ROOT', tmp_path/'repo with spaces')
    jobs = host.ROOT/'dist'/'batch'/'jobs_manifest.json'
    value = str(jobs.relative_to(host.ROOT)) if style.startswith('relative') else str(jobs)
    if style == 'absolute_slashes': value = value.replace('\\', '/')
    arguments = [str(tmp_path/'python with spaces'/'python.exe'), '-u',
        'tools\\monitor_goal33_ax_native.py']
    arguments += ['--jobs='+value] if style == 'relative_equals' else ['--jobs', value]
    import subprocess
    command = subprocess.list2cmdline(arguments)
    launcher = dict(ProcessId=2720, ParentProcessId=1, CommandLine=command, CreationDate='launcher')
    actual = dict(ProcessId=14132, ParentProcessId=2720, CommandLine=command, CreationDate='actual')
    assert host.command_arguments(command) == arguments
    assert host.matching_processes([launcher, actual], host.SCRIPTS['native'], jobs) == [launcher, actual]
    assert host.native_process_guard([launcher, actual], jobs, dict(pid=14132))


def test_process_path_substring_and_repeated_jobs_flags_do_not_match(tmp_path, monkeypatch):
    monkeypatch.setattr(host, 'ROOT', tmp_path)
    jobs = tmp_path/'jobs.json'
    import subprocess
    foreign = dict(ProcessId=1, CommandLine=subprocess.list2cmdline(['python', 'monitor_goal33_ax_native.py', '--jobs', str(jobs)+'.other']))
    duplicated = dict(ProcessId=2, CommandLine=subprocess.list2cmdline(['python', 'monitor_goal33_ax_native.py', '--jobs', str(jobs), '--jobs', 'other.json']))
    named_in_text = dict(ProcessId=3, CommandLine=subprocess.list2cmdline(['python', 'different.py', '--note', 'monitor_goal33_ax_native.py', '--jobs', str(jobs)]))
    assert not host.matching_processes([foreign, duplicated, named_in_text], host.SCRIPTS['native'], jobs)


def test_only_actual_bound_feasible_score_is_an_incumbent(tmp_path):
    state = state_fixture(tmp_path)
    assert host.feasible_best(state) == 1.
    receipt = state['records'][0]['measurement']
    changed = host.bound(receipt); changed['score_is_surrogate_prediction'] = True
    state['records'][0]['measurement'] = write(tmp_path/'surrogate.json', changed)
    with pytest.raises(ValueError, match='Surrogate'):
        host.feasible_best(state)


def test_exact_six_result_handoff_is_required_and_duplicate_or_fantasy_is_rejected(tmp_path):
    reg, requests, handoff = handoff_fixture(tmp_path)
    assert len(host.validate_handoff(handoff, reg, requests)) == 6
    for mutation in ('duplicate', 'surrogate', 'unbound', 'unknown_trial', 'missing'):
        bad = deepcopy(handoff)
        if mutation == 'duplicate': bad['measurements'][1] = deepcopy(bad['measurements'][0])
        if mutation == 'surrogate': bad['measurements'][0]['surrogate_prediction'] = True
        if mutation == 'unbound': bad['measurements'][0]['result']['sha256'] = '0'*64
        if mutation == 'unknown_trial': bad['measurements'][0]['trial_index'] = 99
        if mutation == 'missing': bad['measurements'].pop()
        with pytest.raises(ValueError): host.validate_handoff(bad, reg, requests)


def test_command_intent_cannot_be_replayed_after_interruption(tmp_path):
    loop = object.__new__(host.HostLoop)
    loop.guard = lambda:None
    loop.value = dict(operations={'one-submit':dict(status='intent_written_not_retriable')})
    with pytest.raises(RuntimeError, match='reconcile'):
        loop.invoke('official', ['--action', 'submit'], 'one-submit')


def test_existing_host_record_prevents_a_second_controller(tmp_path):
    loop = object.__new__(host.HostLoop)
    loop.record = tmp_path/'existing.json'; write(loop.record, dict(pid=123))
    with pytest.raises(FileExistsError, match='duplicate'):
        loop.run()


def test_registration_keeps_finite_new_point_budget_and_exact_observed_baseline(tmp_path):
    states = {task:state_fixture(tmp_path, task) for task in host.TASKS}
    paths = {task:tmp_path/(task+'-state.json') for task in host.TASKS}
    for task in host.TASKS:write(paths[task], states[task])
    requests = dict(tasks={task:dict(identity_sha256=states[task]['identity_sha256'],
        candidates=[dict(trial_index=t) for t in (3, 4, 5)]) for task in host.TASKS})
    oldjobs = write(tmp_path/'initial-jobs.json', {})
    design = write(tmp_path/'design.json', dict(bindings=dict(initial_stage=oldjobs)))
    native = write(tmp_path/'native-reg.json', dict(schema='registered_goal33_Ax_native_execution_v1',
        status='ready_for_single_exact_submission', native_design=design,
        Ax_requests=write(tmp_path/'requests.json', requests), analysis_registration=write(tmp_path/'analysis.json', {}),
        reference_bank=write(tmp_path/'initial-bank.json', {}), reference_observer_caches={}, API_interpreter='api-python'))
    result = host.register(native['path'], paths, tmp_path/'host-reg.json', tmp_path/'controller.json')
    assert result['max_registered_new_points_per_task'] == 24
    assert result['initial_actual_trial_count'] == {'3class':1, '4class':1}
    assert result['wave_is_not_a_scientific_round'] is True
    assert result['goal_complete'] is False and result['held_outcomes_used'] is False
    assert result['initial_best_actual_objectives'] == {'3class':1., '4class':1.}


def test_completed_actual_handoff_is_told_before_finite_block_review_without_another_ask(tmp_path, monkeypatch):
    native, requests, handoff = handoff_fixture(tmp_path)
    costs = write(tmp_path/'costs.json', dict(all_prior_charges_retained=True))
    native['prior_costs'] = costs
    terminal = dict(Ax_handoff=write(tmp_path/'handoff.json', handoff), costs=costs)
    paths = {}
    for task in host.TASKS:
        paths[task] = str(tmp_path/(task+'-state.json'))
        state = dict(identity_sha256=task, records=[dict(status='valid', trial_index=0, unit_point=[.5]*6),
            *[dict(c, status='pending') for c in requests['tasks'][task]['candidates']]])
        write(tmp_path/(task+'-state.json'), state)
    loop = object.__new__(host.HostLoop)
    loop.record = tmp_path/'host'/'controller.json'; loop.folder = loop.record.parent
    loop.registration = tmp_path/'registration.json'; write(loop.registration, {})
    loop.reg = dict(Ax_states=paths, identity_sha256={t:t for t in host.TASKS},
        initial_best_actual_objectives={t:1. for t in host.TASKS}, prior_completed_round_policy=None,
        first_native_registration=write(tmp_path/'native.json', native), max_registered_new_points_per_task=3,
        initial_actual_trial_count={t:1 for t in host.TASKS})
    loop.value = dict(waves=[], actual_native_tells=0, pending_Ax_asks=0)
    loop.guard = lambda:None
    loop.save = lambda **fields:loop.value.update(fields)
    loop.wait_native = lambda registration:(native, terminal)
    loop.append_costs = lambda prior, destination:prior
    calls = []
    def invoke(name, arguments, operation):
        assert name == 'engine' and arguments[0] == 'tell'
        calls.append((name, arguments, operation))
        path = arguments[2]; state = host.read(path)
        for row in state['records']:
            row['status'] = 'valid'
        write(__import__('pathlib').Path(path), state)
    loop.invoke = invoke
    monkeypatch.setattr(host, 'identity', lambda state:state['identity_sha256'])
    monkeypatch.setattr(host, 'feasible_best', lambda state:.9)
    result = loop.run()
    assert len(calls) == 2 and all(c[1][0] == 'tell' for c in calls)
    assert result['actual_native_tells'] == 6 and result['pending_Ax_asks'] == 0
    assert result['status'] == 'registered_point_block_complete_review_required'
    assert host.bound(result['completed_round_policy'])['goal_complete'] is False


def test_host_costs_append_each_operation_once_and_never_assume_unknown_cpu_zero(tmp_path):
    loop = object.__new__(host.HostLoop)
    loop.cpu = __import__('time').process_time()
    loop.registration = tmp_path/'registration.json'; write(loop.registration, {})
    log = tmp_path/'command.log'; log.write_text('preserved output', encoding='utf-8')
    loop.value = dict(charged_operations=[], last_costed_host_process_seconds=0., operations={
        'tell':dict(command=['Ax', 'tell'], log=str(log), status='terminal', wall_seconds=3., exit_code=0,
            terminal_command_receipt=dict(actual_process_seconds=2.)),
        'quota':dict(command=['API', 'quota'], log=str(log), status='terminal', exit_code=0)})
    loop.save = lambda **fields:loop.value.update(fields)
    previous = write(tmp_path/'prior.json', dict(all_prior_charges_retained=True))
    first = loop.append_costs(previous, tmp_path/'first-costs.json')
    payload = host.bound(first)
    assert payload['operations']['tell']['actual_process_seconds'] == 2.
    assert payload['operations']['quota']['actual_process_seconds'] is None
    assert payload['operations']['quota']['CPU_charge_status'] == 'not_reported_not_assumed_zero'
    second = loop.append_costs(first, tmp_path/'second-costs.json')
    assert not host.bound(second)['operations'] and host.bound(second)['prior_costs'] == first
