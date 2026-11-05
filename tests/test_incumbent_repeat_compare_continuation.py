from copy import deepcopy
import json
from pathlib import Path

import pytest

from tools import continue_incumbent_repeat_compare as continuation


def test_parser_requires_registered_authority_and_rejects_extra_actions():
    assert continuation.parse_arguments(['--registration', 'scope.json']).registration == Path('scope.json')
    for args in ([], ['--registration', 'scope.json', '--submit']):
        with pytest.raises(SystemExit):
            continuation.parse_arguments(args)


def test_controller_command_must_belong_to_exact_run_and_execution():
    jobs, state, execution = map(Path, ('manifest.json', 'state.json', 'execution.json'))
    command = [str(continuation.ROOT/continuation.MONITOR), '--jobs', str(jobs),
        '--state', str(state), '--registration', str(execution)]
    continuation.controller_command(command, jobs, state, execution)
    for position, replacement in ((0, 'foreign.py'), (2, 'other.json'), (6, 'other_execution.json')):
        bad = list(command); bad[position] = replacement
        with pytest.raises(ValueError):
            continuation.controller_command(bad, jobs, state, execution)


def test_one_execution_guard_persists_intent_before_launch_and_never_repeats(tmp_path):
    record = tmp_path/'continuation.json'
    value = dict(status='running', assembler_attempt=None)
    continuation.claim_assembly(value, record, ['frozen-assembler'], tmp_path/'log')
    saved = json.loads(record.read_text())
    assert saved['assembler_attempt']['status'] == 'launch_intent_persisted'
    assert saved['assembler_attempt']['command'] == ['frozen-assembler']
    with pytest.raises(FileExistsError, match='never repeat'):
        continuation.claim_assembly(value, record, ['second-assembler'], tmp_path/'log2')
    assert json.loads(record.read_text()) == saved


def test_missing_controller_is_a_wait_and_reused_pid_is_an_error(tmp_path, monkeypatch):
    reg = dict(controller_record=str(tmp_path/'controller.json'), jobs_manifest={'path': 'manifest', 'sha256': 'a'},
        native_execution_registration={'path': 'execution', 'sha256': 'b'})
    assert continuation.inspect_controller(reg, {'run_id': 'run'}, {'state_path': 'state'}) == (
        'waiting_for_existing_controller_record', None)
    record = dict(schema=continuation.CONTROLLER_SCHEMA, jobs_manifest=reg['jobs_manifest'],
        registration=reg['native_execution_registration'], held_human_outcomes_read=False,
        human_fitting_performed=False, command=['placeholder'], pid=1234, status='running')
    (tmp_path/'controller.json').write_text(json.dumps(record))
    monkeypatch.setattr(continuation, 'controller_command', lambda *args: None)
    monkeypatch.setattr(continuation, 'process_info', lambda _: dict(ProcessId=1234, CommandLine='foreign worker'))
    with pytest.raises(ValueError, match='reused'):
        continuation.inspect_controller(reg, {'run_id': 'run'}, {'state_path': 'state'})


def test_verified_native_controller_must_exit_before_assembly(tmp_path, monkeypatch):
    reg = dict(controller_record=str(tmp_path/'controller.json'), jobs_manifest={'path': 'manifest', 'sha256': 'a'},
        native_execution_registration={'path': 'execution', 'sha256': 'b'})
    record = dict(schema=continuation.CONTROLLER_SCHEMA, jobs_manifest=reg['jobs_manifest'],
        registration=reg['native_execution_registration'], held_human_outcomes_read=False,
        human_fitting_performed=False, command=['placeholder'], pid=1234, status='native_bank_verified')
    (tmp_path/'controller.json').write_text(json.dumps(record))
    monkeypatch.setattr(continuation, 'controller_command', lambda *args: None)
    monkeypatch.setattr(continuation, 'process_info', lambda _: dict(ProcessId=1234,
        CommandLine='python monitor_incumbent_repeat_compare.py --jobs run/manifest.json'))
    assert continuation.inspect_controller(reg, {'run_id': 'run'}, {'state_path': 'state'})[0] == (
        'waiting_for_verified_native_controller_exit')
    monkeypatch.setattr(continuation, 'process_info', lambda _: None)
    assert continuation.inspect_controller(reg, {'run_id': 'run'}, {'state_path': 'state'})[0] == 'native_bank_verified'


def test_result_cannot_smuggle_held_scores_observer_fitting_or_promotion():
    reg = dict(scientific_registration={'path': 'scientific', 'sha256': 'a'})
    inputs = dict(native_bank={'path': 'bank', 'sha256': 'b'}, native_costs={'path': 'costs', 'sha256': 'c'})
    result = dict(schema=continuation.RESULT_SCHEMA, status='verified', registration=reg['scientific_registration'],
        native_bank=inputs['native_bank'], costs=inputs['native_costs'], new_observer_fits=0,
        held_human_outcomes_read=False, best_promoted=False, human_fit_accepted=False, goal_complete=False,
        union=dict(actual_native_paths=4320), conditions=dict(a1={}, a1p5={}))
    continuation.check_result(result, reg, inputs)
    for field, invalid in (('new_observer_fits', 1), ('held_human_outcomes_read', True),
            ('best_promoted', True), ('human_fit_accepted', True), ('goal_complete', True)):
        bad = deepcopy(result); bad[field] = invalid
        with pytest.raises(ValueError, match='identity/scope'):
            continuation.check_result(bad, reg, inputs)


def test_existing_continuation_blocks_before_any_native_inspection(tmp_path, monkeypatch):
    record, output = tmp_path/'record.json', tmp_path/'output'
    record.write_text('{"status":"running"}')
    reg = dict(record_path=str(record), output_path=str(output))
    monkeypatch.setattr(continuation, 'policy', lambda _: (reg, {}, {}, tmp_path, Path('python')))
    monkeypatch.setattr(continuation, 'inspect_controller', lambda *args: pytest.fail('duplicate inspected inputs'))
    with pytest.raises(FileExistsError, match='never duplicate'):
        continuation.continue_once(tmp_path/'registration')
