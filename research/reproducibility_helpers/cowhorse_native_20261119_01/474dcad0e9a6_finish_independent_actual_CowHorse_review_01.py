"""Run one independent review after the existing exact native collector exits."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

def now():
    return datetime.now(timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_bytes())

def pin(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))

def checked(receipt):
    assert pin(receipt['path'])['sha256'] == receipt['sha256'], receipt['path']
    return read(receipt['path'])

def save(path, value):
    path = Path(path)
    pending = path.with_suffix('.state-pending.json')
    with pending.open('w', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    pending.replace(path)

def validate(registration):
    reg = read(registration)
    assert reg['schema'] == 'one_K3_CowHorse_feature_terminal_independent_review_controller_v1'
    assert pin(__file__)['sha256'] == reg['controller']['sha256']
    plan = checked(reg['prospective_review_plan'])
    for receipt in [reg['registrar'], plan['source'], plan['scalar_helper'], plan['launcher'], plan['lifecycle'], *plan['pins']]:
        assert pin(receipt['path'])['sha256'] == receipt['sha256'], receipt['path']
    assert plan['maximum_global_single_thread_workers'] == 2 and plan['threads_per_worker'] == 1
    assert reg['submissions_allowed'] == 0 and not reg['accepted']
    return reg, plan

def child(command, name, output, state, state_path):
    record = dict(name=name, command=command, started_at=now())
    with (output/(name+'.log')).open('xb') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        record.update(pid=process.pid, status='live')
        state['children'].append(record)
        save(state_path, state)
        # The registered review launcher supplies its own180s worker watchdog.
        # An observation timeout here never triggers a duplicate process.
        while process.poll() is None:
            record.update(handle_confirmed_live_at=now())
            save(state_path, state)
            time.sleep(5)
        record.update(status='terminal', exit_code=process.returncode, finished_at=now())
        save(state_path, state)
        assert process.returncode == 0, (name, process.returncode)

def run(registration):
    reg, plan = validate(registration)
    spec = importlib.util.spec_from_file_location('_independent_terminal_lifecycle', plan['lifecycle']['path'])
    life = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(life)
    from tools.kaggle_parallel_vision import state_lock
    output = Path(reg['output'])
    with state_lock(output.with_name(output.name+'_lease')):
        assert not output.exists(), 'Existing controller must be reconciled; never start a duplicate.'
        output.mkdir()
        state_path = output/'runtime.json'
        state = dict(schema='one_K3_CowHorse_feature_independent_review_runtime_v1', pid=os.getpid(), started_at=now(),
            registration=pin(registration), status='waiting_for_original_collector_terminal',
            parent_holds_no_numerical_slot=True, children=[], accepted=False, submissions=0)
        save(state_path, state)
        deadline = time.monotonic()+reg['operational_wait_watchdog_seconds']
        try:
            while time.monotonic() < deadline:
                validate(registration)
                runtime = read(reg['original_finalizer_runtime'])
                state.update(checked_at=now(), original_collector_status=runtime['status'],
                    original_collector_pid=runtime['pid'], original_collector_handle_live=life.pid_alive(runtime['pid']))
                save(state_path, state)
                if runtime['status'] == 'native_R1_bank_verified_pending_independent_review':
                    if not state['original_collector_handle_live']:
                        break
                elif not state['original_collector_handle_live']:
                    state.update(status='original_collection_ended_without_valid_bank_no_review', finished_at=now())
                    save(state_path, state)
                    return 1
                time.sleep(30)
            else:
                state.update(status='operational_wait_ended_no_review', finished_at=now())
                save(state_path, state)
                return 2
            # The registrar freezes hashes only after all original processes and
            # worker receipts establish a terminal, fully preserved native bank.
            state.update(status='freezing_terminal_independent_review_inputs')
            save(state_path, state)
            child([plan['numerical_python'], '-B', reg['registrar']['path']], 'register', output, state, state_path)
            terminal_registration = Path(reg['terminal_review_registration'])
            actual = read(terminal_registration)
            assert actual['source'] == plan['source'] and actual['output'] == plan['output']
            state.update(status='independent_raw_and_scalar_review_running', terminal_review_registration=pin(terminal_registration))
            save(state_path, state)
            child([plan['numerical_python'], '-B', plan['launcher']['path'], '--registration', str(terminal_registration)],
                'independent_review', output, state, state_path)
            report = Path(plan['output'])/'report.json'
            value = read(report)
            assert value['status'] == 'passed' and value['registration']['sha256'] == pin(terminal_registration)['sha256']
            assert value['no_new_fits'] and value['no_API'] and value['no_new_native_run'] and not value['accepted']
            state.update(status='actual_R1_result_independently_verified', report=pin(report), finished_at=now(),
                automatic_next_submission=False, final_identity_locked=False)
            save(state_path, state)
            print(json.dumps(dict(status=state['status'], report=state['report'], accepted=False)))
            return 0
        except BaseException as error:
            state.update(status='independent_review_failure_preserved_no_retry', error=repr(error), finished_at=now())
            save(state_path, state)
            raise

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if args.validate_only:
        reg, _ = validate(args.registration)
        print(json.dumps(dict(status='validated_without_waiter_or_review', output=reg['output'], submissions=0)))
        return 0
    return run(args.registration)

if __name__ == '__main__':
    raise SystemExit(main())
