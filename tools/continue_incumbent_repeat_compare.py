"""One finite, registered native-bank -> ownTRAIN choice-review continuation.

Wait for the existing native controller; never launch or restart that controller.
Run the frozen paired-R3 assembler once after complete native preservation. No
API operation, observer fitting, held-human scoring, or model promotion occurs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import state_lock, write_json

SCHEMA = 'registered_goal34_repeat_compare_choice_continuation_v1'
RECORD_SCHEMA = 'finite_goal34_repeat_compare_choice_continuation_v1'
CONTROLLER_SCHEMA = 'finite_goal34_incumbent_repeat_compare_native_controller_v34'
BANK_SCHEMA = 'verified_incumbent_paired_precision_additional_repeat_bank_v34'
RESULT_SCHEMA = 'independent_K4t5_paired_a1_a1p5_R3_choice_confirmation_v34'
OWN_SOURCE = 'tools/continue_incumbent_repeat_compare.py'
ASSEMBLER = 'tools/assemble_incumbent_repeat_compare.py'
MONITOR = 'tools/monitor_incumbent_repeat_compare.py'
RESERVE = 512 * 1024**2


def read(path):
    for attempt in range(20):
        try:
            return json.loads(Path(path).read_text(encoding='utf-8-sig'))
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.05)


def bind(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Immutable continuation binding changed')
    return read(spec['path'])


def finite(value, minimum, maximum, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not minimum <= value <= maximum):
        raise ValueError('Register finite operational '+name)
    return value


def guard_sources(hashes):
    for name, digest in hashes.items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or bind(path)['sha256'] != digest:
            raise ValueError('Continuation-bound source changed: '+name)


def policy(registration):
    reg = read(registration)
    if (reg.get('schema') != SCHEMA or reg.get('status') != 'registered_before_choice_continuation'
            or reg.get('ownTRAIN_choices_only') is not True
            or reg.get('held_human_outcomes_read') is not False
            or reg.get('observer_fitting') is not False
            or reg.get('new_remote_actions') is not False):
        raise ValueError('Prospective ownTRAIN-only continuation registration required')
    manifest = bound(reg['jobs_manifest'])
    scientific = bound(reg['scientific_registration'])
    execution = bound(reg['native_execution_registration'])
    work = (ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']).resolve()
    design = bound(manifest['native_measurement_design'])
    if (design['registration'] != reg['scientific_registration']
            or scientific.get('observer_fitting') is not False
            or scientific.get('held_human_outcomes_used') is not False
            or execution.get('schema') != 'registered_goal34_incumbent_repeat_compare_native_execution_v34'
            or execution.get('status') != 'ready_for_single_exact_submission'
            or execution.get('jobs_manifest') != reg['jobs_manifest']
            or execution.get('native_design') != manifest['native_measurement_design']):
        raise ValueError('Exact scientific and native execution ownership required')
    expected = dict(controller_record=work/'incumbent_repeat_compare_native_controller.json',
        record_path=work/'repeat_compare_choice_continuation_01.json',
        output_path=work/'paired_R3_choice_review_01',
        native_bank=work/'verified_native_01/comparison.json')
    if any(Path(reg[name]).resolve() != path for name, path in expected.items()):
        raise ValueError('Continuation paths escaped the fixed native run')
    if Path(scientific['native_costs_to_bind_at_collect']).resolve() != work/'account_and_local_costs_after_native_01.json':
        raise ValueError('Original native cost receipt path changed')
    required = {OWN_SOURCE, ASSEMBLER, MONITOR}
    if not required.issubset(reg.get('source_sha256', {})):
        raise ValueError('Continuation, assembler and monitor sources must be bound')
    guard_sources(scientific['source_sha256'])
    guard_sources(execution['source_sha256'])
    guard_sources(reg['source_sha256'])
    science = (ROOT.parent/'work/vision_runtime/Scripts/python.exe').resolve()
    if Path(sys.executable).resolve() != science:
        raise ValueError('Use the registered numerical interpreter')
    finite(reg['wait_watchdog_seconds'], 600, 172800, 'native wait watchdog')
    finite(reg['assembly_watchdog_seconds'], 1, 86400, 'assembly watchdog')
    finite(reg['poll_seconds'], 1, 60, 'poll interval')
    finite(reg['output_forecast_bytes'], 1, 1024**3, 'output byte forecast')
    if reg.get('save_reserve_bytes') != RESERVE:
        raise ValueError('The unchanged 512 MiB save reserve is required')
    for spec in reg.get('prior_costs', []):
        bound(spec)
    return reg, manifest, execution, work, science


def process_info(pid):
    """Read-only process identity; never infer stopped from an observation error."""
    if type(pid) is not int or pid <= 0:
        raise ValueError('A positive exact native controller PID is required')
    if os.name == 'nt':
        code = (f'$p=Get-CimInstance Win32_Process -Filter "ProcessId={pid}"; '
                'if($p){$p|Select-Object ProcessId,Name,CommandLine,CreationDate|ConvertTo-Json -Compress}')
        answer = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', code],
            capture_output=True, text=True, timeout=30,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if answer.returncode:
            raise RuntimeError('Native controller process observation failed')
        return json.loads(answer.stdout) if answer.stdout.strip() else None
    path = Path('/proc')/str(pid)/'cmdline'
    try:
        command = path.read_bytes().replace(b'\0', b' ').decode()
    except FileNotFoundError:
        return None
    return dict(ProcessId=pid, Name=command.split(' ', 1)[0], CommandLine=command)


def controller_command(command, jobs, state, execution):
    if not isinstance(command, list) or not command:
        raise ValueError('Native controller command receipt is missing')
    parser = argparse.ArgumentParser(add_help=False)
    for name in ('jobs', 'state', 'registration'):
        parser.add_argument('--'+name, type=Path, required=True)
    try:
        args = parser.parse_args(command[1:])
    except SystemExit as exc:
        raise ValueError('Unexpected native controller command') from exc
    if (Path(command[0]).resolve() != (ROOT/MONITOR).resolve()
            or args.jobs.resolve() != Path(jobs).resolve()
            or args.state.resolve() != Path(state).resolve()
            or args.registration.resolve() != Path(execution).resolve()):
        raise ValueError('Native controller command belongs to another run')


def inspect_controller(reg, manifest, execution):
    path = Path(reg['controller_record'])
    if not path.exists():
        return 'waiting_for_existing_controller_record', None
    record = read(path)
    if (record.get('schema') != CONTROLLER_SCHEMA
            or record.get('jobs_manifest') != reg['jobs_manifest']
            or record.get('registration') != reg['native_execution_registration']
            or record.get('held_human_outcomes_read') is not False
            or record.get('human_fitting_performed') is not False):
        raise ValueError('Unique native controller identity/scope changed')
    controller_command(record.get('command'), reg['jobs_manifest']['path'], execution['state_path'],
        reg['native_execution_registration']['path'])
    live = process_info(record.get('pid'))
    if live is not None:
        command = live.get('CommandLine') or ''
        if (Path(MONITOR).name.lower() not in command.lower()
                or manifest['run_id'].lower() not in command.lower()
                or int(live.get('ProcessId', -1)) != record['pid']):
            raise ValueError('Native controller PID was reused or has a foreign command')
    status = record.get('status')
    if status == 'native_bank_verified':
        return ('waiting_for_verified_native_controller_exit' if live is not None else 'native_bank_verified'), record
    if status != 'running':
        raise RuntimeError('Native controller stopped without a verified complete bank: '+str(status))
    if live is None:
        raise RuntimeError('Native controller exited without a terminal verification record')
    return 'waiting_for_existing_native_controller', record


def verified_inputs(reg, native):
    if native.get('verified_bank') != bind(reg['native_bank']):
        raise ValueError('Native controller bank binding differs')
    bank = bound(native['verified_bank'])
    costs = bound(native['costs'])
    if (bank.get('schema') != BANK_SCHEMA or bank.get('status') != 'verified'
            or bank.get('jobs_manifest') != reg['jobs_manifest']
            or len(bank.get('jobs', [])) != 2 or len(bank.get('candidates', [])) != 4
            or bank.get('native_data_paths') != 2880
            or costs.get('status') != 'native_bank_verified'
            or costs.get('verified_bank') != native['verified_bank']
            or costs.get('all_prior_charges_retained') is not True
            or costs.get('no_behavioral_fitting') is not True):
        raise ValueError('Complete preserved native bank and additive costs are required')
    return dict(native_controller=bind(reg['controller_record']), native_bank=native['verified_bank'],
        native_costs=native['costs'])


def claim_assembly(value, record, command, log):
    """Persist intent before Popen; an interrupted attempt can never run twice."""
    if value.get('assembler_attempt') is not None:
        raise FileExistsError('Preserve the existing assembly attempt; never repeat automatically')
    value['assembler_attempt'] = dict(status='launch_intent_persisted', command=command, log=str(log),
        recorded_at=datetime.now(timezone.utc).isoformat(), actual_process_seconds=None,
        actual_process_seconds_unknown_not_zero=True)
    write_json(record, value)


def check_result(result, reg, inputs):
    if (result.get('schema') != RESULT_SCHEMA or result.get('status') != 'verified'
            or result.get('registration') != reg['scientific_registration']
            or result.get('native_bank') != inputs['native_bank']
            or result.get('costs') != inputs['native_costs']
            or result.get('new_observer_fits') != 0
            or result.get('held_human_outcomes_read') is not False
            or result.get('best_promoted') is not False
            or result.get('human_fit_accepted') is not False
            or result.get('goal_complete') is not False
            or result.get('union', {}).get('actual_native_paths') != 4320
            or set(result.get('conditions', {})) != {'a1', 'a1p5'}):
        raise ValueError('Choice-only paired R3 result identity/scope differs')


def continue_once(registration):
    registration = Path(registration).resolve()
    reg, manifest, execution, work, science = policy(registration)
    record, output = Path(reg['record_path']), Path(reg['output_path'])
    if record.exists() or output.exists():
        raise FileExistsError('Inspect the existing continuation/output; never duplicate it')
    tick, cpu = time.monotonic(), time.process_time()
    value = dict(schema=RECORD_SCHEMA, status='running', phase='waiting_for_existing_native_controller',
        pid=os.getpid(), command=sys.argv, registration=bind(registration), jobs_manifest=reg['jobs_manifest'],
        assembler_attempt=None, no_API_or_submission=True, no_new_native_paths=True,
        ownTRAIN_choices_only=True, held_human_outcomes_read=False, new_observer_fits=0,
        new_fitting=False, recurring_scheduler=False, best_promoted=False,
        human_fit_accepted=False, goal_complete=False)

    def save(**fields):
        value.update(fields, updated_at=datetime.now(timezone.utc).isoformat(),
            wall_seconds=time.monotonic()-tick, actual_process_seconds=time.process_time()-cpu)
        write_json(record, value)

    with state_lock(record):
        # Exclusive creation closes the check-to-launch race across independent callers.
        with record.open('x', encoding='utf-8') as stream:
            json.dump(value, stream)
        try:
            while time.monotonic()-tick < reg['wait_watchdog_seconds']:
                if bind(registration) != value['registration']:
                    raise ValueError('Registered continuation authority changed')
                guard_sources(reg['source_sha256'])
                phase, native = inspect_controller(reg, manifest, execution)
                save(phase=phase)
                if phase == 'native_bank_verified':
                    inputs = verified_inputs(reg, native)
                    save(phase='complete_native_bank_bound', inputs=inputs)
                    break
                time.sleep(reg['poll_seconds'])
            else:
                raise TimeoutError('Finite local wait watchdog elapsed; native controller and notebooks remain untouched')
            if output.exists():
                raise FileExistsError('Existing review output must be preserved, never rerun')
            if shutil.disk_usage(work).free < reg['save_reserve_bytes'] + reg['output_forecast_bytes']:
                raise OSError('Choice review forecast would consume the save reserve')
            guard_sources(reg['source_sha256'])
            if bind(registration) != value['registration']:
                raise ValueError('Registered continuation authority changed')
            log = work/'paired_R3_choice_review_01.log'
            command = [str(science), '-X', 'utf8', '-u', str(ROOT/ASSEMBLER),
                '--registration', reg['scientific_registration']['path'],
                '--bank', reg['native_bank'], '--output', str(output)]
            claim_assembly(value, record, command, log)
            started = time.monotonic()
            with log.open('x', encoding='utf-8') as stream:
                child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                    env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                        MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1'),
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                value['assembler_attempt'].update(status='running', pid=child.pid)
                save(phase='assembling_registered_ownTRAIN_choices')
                try:
                    code = child.wait(timeout=reg['assembly_watchdog_seconds'])
                except subprocess.TimeoutExpired:
                    save(phase='owned_assembler_watchdog_elapsed', assembler_pid=child.pid)
                    if os.name == 'nt':
                        subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
                            capture_output=True, timeout=30,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    else:
                        child.terminate()
                    child.wait(timeout=30)
                    value['assembler_attempt'].update(status='terminal_watchdog', exit_code=child.returncode,
                        wall_seconds=time.monotonic()-started, log_binding=bind(log))
                    save()
                    raise TimeoutError('Owned assembler watchdog; preserve attempt, no automatic repeat')
            value['assembler_attempt'].update(status='terminal', exit_code=code,
                wall_seconds=time.monotonic()-started, log_binding=bind(log))
            save()
            if code:
                raise RuntimeError('Frozen assembler failed; preserve cause before any new attempt')
            result_path = output/'comparison.json'
            result = read(result_path)
            check_result(result, reg, inputs)
            value['assembler_attempt'].update(actual_process_seconds=result['actual_process_seconds'],
                actual_process_seconds_unknown_not_zero=False)
            save(status='ownTRAIN_choice_review_verified', phase='awaiting_scientific_review_not_human_fit',
                result=bind(result_path), assembler_actual_process_seconds=result['actual_process_seconds'],
                assembler_wall_seconds=result['wall_seconds'])
            return value
        except Exception as exc:
            failure = work/'repeat_compare_choice_continuation_failure_01.txt'
            with failure.open('x', encoding='utf-8') as stream:
                stream.write(traceback.format_exc())
            save(status='needs_cause_review', phase='continuation_stopped_without_repeat',
                error=type(exc).__name__+': '+str(exc), failure=bind(failure))
            raise


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parse_arguments()
    result = continue_once(args.registration)
    print(json.dumps(dict(status=result['status'], result=result.get('result'))), flush=True)
