"""Prepare parallel private R1 runs from the first measured live feedback."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from tools.build_final_wang_candidates import prepare
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.monitor_final_wang_feedback import PRESERVED, run_stage
from tools.propose_final_wang_fit import bind, checked, find_requests, read, require, save


def prepare_followup(feedback_path, accounts, run_root, output):
    feedback = read(feedback_path)
    require(feedback['status'] == 'R1_feedback_reviewed' and feedback['archive_replay'] is False
            and bool(feedback['newly_received_real_costs']),
            'Verify the first live native cost before parallel follow-up dispatch')
    for receipt in feedback['newly_received_real_costs']:
        score = checked(receipt)
        require(score['task'] == feedback['task'] and score['registration'] == feedback['objective']
                and score['actual_native_objective'] is True, 'Only exact same-study live costs may initialize follow-up')
    history_binding = feedback['history_after']
    history = checked(history_binding)
    task = feedback['task']
    output.mkdir(exist_ok=False)
    request_binding = find_requests(Path(history_binding['path']), task, 2, accounts, output/'parallel_R1_requests.json')
    request = checked(request_binding)
    history['tasks'][task].setdefault('pending', []).extend(row['parameters'] for row in request['requests'])
    pending = save(output/'pending_history.json', history)
    jars = []
    with state_lock(run_root/f'final_wang_followup_preflight_{task}'):
        start = datetime.now(timezone.utc)
        parity = int(task[0]) % 2
        start += timedelta(seconds=(parity - int(start.timestamp())) % 2)
        for slot, row in enumerate(request['requests']):
            split = save(output/f'request_{slot:02d}.json', dict(request, requests=[row], full_wave=request_binding))
            stamp = (start + timedelta(seconds=2*slot)).strftime('%Y%m%dt%H%M%Sz').lower()
            run = run_root/f'final-wang-{stamp}'
            while run.exists():
                start += timedelta(seconds=2)
                stamp = (start + timedelta(seconds=2*slot)).strftime('%Y%m%dt%H%M%Sz').lower()
                run = run_root/f'final-wang-{stamp}'
            preparation = prepare(Path(split['path']), run, stamp)
            jars.append(dict(account=row['account'], request_id=row['request_id'], preparation=preparation))
    return save(output/'dispatch_index.json',
                dict(status='cold_preflight_passed_waiting_dispatch', task=task, feedback=bind(feedback_path),
                     requests=request_binding, pending_history=pending, preparations=jars, new_remote_submissions=0))


def run_when_verified(first_status, accounts, run_root, output, api_python, numerical, variability):
    """Dispatch one parallel wave only after successful live feedback for this task."""
    with state_lock(output):
        output.mkdir(exist_ok=False)
        receipt_path = output / 'status.json'
        def stamp(status, **fields):
            write_json(receipt_path, dict(status=status, first_status=str(first_status),
                                          updated_at=datetime.now(timezone.utc).isoformat(), **fields))
        stamp('awaiting_first_live_cost', accounts=accounts)
        try:
            while True:
                status = read(first_status)
                if status['status'] == 'feedback_preserved':
                    break
                require(status['status'] != 'needs_local_review', 'First live feedback requires review')
                sleep(20)
            feedback = checked(status['feedback'])
            require(bool(feedback['newly_received_real_costs']), 'First live execution has no valid measured cost')
            if not accounts:
                owners = (checked(checked(receipt)['bank'])['ref'].split('/',1)[0]
                          for receipt in feedback['newly_received_real_costs'])
                accounts = list(dict.fromkeys(owners))[:3]
            dispatch = prepare_followup(Path(status['feedback']['path']), accounts, run_root, output/'prepared')
            plan = checked(dispatch)
            commands = [arg for job in plan['preparations'] for arg in ('--preparation', job['preparation']['path'])]
            stamp('dispatching_parallel_R1', dispatch=dispatch)
            with (output/'dispatch.log').open('xb') as log:
                process = subprocess.run([str(api_python), '-m', 'tools.run_final_wang_candidates', '--run', *commands],
                                         stdout=log, stderr=subprocess.STDOUT, check=False)
            banks, unresolved = [], []
            for job in plan['preparations']:
                prep = checked(job['preparation'])
                work = Path(prep['state']['path']).parent
                controller_path = work/'final_wang_controller.json'
                if not controller_path.exists() or read(controller_path)['status'] not in PRESERVED:
                    unresolved.append(job['request_id'])
                    continue
                controller = read(controller_path)
                bank_dir = work/'verified_01'
                run_stage(output, job['request_id'], numerical, 'tools.collect_final_wang_candidates',
                          '--preparation', job['preparation']['path'], '--terminal', controller['terminal']['path'],
                          '--server', controller['official_server_audit']['path'], '--output', bank_dir)
                banks.extend(('--bank', str(bank_dir/'bank.json')))
            require(bool(banks), 'All parallel runs require technical reconciliation')
            run_stage(output, 'feedback', sys.executable, 'tools.control_final_wang_feedback', 'step',
                      '--history', plan['pending_history']['path'], '--task', plan['task'], '--wave', 2,
                      '--variability', variability, '--output', output/'feedback_01', *banks)
            stamp('partial_parallel_feedback' if unresolved else 'parallel_R1_feedback_preserved',
                  dispatch=dispatch, feedback=bind(output/'feedback_01'/'feedback.json'),
                  unresolved=unresolved, dispatch_exit_code=process.returncode)
        except Exception as exc:
            stamp('needs_local_review', error=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--feedback', type=Path)
    source.add_argument('--wait-for-first', type=Path)
    allocation = parser.add_mutually_exclusive_group(required=True)
    allocation.add_argument('--account', action='append')
    allocation.add_argument('--use-returned-accounts', action='store_true',
                            help='Use only the owners of the verified native results')
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--api-python', type=Path)
    parser.add_argument('--numerical', type=Path)
    parser.add_argument('--variability', type=Path)
    args = parser.parse_args()
    if args.wait_for_first:
        require(all((args.api_python, args.numerical, args.variability)),
                'The live wave requires both interpreters and the same-task repeat guide')
        run_when_verified(args.wait_for_first, args.account, args.run_root, args.output,
                          args.api_python, args.numerical, args.variability)
    else:
        require(args.account is not None, 'Offline preparation needs an explicit account allocation')
        print(json.dumps(prepare_followup(args.feedback, args.account, args.run_root, args.output)))


if __name__ == '__main__':
    main()
