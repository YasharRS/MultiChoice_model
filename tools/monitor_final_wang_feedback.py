"""Collect preserved full-corpus runs and return measured costs to the local search."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.kaggle_parallel_vision import state_lock, write_json
from tools.propose_final_wang_fit import bind, checked, read, require, save


PRESERVED = {'native_artifacts_preserved', 'technical_failure_preserved'}
NEEDS_REVIEW = {'requires_exact_reconciliation', 'terminal_backup_incomplete', 'observation_watchdog'}


def run_stage(output, name, python, module, *args):
    log = output / f'{name}.log'
    with log.open('xb') as handle:
        result = subprocess.run([str(python), '-m', module, *map(str, args)],
                                stdout=handle, stderr=subprocess.STDOUT, check=False)
    require(result.returncode == 0, f'{name} exited {result.returncode}. See {log}')


def monitor(index_path, task, variability, numerical, output, accounts):
    index = read(index_path)
    task_info = index['tasks'][task]
    requests = checked(task_info['request'])
    prep = checked(task_info['preparation'])
    require(requests['provenance']['inputs'] == index['search']
            and prep['requests'] == task_info['request'], 'Preparation must bind the exact requests and search')
    request, = requests['requests']
    require(request['task'] == task, 'Request belongs to a different task')
    history = checked(index['search'])
    history['tasks'][task].setdefault('pending', []).append(request['parameters'])
    run = Path(prep['state']['path']).parent.resolve()
    output = output.resolve()
    with state_lock(output):
        output.mkdir(exist_ok=False)
        incoming = output / 'pending_history.json'
        save(incoming, history)
        status_path = output / 'status.json'
        context = dict(task=task, pid=os.getpid(), dispatch=bind(index_path), request_id=request['request_id'])
        write_json(status_path, dict(context, status='awaiting_exact_terminal_preservation'))
        try:
            controller_path = run / 'final_wang_controller.json'
            while True:
                if controller_path.is_file():
                    controller = read(controller_path)
                    require(controller['preparation'] == task_info['preparation'],
                            'Controller belongs to a different preparation')
                    if controller['status'] in PRESERVED:
                        break
                    require(controller['status'] not in NEEDS_REVIEW,
                            f'Running controller requires reconciliation. See {controller_path}')
                time.sleep(20)
            write_json(status_path, dict(context, status='collecting_exact_native_bank'))
            bank_dir = run / 'verified_01'
            run_stage(output, 'collector', numerical, 'tools.collect_final_wang_candidates',
                      '--preparation', task_info['preparation']['path'], '--terminal', controller['terminal']['path'],
                      '--server', controller['official_server_audit']['path'], '--output', bank_dir)
            write_json(status_path, dict(context, status='returning_measured_cost'))
            account_args = [value for account in accounts for value in ('--account', account)]
            run_stage(output, 'optimizer', sys.executable, 'tools.control_final_wang_feedback', 'step',
                      '--history', incoming, '--task', task, '--bank', bank_dir / 'bank.json',
                      '--variability', variability, '--output', output / 'feedback_01', '--wave', 1, *account_args)
            feedback = output / 'feedback_01' / 'feedback.json'
            write_json(status_path, dict(context, status='feedback_preserved', feedback=bind(feedback)))
        except Exception as exc:
            write_json(status_path, dict(context, status='needs_local_review', error=str(exc)))
            raise
    print(json.dumps(dict(task=task, feedback=str(feedback))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dispatch', 'variability', 'numerical', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--task', choices=('3class', '4class'), required=True)
    parser.add_argument('--account', action='append', default=[])
    args = parser.parse_args()
    monitor(args.dispatch, args.task, args.variability, args.numerical, args.output, args.account)


if __name__ == '__main__':
    main()
