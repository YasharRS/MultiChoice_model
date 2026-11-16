"""Prepare parallel private R1 runs from the first measured live feedback."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from tools.build_final_wang_candidates import prepare
from tools.kaggle_parallel_vision import state_lock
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
    with state_lock(run_root/'final_wang_followup_preflight'):
        start = datetime.now(timezone.utc)
        for slot, row in enumerate(request['requests']):
            split = save(output/f'request_{slot:02d}.json', dict(request, requests=[row], full_wave=request_binding))
            stamp = (start + timedelta(seconds=slot)).strftime('%Y%m%dt%H%M%Sz').lower()
            run = run_root/f'final-wang-{stamp}'
            while run.exists():
                start += timedelta(seconds=1)
                stamp = (start + timedelta(seconds=slot)).strftime('%Y%m%dt%H%M%Sz').lower()
                run = run_root/f'final-wang-{stamp}'
            preparation = prepare(Path(split['path']), run, stamp)
            jars.append(dict(account=row['account'], request_id=row['request_id'], preparation=preparation))
    return save(output/'dispatch_index.json',
                dict(status='cold_preflight_passed_waiting_dispatch', task=task, feedback=bind(feedback_path),
                     requests=request_binding, pending_history=pending, preparations=jars, new_remote_submissions=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feedback', type=Path, required=True)
    parser.add_argument('--account', action='append', required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_followup(args.feedback, args.account, args.run_root, args.output)))


if __name__ == '__main__':
    main()
