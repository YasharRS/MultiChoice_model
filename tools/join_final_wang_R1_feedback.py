"""Join parallel exact-version R1 feedback before the next optimizer wave."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from time import sleep

from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.monitor_final_wang_feedback import run_stage
from tools.propose_final_wang_fit import bind, checked, read, require


TERMINAL = {'feedback_preserved', 'needs_local_review'}


def feedback_inputs(history, task, statuses):
    receipts, options, unresolved = [], [], []
    for source, status in statuses:
        require(status['status'] in TERMINAL and status['task'] == task,
                'Expected terminal feedback from the same task')
        if status['status'] == 'needs_local_review':
            unresolved.append(bind(source))
            continue
        receipt = status['feedback']
        feedback = checked(receipt)
        require(receipt not in receipts and feedback['task'] == task
                and feedback['objective'] == history['objective_registration']
                and feedback['archive_replay'] is False
                and feedback['status'] == 'R1_feedback_reviewed',
                'Duplicate feedback or different native study')
        receipts.append(receipt)
        for score in feedback['newly_received_real_costs']:
            checked(score)
            options.extend(('--score', score['path']))
        for unavailable in feedback['unusable_results']:
            kind = 'score' if 'score' in unavailable else 'bank'
            value = unavailable[kind]
            checked(value)
            options.extend(('--'+kind, value['path']))
    return receipts, options, unresolved


def join(history, task, statuses, variability, output, *, first_measured_cost=False):
    history, output = history.resolve(), output.resolve()
    require(len(set(path.resolve() for path in statuses)) >= 2,
            'Supply separate parallel feedback watchers')
    with state_lock(output):
        output.mkdir(exist_ok=False)
        status_path = output/'status.json'
        context = dict(task=task, history=bind(history), sources=[str(path.resolve()) for path in statuses])

        def stamp(phase, **fields):
            write_json(status_path, dict(context, status=phase, updated_at=now(), **fields))

        stamp('awaiting_parallel_exact_feedback')
        try:
            while True:
                states = [(path, read(path)) for path in statuses if path.is_file()]
                terminal = [(path, state) for path,state in states if state['status'] in TERMINAL]
                has_cost = first_measured_cost and any(
                    state['status'] == 'feedback_preserved' and checked(state['feedback'])['newly_received_real_costs']
                    for _, state in terminal)
                if has_cost or len(terminal) == len(statuses):
                    break
                sleep(20)
            receipts, options, unresolved = feedback_inputs(checked(context['history']), task, terminal)
            require(bool(options), 'No independently measured or reconciled outcomes to join')
            finished_paths = {path for path,_ in terminal}
            pending = [str(path.resolve()) for path in statuses if path not in finished_paths]
            stamp('joining_parallel_exact_feedback', input_feedback=receipts, unresolved=unresolved, pending=pending)
            joint = output/'feedback_01'
            run_stage(output, 'join', sys.executable, 'tools.control_final_wang_feedback', 'step', '--history',
                      history, '--task', task, '--variability', variability, '--output', joint, '--wave', 2, *options)
            stamp('needs_local_review' if unresolved else 'feedback_preserved',
                  feedback=bind(joint/'feedback.json'), input_feedback=receipts, unresolved=unresolved, pending=pending)
        except Exception as exc:
            stamp('needs_local_review', error=str(exc))
            raise


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('history', 'variability', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--task', choices=('3class', '4class'), required=True)
    parser.add_argument('--status', type=Path, action='append', required=True)
    parser.add_argument('--first-measured-cost', action='store_true',
                        help='Return the first usable measured cost while preserving other pending circuits')
    args = parser.parse_args()
    join(args.history, args.task, args.status, args.variability, args.output, first_measured_cost=args.first_measured_cost)


if __name__ == '__main__':
    main()
