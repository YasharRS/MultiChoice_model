"""Harvest preserved, exact R1 results from an existing parallel dispatch.

Use after the original wave supervisor stops. This acquires its work-directory
lock, reuses verified banks from the exact runs, and writes a new feedback
receipt. Keep the original collection supervisor retired when handing off
collection. Existing native controllers may continue preserving remote results.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.monitor_final_wang_feedback import PRESERVED, run_stage
from tools.propose_final_wang_fit import SCHEMA, TASKS, bind, checked, read, require


BANK_SCHEMA = 'final_wang_candidate_native_bank_v1'


def validate_dispatch(index, history_path):
    task = index['task']
    require(index['status'] == 'cold_preflight_passed_waiting_dispatch' and task in TASKS,
            'The original immutable R1 dispatch index is required')
    request_set = checked(index['requests'])
    provenance = request_set['provenance']
    base = checked(index['pending_history'])
    history = checked(bind(history_path)) if history_path else base
    feedback = checked(index['feedback'])
    require(base['schema'] == history['schema'] == SCHEMA
            and base['objective_registration'] == history['objective_registration']
            and feedback['status'] == 'R1_feedback_reviewed' and feedback['archive_replay'] is False
            and feedback['task'] == task and feedback['objective'] == base['objective_registration']
            and request_set['schema'] == 'final_wang_native_requests_v1'
            and provenance['task'] == task and provenance['wave'] in (1, 2, 3)
            and provenance['inputs'] == feedback['history_after'],
            'The supplied history belongs to a different native objective or task')
    state = history['tasks'][task]
    before = base['tasks'][task]
    require(all(row in state['measurements'] for row in before['measurements']),
            'The canonical history must preserve the dispatch measurements')
    requests = {row['request_id']: row for row in request_set['requests']}
    prepared_ids = [row['request_id'] for row in index['preparations']]
    require(len(requests) == len(request_set['requests']) == len(prepared_ids)
            and set(requests) == set(prepared_ids) and bool(requests),
            'Dispatch preparations must cover each original request exactly once')
    return task, provenance['wave'], state, before, requests


def verify_bank(path, work, job, refs):
    require(path.resolve().parent.parent == work, 'The bank must be under the identical native run')
    receipt = bind(path)
    bank = checked(receipt)
    require(bank['schema'] == BANK_SCHEMA and bank['task'] == job['task'] and bank['ref'] == job['kernel_slug']
            and bank['job'] == job['job'] and bank['request_id'] == job['request_id'] and bank['version'] == 1
            and all(bank[name] == expected for name, expected in refs.items()),
            'The verified bank does not bind the exact preserved run')
    eligible = bank['native_controls_eligible']
    if eligible is True:
        require(bank['status'] == 'verified' and bank['repeats_per_image'] == 1
                and bank['native_data_paths'] == job['new_native_image_paths'], 'Full verified native coverage is required')
        require(bind(bank['endpoints']['path']) == bank['endpoints'], 'Verified bank endpoints changed')
    else:
        require(eligible is False and bank['status'] in ('verified', 'verified_terminal_technical_failure')
                and bank['endpoints'] is None and bank['native_data_paths'] == 0,
                'An unavailable cost needs an independently verified outcome')
    return receipt


def ready_bank(entry, request, wave_requests, supplied, numerical, output):
    preparation = entry['preparation']
    prep = checked(preparation)
    manifest = checked(prep['jobs_manifest'])
    job, = manifest['jobs']
    request_file = checked(prep['requests'])
    split, = request_file['requests']
    require(split == request and entry['account'] == request['account'] == job['account']
            and job['task'] == request['task'] and job['request_id'] == request['request_id']
            and request['repeat_ids'] == [0] and job['expected_version_number'] == 1
            and request_file['full_wave'] == wave_requests,
            'Preparation differs from the proposed parallel R1 setting')
    work = Path(prep['state']['path']).resolve().parent
    controller_path = work/'final_wang_controller.json'
    if not controller_path.is_file():
        return None, 'awaiting_controller'
    controller = read(controller_path)
    if controller['status'] not in PRESERVED:
        return None, controller['status']
    require(controller['preparation'] == preparation and controller['jobs_manifest'] == prep['jobs_manifest']
            and controller['ref'] == job['kernel_slug'] and controller['version'] == 1
            and all(attempt['status'] == 'terminal' for attempt in controller['attempts']),
            'The preserved controller belongs to another run')
    refs = dict(preparation=preparation, controller=bind(controller_path),
                terminal=controller['terminal'], official_submission=controller['official_server_audit'],
                inventory=controller['inventory'])
    saved = checked(refs['terminal'])['jobs'][job['job']]
    official = checked(refs['official_submission'])
    proof, = official['jobs']
    inventory = checked(refs['inventory'])
    require(saved['ref'] == proof['ref'] == job['kernel_slug'] and saved['version_number'] == proof['version'] == 1
            and saved['status'] == controller['exact_status'] == inventory['session_status']
            and inventory['backup_complete'] is True and not inventory.get('listing_stale')
            and official['status'] == 'verified' and official['jobs_manifest_sha256'] == prep['jobs_manifest']['sha256']
            and proof['is_private'] is True and proof['enable_gpu'] is True,
            'The preserved exact-version or published inventory proof differs')
    bank_dir = work/'verified_01'
    bank_path = supplied or bank_dir/'bank.json'
    if not bank_path.exists():
        require(supplied is None and not bank_dir.exists(),
                'Existing collection output requires review before verification can resume')
        run_stage(output, request['request_id'], numerical, 'tools.collect_final_wang_candidates',
                  '--preparation', preparation['path'], '--terminal', refs['terminal']['path'],
                  '--server', refs['official_submission']['path'], '--output', bank_dir)
    return verify_bank(bank_path, work, job, refs), None


def harvest(dispatch, variability, numerical, output, history=None, banks=()):
    dispatch, output = dispatch.resolve(), output.resolve()
    require(dispatch.name == 'dispatch_index.json' and dispatch.parent.name == 'prepared',
            'Use the dispatch index inside the existing parallel wave')
    supervisor = dispatch.parent.parent
    index = checked(bind(dispatch))
    history_path = history.resolve() if history else Path(index['pending_history']['path'])
    task, wave, state, before, requests = validate_dispatch(index, history_path)
    supplied = {}
    for path in banks:
        path = path.resolve(strict=True)
        key = read(path)['request_id']
        require(key in requests and key not in supplied, 'Supply one existing bank per exact dispatched candidate')
        supplied[key] = path

    # The original supervisor holds this lock for dispatch and collection.
    # Native controllers have separate locks and can finish preserving their runs.
    with state_lock(supervisor), state_lock(output):
        output.mkdir(exist_ok=False)
        status_path = output/'status.json'
        context = dict(task=task, dispatch=bind(dispatch), history=bind(history_path), remote_submissions=0)

        def stamp(phase, **fields):
            write_json(status_path, dict(context, status=phase, updated_at=now(), **fields))

        stamp('checking_preserved_parallel_results')
        ready, unresolved, previous = [], [], []
        try:
            for entry in index['preparations']:
                key = entry['request_id']
                request = requests[key]
                point = request['parameters']
                require(point in before['pending'], 'The proposed circuit was not pending at dispatch')
                if point not in state.get('pending', []):
                    require(point in state.get('reservations', []), 'The canonical history lost a pending circuit')
                    previous.append(key)
                    continue
                try:
                    bank, phase = ready_bank(entry, request, index['requests'], supplied.get(key), numerical, output)
                except (OSError, ValueError, KeyError) as exc:
                    unresolved.append(dict(request_id=key, phase='needs_local_review', error=str(exc)))
                    continue
                if bank:
                    ready.append(bank)
                else:
                    unresolved.append(dict(request_id=key, phase=phase))
            report = dict(banks=ready, unresolved=unresolved, previously_resolved=previous)
            if not ready:
                stamp('no_new_preserved_parallel_results' if unresolved else 'already_reconciled', **report)
                return bind(status_path)
            feedback = output/'feedback_01'
            options = [value for bank in ready for value in ('--bank', bank['path'])]
            run_stage(output, 'feedback', sys.executable, 'tools.control_final_wang_feedback', 'step',
                      '--history', history_path, '--task', task, '--wave', wave, '--variability', variability,
                      '--output', feedback, *options)
            receipt = bind(feedback/'feedback.json')
            result = checked(receipt)
            after = checked(result['history_after'])['tasks'][task]
            require(result['task'] == task and result['history_before'] == context['history']
                    and all(requests[row['request_id']]['parameters'] in after['pending'] for row in unresolved),
                    'The updated history lost unresolved circuits')
            stamp('partial_parallel_feedback' if unresolved else 'parallel_R1_feedback_preserved',
                  feedback=receipt, **report)
        except Exception as exc:
            stamp('needs_local_review', error=str(exc), banks=ready, unresolved=unresolved, previously_resolved=previous)
            raise
    return bind(status_path)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('dispatch', 'variability', 'numerical', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--history', type=Path, help='The latest canonical history_after path for this wave')
    parser.add_argument('--bank', type=Path, action='append', default=[],
                        help='An independently verified bank under an exact run in this wave')
    args = parser.parse_args()
    print(json.dumps(harvest(args.dispatch, args.variability, args.numerical, args.output, args.history, args.bank)))


if __name__ == '__main__':
    main()
