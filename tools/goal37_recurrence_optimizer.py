"""Finite local Goal37 Ax optimizer; no upload, submission or neural execution.

initialize imports the one registered exact cached center per task. ask reserves
three Sobol points followed by at most three constrained noisy BO points. tell
consumes independently reviewed native records. export/recover never re-ask.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'

from behavioral.research import recurrence_interaction_ax as engine
from behavioral.research import recurrence_interaction_domain as domain
from tools.kaggle_parallel_vision import state_lock

SCHEMA = 'goal37_recurrence_interaction_registration_v1'
REQUEST_SCHEMA = 'goal37_recurrence_native_candidates_v1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path).resolve(); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('t_'+uuid.uuid4().hex[:12]+'.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def save(path, state):
    engine.validate(state); path = Path(path)
    if path.exists():
        old = read(path); snapshot = path.parent/'state_snapshots'/('s_'+engine.fingerprint(old)+'.json')
        if not snapshot.exists():
            write(snapshot, old)
        elif read(snapshot) != old:
            raise ValueError('Immutable optimizer snapshot changed')
    write(path, state)


def check_registration(state):
    registration = state['provenance']['registration']
    reg = engine.bound(registration)
    if (reg['schema'] != SCHEMA or reg['context'] != 'source_0'
            or reg.get('held_outcomes_used', False) is not False
            or reg.get('objective_signature_sha256') != state['objective_signature_sha256']):
        raise ValueError('Sealed prospective recurrence interaction registration required')
    for name, digest in reg['source_sha256'].items():
        if engine.sha(ROOT/name) != digest:
            raise ValueError('Registered optimizer/native/scorer source changed: '+name)
    protocol = engine.bound(reg['protocol'])
    task = state['identity']['task']
    fold = next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold'] == 0)
    if (fold['train_signature'] != state['identity']['support_sha256']
            or fold['human_human_margins'] != state['provenance']['original_TRAIN_margins']):
        raise ValueError('Full original ownTRAIN grouping or human-human margins changed')
    anchors = reg['anchors'][task]
    if (anchors['measurement'] != state['provenance']['anchor_measurement']
            or anchors['independent_review'] != state['provenance']['anchor_independent_review']):
        raise ValueError('Registered exact protected cached center changed')
    engine.bound(anchors['measurement']); engine.bound(anchors['independent_review'])
    for row in state['records']:
        if row['status'] != 'pending':
            engine.bound(row['measurement']); engine.bound(row['independent_review'])
    return reg


def initialize(registration, output):
    registration = Path(registration).resolve(); output = Path(output).resolve()
    if output.exists():
        receipt = output/'initialization.json'
        if receipt.exists() and read(receipt)['registration'] == engine.bind(registration):
            result = read(receipt)
            for path in result['state_paths'].values():
                state = read(path); engine.validate(state); check_registration(state)
            return result
        raise FileExistsError('Preserve incomplete or different optimizer initialization')
    from behavioral.research.recurrence_interaction_objective import anchor_measurement
    reg = read(registration)
    if reg['schema'] != SCHEMA or reg.get('context') != 'source_0':
        raise ValueError('Prospective Goal37 recurrence registration required')
    protocol = engine.bound(reg['protocol'])
    # Complete every validation before creating a directory or mutable state.
    prepared = []
    for task in ('3class', '4class'):
        fold = next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold'] == 0)
        anchors = reg['anchors'][task]
        score = anchor_measurement(registration, task)
        identity = dict(task=task, context='source_0', head_sha256=domain.HEADS[task],
            objective_sha256=engine.sha(registration), support_sha256=fold['train_signature'],
            anchor_sha256=domain.anchor_signature(task))
        provenance = dict(registration=engine.bind(registration), protocol=reg['protocol'],
            anchor_measurement=anchors['measurement'], anchor_independent_review=anchors['independent_review'],
            original_TRAIN_margins=fold['human_human_margins'])
        state = engine.new_state(identity, reg['objective_signature_sha256'], provenance)
        check_registration(state)
        prepared.append((task, state, score))
    output.mkdir(parents=True, exist_ok=False)
    paths, states = {}, {}
    for task, state, score in prepared:
        path = output/task/'anchor_measurement.json'; write(path, score)
        state = engine.tell(state, score, engine.bind(path), state['provenance']['anchor_independent_review'],
                            import_anchor=True)
        state_path = output/task/'state.json'; save(state_path, state)
        paths[task] = str(state_path); states[task] = engine.bind(state_path)
    result = dict(schema='goal37_recurrence_optimizer_initialization_v1',
        status='initialized_exact_cached_anchors_no_native_submission', registration=engine.bind(registration),
        states=states, state_paths=paths, imported_native_centers=2, imported_old_history_points=0,
        new_native_jobs=0, held_human_outcomes_read=False, human_fit_accepted=False, goal_complete=False)
    write(output/'initialization.json', result)
    return result


def _task_snapshot(path, state, output):
    task = state['identity']['task']; digest = engine.fingerprint(state)
    snapshot = output.parent/'dispatch_states'/task/('s_'+digest[:20]+'.json')
    history = snapshot.with_name('h_'+digest[:20]+'.json')
    for target, value in ((snapshot, state), (history, dict(schema='goal37_recurrence_native_history_v1',
            identity=state['identity'], identity_sha256=state['identity_sha256'], records=state['records'],
            objective_signature_sha256=state['objective_signature_sha256'],
            ax_state_snapshot_binding=engine.bind(snapshot) if snapshot.exists() else None))):
        if target == history:
            value['ax_state_snapshot_binding'] = engine.bind(snapshot)
        if not target.exists():
            write(target, value)
        elif read(target) != value:
            raise ValueError('Immutable dispatch state/history changed')
    pending = [r for r in state['records'] if r['status'] == 'pending']
    anchors = [r for r in state['records'] if r.get('origin') == 'cached_anchor']
    return dict(context='source_0', identity=state['identity'], identity_sha256=state['identity_sha256'],
        candidates=pending, readonly_center=anchors[0], ax_state_binding=engine.bind(snapshot),
        history_binding=engine.bind(history), progress=engine.progress(state),
        status='pending_actual_native_measurements' if pending else 'scientific_or_operational_stop')


def export_pending(states, output, *, transaction=None, stopped=None):
    output = Path(output).resolve()
    if output.exists():
        existing = read(output)
        if existing['schema'] != REQUEST_SCHEMA:
            raise ValueError('Existing output is not this request schema')
        given = {}
        for path in map(Path, states):
            state = read(path); check_registration(state); engine.validate(state)
            given[state['identity']['task']] = state['identity_sha256']
        if given != {task: item['identity_sha256'] for task, item in existing['tasks'].items()}:
            raise ValueError('Existing request belongs to another task/context/identity')
        # The immutable exported snapshots retain the request even after live
        # states advance. Re-exporting does not make another set of requests.
        for item in existing['tasks'].values():
            engine.bound(item['ax_state_binding']); engine.bound(item['history_binding'])
        return existing
    tasks = {}; registration = None
    with ExitStack() as stack:
        for path in sorted(map(Path, states)):
            stack.enter_context(state_lock(path))
        identities = [read(path) for path in map(Path, states)]
        if len({s['identity']['task'] for s in identities}) != len(identities):
            raise ValueError('One mutable state per task is required')
        if len({engine.fingerprint(s['provenance']['registration']) for s in identities}) != 1:
            raise ValueError('One scientific registration is required per parallel ask transaction')
        for path in map(Path, states):
            state = read(path); check_registration(state); engine.validate(state)
            task = state['identity']['task']
            if task in tasks:
                raise ValueError('Only one fixed ownTRAIN history per task may share a dispatch')
            if registration is None:
                registration = state['provenance']['registration']
            elif registration != state['provenance']['registration']:
                raise ValueError('Different scientific registrations may not share one dispatch')
            tasks[task] = _task_snapshot(path, state, output)
            if stopped and task in stopped:
                tasks[task]['stop_reason'] = stopped[task]
    result = dict(schema=REQUEST_SCHEMA, status='pending_actual_native_measurements' if any(
        t['candidates'] for t in tasks.values()) else 'no_new_proposals_scientific_or_operational_stop',
        tasks=tasks, optimizer='Ax_BoTorch', registration=registration, analysis_registration=registration,
        optimizer_transaction=transaction, new_native_jobs=0, held_human_outcomes_read=False,
        human_fit_accepted=False, goal_complete=False)
    write(output, result); return result


def ask_files(states, output, count=3):
    output = Path(output).resolve()
    if output.exists():
        return export_pending(states, output)
    updates, old, stopped = [], [], {}
    with ExitStack() as stack:
        for path in sorted(map(Path, states)):
            stack.enter_context(state_lock(path))
        identities = [read(path) for path in map(Path, states)]
        if len({s['identity']['task'] for s in identities}) != len(identities):
            raise ValueError('One mutable state per task is required')
        if len({engine.fingerprint(s['provenance']['registration']) for s in identities}) != 1:
            raise ValueError('One scientific registration is required per parallel ask transaction')
        for path in map(Path, states):
            state = read(path); check_registration(state); engine.validate(state)
            old.append(dict(path=str(path.resolve()), binding=engine.bind(path)))
            task = state['identity']['task']
            if any(r['status'] == 'pending' for r in state['records']):
                updates.append((path, state)); continue
            try:
                updated, _ = engine.ask(state, count=count)
            except ValueError as exc:
                # A failed initialization/identity is actionable; a completed
                # finite wave or insufficient actual J is a task-local stop.
                text = str(exc)
                if not text.startswith(('Insufficient full-rank actual J', 'Finite native allowance/stagnation')):
                    raise
                updated = state; stopped[task] = text
            updates.append((path, updated))
        transaction = output.parent/'transactions'/('ask_'+uuid.uuid4().hex[:12]+'.json')
        write(transaction, dict(schema='goal37_recurrence_pending_transaction_v1',
            status='generated_pending_not_submitted', old_state_bindings=old,
            states=[dict(path=str(path.resolve()), state=state) for path, state in updates],
            stopped=stopped, engine_implementation=engine.bind(ROOT/'behavioral/research/recurrence_interaction_ax.py'),
            new_native_jobs=0))
        for path, state in updates:
            save(path, state)
    return export_pending(states, output, transaction=engine.bind(transaction), stopped=stopped)


def recover_transaction(transaction, output):
    value = read(transaction)
    if (value['schema'] != 'goal37_recurrence_pending_transaction_v1'
            or value['engine_implementation'] != engine.bind(ROOT/'behavioral/research/recurrence_interaction_ax.py')):
        raise ValueError('Exact current implementation and pending transaction required')
    originals = {r['path']: r['binding'] for r in value['old_state_bindings']}
    states = []
    with ExitStack() as stack:
        for row in sorted(value['states'], key=lambda r: r['path']):
            stack.enter_context(state_lock(Path(row['path'])))
        for row in value['states']:
            path = Path(row['path']); current = read(path); engine.validate(row['state'])
            if current != row['state'] and engine.bind(path) != originals[row['path']]:
                raise ValueError('Live state advanced beyond this recoverable transaction')
            check_registration(row['state'])
        for row in value['states']:
            path = Path(row['path'])
            if read(path) != row['state']:
                save(path, row['state'])
            states.append(path)
    return export_pending(states, output, transaction=engine.bind(transaction), stopped=value['stopped'])


def _measurement_inputs(paths):
    result = []
    for path in map(Path, paths):
        value = read(path)
        if value.get('schema') == 'goal37_recurrence_actual_measurements_v1':
            if value.get('status') != 'verified' or value.get('held_human_outcomes_read') is not False:
                raise ValueError('Independently verified ownTRAIN measurement handoff required')
            result.extend(value['measurements'])
        else:
            raise ValueError('Use the independently reviewed measurement aggregate, never raw producer scores')
    return result


def tell_files(state_path, measurements, output=None):
    state_path = Path(state_path).resolve(); rows = _measurement_inputs(measurements)
    with state_lock(state_path):
        state = read(state_path); check_registration(state)
        task = state['identity']['task']; imported = []
        for item in rows:
            score = engine.bound(item['measurement'])
            if score.get('task') != task:
                continue
            state = engine.tell(state, score, item['measurement'], item['independent_review'])
            imported.append(item['measurement'])
        if not imported:
            raise ValueError('The reviewed handoff contains no measurement for this task')
        save(state_path, state)
    result = dict(schema='goal37_recurrence_Ax_tell_receipt_v1', status='reviewed_actual_native_scores_imported',
        task=task, state=engine.bind(state_path), measurements=imported, progress=engine.progress(state),
        R1_SEM=None, new_native_jobs=0, held_human_outcomes_read=False, goal_complete=False)
    if output:
        path = Path(output)
        if path.exists():
            if read(path) != result:
                raise FileExistsError('Preserve the prior tell receipt')
        else:
            write(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('initialize'); p.add_argument('--registration', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('ask'); p.add_argument('--states', '--state', nargs='+', type=Path, required=True); p.add_argument('--count', type=int, default=3); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('export'); p.add_argument('--states', '--state', nargs='+', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('recover'); p.add_argument('--transaction', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('tell'); p.add_argument('--state', type=Path, required=True); p.add_argument('--measurements', nargs='+', type=Path, required=True); p.add_argument('--output', type=Path)
    sub.add_parser('environment')
    args = parser.parse_args(); cpu, wall = time.process_time(), time.monotonic()
    if args.action == 'initialize': result = initialize(args.registration, args.output)
    elif args.action == 'ask': result = ask_files(args.states, args.output, args.count)
    elif args.action == 'export': result = export_pending(args.states, args.output)
    elif args.action == 'recover': result = recover_transaction(args.transaction, args.output)
    elif args.action == 'tell': result = tell_files(args.state, args.measurements, args.output)
    else: result = engine.environment()
    result = dict(result, actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
