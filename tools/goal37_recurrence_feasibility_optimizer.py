"""Finite prospective partial-observation native recurrence optimizer.

No upload, simulation, human-row loading or native submission. Initialization
transfers only the independently reviewed compatible four-point 3D history.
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
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
from behavioral.research import recurrence_feasibility_ax as engine
from behavioral.research import recurrence_interaction_domain as domain
from tools.goal37_recurrence_optimizer import read, write
from tools.kaggle_parallel_vision import state_lock


def checked_registration(path):
    reg = read(path); policy = reg['proposal_policy']
    if (reg['schema'] != 'goal37_recurrence_interaction_registration_v1'
            or reg['context'] != 'source_0' or policy['schema'] != engine.POLICY
            or policy['max_remaining_points_per_task'] != 3 or policy['maximum_continuation_waves'] != 1
            or policy['missing_behavioral_values_imputed'] is not False):
        raise ValueError('Prospective finite nominal-feasibility policy required')
    parent = engine.bound(policy['parent_scientific_registration'])
    if (parent['objective_signature_sha256'] != reg['objective_signature_sha256']
            or any(parent[n] != reg[n] for n in ('protocol', 'confidence_families', 'choice_guards',
                'nonworse_tolerance', 'anchors', 'original_actual_objective'))
            or any(reg['source_sha256'].get(n) != h for n, h in parent['source_sha256'].items())):
        raise ValueError('The original scientific objective/head/folds/guards or frozen source closure changed')
    for name, digest in reg['source_sha256'].items():
        if engine.sha(ROOT/name) != digest:
            raise ValueError('Prospectively registered source changed: '+name)
    for spec in (reg['protocol'], policy['native_data'], policy['independent_wave_review']):
        engine.bound(spec)
    return reg, policy


def check_state(state):
    engine.validate(state)
    reg, policy = checked_registration(state['provenance']['registration']['path'])
    if engine.bind(state['provenance']['registration']['path']) != state['provenance']['registration']:
        raise ValueError('Scientific/search registration changed')
    task = state['identity']['task']
    if (state['provenance']['parent_state'] != policy['parent_states'][task]
            or state['provenance']['native_data'] != policy['native_data']):
        raise ValueError('The inherited terminal history or nominal-control observations changed')
    engine.bound(state['provenance']['parent_state']); engine.bound(policy['native_data'])
    return reg


def save(path, state):
    engine.validate(state); path = Path(path)
    if path.exists():
        old = read(path); snapshot = path.parent/'state_snapshots'/('s_'+engine.fingerprint(old)+'.json')
        if not snapshot.exists(): write(snapshot, old)
        elif read(snapshot) != old: raise ValueError('Immutable history snapshot changed')
    write(path, state)


def initialize(registration, output):
    registration, output = Path(registration).resolve(), Path(output).resolve()
    reg, policy = checked_registration(registration)
    receipt = output/'initialization.json'
    if output.exists():
        if receipt.exists() and read(receipt)['registration'] == engine.bind(registration):
            result = read(receipt)
            for path in result['state_paths'].values(): check_state(read(path))
            return result
        raise FileExistsError('Preserve every incomplete or different initialization')
    data = engine.bound(policy['native_data'])
    if (data['schema'] != 'goal37_recurrence_actual_nominal_controls_v1'
            or data['status'] != 'verified_actual_native_controls'
            or data.get('actual_control_replay_passed') is not True
            or data.get('held_human_outcomes_read') is not False):
        raise ValueError('Independent actual-control data required, never producer-only labels')
    protocol = engine.bound(reg['protocol']); prepared = []
    for task in ('3class', '4class'):
        parent_binding = policy['parent_states'][task]; parent = engine.bound(parent_binding)
        observed = data['tasks'][task]
        if (observed['parent_state'] != parent_binding
                or observed['state_identity_sha256'] != parent['identity_sha256']):
            raise ValueError('Control observations and terminal parent state differ')
        fold = next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold'] == 0)
        identity = dict(parent['identity'], objective_sha256=engine.sha(registration))
        provenance = dict(registration=engine.bind(registration), parent_state=parent_binding,
            parent_scientific_registration=policy['parent_scientific_registration'], native_data=policy['native_data'],
            independent_wave_review=policy['independent_wave_review'], protocol=reg['protocol'],
            original_TRAIN_margins=fold['human_human_margins'])
        state = engine.new_state(identity, reg['objective_signature_sha256'], parent, parent_binding,
                                 observed['rows'], provenance, policy.get('config'))
        prepared.append((task, state))
    output.mkdir(parents=True, exist_ok=False); paths, bindings = {}, {}
    for task, state in prepared:
        path = output/task/'state.json'; save(path, state); paths[task] = str(path); bindings[task] = engine.bind(path)
    result = dict(schema='goal37_recurrence_feasibility_initialization_v1',
        status='compatible_actual_history_imported_no_new_proposal', registration=engine.bind(registration),
        parent_registration=policy['parent_scientific_registration'], native_data=policy['native_data'],
        state_paths=paths, states=bindings, new_native_jobs=0, new_proposals=0, J_imputed=False,
        held_human_outcomes_read=False, goal_complete=False)
    write(receipt, result); return result


def _export_pending_locked(states, output, transaction=None, stopped=None):
    output = Path(output).resolve()
    if output.exists():
        result = read(output)
        expected = {read(p)['identity']['task']: read(p)['identity_sha256'] for p in states}
        if expected != {t: g['identity_sha256'] for t, g in result['tasks'].items()}:
            raise ValueError('An existing request belongs to another fixed history')
        for group in result['tasks'].values():
            engine.bound(group['ax_state_binding']); engine.bound(group['history_binding'])
        return result
    tasks = {}; registration = None
    for path in map(Path, states):
        state = read(path); check_state(state); task = state['identity']['task']
        if task in tasks: raise ValueError('One independent history per task required')
        if registration is None: registration = state['provenance']['registration']
        if registration != state['provenance']['registration']: raise ValueError('Mixed search registrations')
        digest = engine.fingerprint(state); folder = output.parent/'dispatch_states'/task
        snapshot = folder/('s_'+digest[:20]+'.json'); history = folder/('h_'+digest[:20]+'.json')
        value = dict(schema='goal37_recurrence_feasibility_native_history_v1', identity=state['identity'],
            identity_sha256=state['identity_sha256'], records=state['records'],
            objective_signature_sha256=state['objective_signature_sha256'], parent_state=state['provenance']['parent_state'])
        if not snapshot.exists(): write(snapshot, state)
        elif read(snapshot) != state: raise ValueError('Immutable dispatch snapshot changed')
        value['ax_state_snapshot_binding'] = engine.bind(snapshot)
        if not history.exists(): write(history, value)
        elif read(history) != value: raise ValueError('Immutable dispatch history changed')
        center, = [r for r in state['records'] if r.get('parent_origin') == 'cached_anchor']
        tasks[task] = dict(identity=state['identity'], identity_sha256=state['identity_sha256'], context='source_0',
            candidates=[r for r in state['records'] if r['status'] == 'pending'], readonly_center=center,
            ax_state_binding=engine.bind(snapshot), history_binding=engine.bind(history), readiness=engine.readiness(state))
        if stopped and task in stopped: tasks[task]['stop_reason'] = stopped[task]
    result = dict(schema='goal37_recurrence_native_candidates_v1',
        status='pending_actual_native_measurements' if any(g['candidates'] for g in tasks.values()) else 'no_new_proposals',
        optimizer='Ax_ledger_BoTorch_partial_observation_qLogNEI', tasks=tasks, registration=registration,
        analysis_registration=registration, search_policy=engine.POLICY, optimizer_transaction=transaction,
        new_native_jobs=0, held_human_outcomes_read=False, J_imputed=False, goal_complete=False)
    write(output, result); return result


def export_pending(states, output, transaction=None, stopped=None):
    with ExitStack() as stack:
        for path in sorted(map(Path, states)): stack.enter_context(state_lock(path))
        return _export_pending_locked(states, output, transaction, stopped)


def ask_files(states, output, count=3):
    output = Path(output).resolve()
    if output.exists(): return export_pending(states, output)
    updates, originals, stopped = [], [], {}
    with ExitStack() as stack:
        for path in sorted(map(Path, states)): stack.enter_context(state_lock(path))
        loaded = [read(p) for p in states]
        if len({s['identity']['task'] for s in loaded}) != len(loaded):
            raise ValueError('Only one mutable optimizer per task may join an acquisition transaction')
        if len({engine.fingerprint(s['provenance']['registration']) for s in loaded}) != 1:
            raise ValueError('One prospective scientific/search registration is required')
        for path in map(Path, states):
            state = read(path); check_state(state); task = state['identity']['task']
            originals.append(dict(path=str(path.resolve()), binding=engine.bind(path)))
            if any(r['status'] == 'pending' for r in state['records']):
                updates.append((path, state)); continue
            if not engine.readiness(state)['ready']:
                stopped[task] = 'insufficient_actual_J_or_no_feasible_observed_anchor'
                updates.append((path, state)); continue
            if any(r['origin'] != 'inherited_compatible_native' for r in state['records']):
                stopped[task] = 'finite_remaining_batch_already_measured'
                updates.append((path, state)); continue
            directory = output.parent/'acquisition'/task
            updated, _ = engine.ask(state, count, directory); updates.append((path, updated))
        journal = output.parent/'transactions'/('ask_'+uuid.uuid4().hex[:12]+'.json')
        write(journal, dict(schema='goal37_feasibility_pending_transaction_v1', old_state_bindings=originals,
            states=[dict(path=str(p.resolve()), state=s) for p, s in updates], stopped=stopped,
            implementation=engine.bind(ROOT/'behavioral/research/recurrence_feasibility_ax.py'), new_native_jobs=0))
        for path, state in updates: save(path, state)
    return export_pending(states, output, engine.bind(journal), stopped)


def recover(transaction, output):
    value = read(transaction)
    if (value['schema'] != 'goal37_feasibility_pending_transaction_v1'
            or value['implementation'] != engine.bind(ROOT/'behavioral/research/recurrence_feasibility_ax.py')):
        raise ValueError('Exact preserved proposal transaction and implementation required')
    old = {r['path']: r['binding'] for r in value['old_state_bindings']}; paths = []
    with ExitStack() as stack:
        for row in sorted(value['states'], key=lambda r: r['path']): stack.enter_context(state_lock(Path(row['path'])))
        for row in value['states']:
            check_state(row['state']); path = Path(row['path'])
            if read(path) != row['state'] and engine.bind(path) != old[row['path']]:
                raise ValueError('State advanced beyond the recoverable pending transaction')
        for row in value['states']:
            path = Path(row['path'])
            if read(path) != row['state']: save(path, row['state'])
            paths.append(path)
    return export_pending(paths, output, engine.bind(transaction), value['stopped'])


def tell_files(state_path, measurements, output=None):
    state_path = Path(state_path); handoff = read(measurements)
    if handoff.get('status') != 'verified' or handoff.get('held_human_outcomes_read') is not False:
        raise ValueError('Independent actual measurement handoff required')
    with state_lock(state_path):
        state = read(state_path); check_state(state); imported = []
        for item in handoff['measurements']:
            score = engine.bound(item['measurement'])
            if score['task'] != state['identity']['task']: continue
            native = item.get('nominal_observation')
            if native is None: raise ValueError('Every actual outcome requires independently replayed nominal controls')
            state = engine.tell(state, score, item['measurement'], item['independent_review'], native)
            imported.append(item['measurement'])
        if not imported: raise ValueError('No reviewed outcome for this independent task')
        save(state_path, state)
    result = dict(schema='goal37_feasibility_actual_tell_v1', status='actual_measurements_imported',
        task=state['identity']['task'], state=engine.bind(state_path), measurements=imported,
        readiness=engine.readiness(state), J_imputed=False, new_native_jobs=0, goal_complete=False)
    if output:
        path = Path(output)
        if path.exists() and read(path) != result: raise FileExistsError('Preserve prior tell receipts')
        if not path.exists(): write(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('initialize'); p.add_argument('--registration', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('ask'); p.add_argument('--states', '--state', nargs='+', type=Path, required=True); p.add_argument('--count', type=int, default=3); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('export'); p.add_argument('--states', '--state', nargs='+', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('recover'); p.add_argument('--transaction', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('tell'); p.add_argument('--state', type=Path, required=True); p.add_argument('--measurements', type=Path, required=True); p.add_argument('--output', type=Path)
    args = parser.parse_args(); cpu, tick = time.process_time(), time.monotonic()
    try:
        if args.action == 'initialize': result = initialize(args.registration, args.output)
        elif args.action == 'ask': result = ask_files(args.states, args.output, args.count)
        elif args.action == 'export': result = export_pending(args.states, args.output)
        elif args.action == 'recover': result = recover(args.transaction, args.output)
        else: result = tell_files(args.state, args.measurements, args.output)
    except Exception as exc:
        print(json.dumps(dict(status='preserved_failure_no_new_native_submission', error=type(exc).__name__+': '+str(exc),
            actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)), flush=True)
        raise
    print(json.dumps(dict(result, actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick), allow_nan=False))


if __name__ == '__main__': main()
