"""Prepare, then separately fit a registered K3t11 M1/M2 confidence control.

No action registers itself, uploads, simulates neurons or reads human held
outcomes. ``prepare`` reconstructs SHA-bound archived inputs. ``fit --arm``
owns one finite, nonrestartable single-thread worker; root may launch at most
two, with the same registration. ``summarize`` only reads terminal workers.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
from pathlib import Path
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
WORK = ROOT.parent / 'work'
import numpy as np
from behavioral.research import incumbent_strength_observer as observer
from behavioral.research import mean_confidence_transfer as numeric
from behavioral.research.pooled_observation import _mae
from behavioral.research.pooled_protocol import training_signature
from bridge.schedule import construct_schedule
from tools.score_goal33_native_point import prepare as native_inputs, read, bind, bound
from tools.kaggle_parallel_vision import write_json, state_lock
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.review_synaptic_precision_readback import verify_receipt
from tools.cpu_fit_slots import reserve
from tools.summarize_pooled_human_fit import learn_noimage, predict_noimage

PREP_SCHEMA = 'goal34_K3_incumbent_strength_preparation_v1'
FIT_SCHEMA = 'goal34_K3_incumbent_strength_fitting_v1'
REQUIRED_SOURCES = (
    'tools/fit_incumbent_strength_observer.py',
    'behavioral/research/incumbent_strength_observer.py',
    'behavioral/research/mean_confidence_transfer.py',
    'behavioral/research/pooled_observation.py', 'behavioral/research/pooled_protocol.py',
    'behavioral/pilot/observation.py', 'bridge/schedule.py',
    'tools/score_goal33_native_point.py', 'behavioral/research/goal32_native_objective.py',
    'tools/windows_artifact_inventory.py', 'tools/collect_kaggle_wang_results.py',
    'tools/review_synaptic_precision_readback.py', 'tools/cpu_fit_slots.py',
    'tools/summarize_pooled_human_fit.py',
)
EXPECTED_TRAIN = 'c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def policy(registration, schema, output):
    reg = read(registration); output = Path(output).resolve()
    if (reg.get('schema') != schema or reg.get('task') != '3class' or reg.get('context') != 'source_0'
            or output != Path(reg['output']).resolve() or not output.is_relative_to(WORK.resolve())
            or reg.get('held_human_outcomes_read') is not False):
        raise ValueError('Exact prospectively registered local K3/source0 scope required')
    if not set(REQUIRED_SOURCES).issubset(reg['source_sha256']):
        raise ValueError('Input, estimator, optimizer and CPU-slot sources must be registered')
    for name, digest in reg['source_sha256'].items():
        if bind(ROOT / name)['sha256'] != digest: raise ValueError('Registered source changed: ' + name)
    bound(reg['goal'])
    if schema == FIT_SCHEMA:
        if (reg.get('attempt_seconds') != 120. or reg.get('max_nfev') != 2000
                or reg.get('confidence_norm') != 100. or reg.get('inner_folds') != 5
                or reg.get('inner_improvement_fraction') != .001
                or reg.get('max_fit_processes') != 2 or reg.get('threads_per_process') != 1
                or reg.get('require_native_controller_terminal') is not True):
            raise ValueError('Registered equal-effort mean-confidence policy changed')
    return reg


def load_original(reg):
    shared = bound(reg['shared_objective']); parent = bound(reg['parent_measurement'])
    if (reg['parent_measurement'] != shared['families']['3class']['parent_measurement']
            or parent['status'] != 'valid' or parent['context'] != 'source_0'
            or parent['held_human_outcomes_read'] or not parent['native_controls_eligible']):
        raise ValueError('Only the frozen choice-qualified K3t11 parent is eligible')
    data = native_inputs(shared['prior_Ax_objective']['path'], parent['native_bank']['path'],
        parent['reference_bank']['path'], '3class', parent['parameter_key'])
    if (not data['gate']['eligible'] or not all(data['gate']['guards'].values())
            or len(data['train']) != 8400 or len(data['rows']) != 420 or len(data['reference']) != 420
            or training_signature(data['train']) != EXPECTED_TRAIN
            or data['fold']['train_signature'] != EXPECTED_TRAIN):
        raise ValueError('Complete original ownTRAIN masks and all five choice gates required')
    return data, parent


class ArchivedSchedules:
    """One-batch cache, independently bound to actual archived metadata/slots."""
    def __init__(self, bank):
        self.bank = bank; self.manifest = bound(bank['jobs_manifest'])
        self.terminal = bound(bank['terminal_state']); self.root = Path(bank['terminal_state']['path']).parent
        self.inventories = {}; self.artifacts = {}; self.cached_key = None; self.cached = None

    def inventory(self, ref):
        if ref not in self.inventories:
            jobs = [j for j in self.manifest['jobs'] if j['kernel_slug'] == ref]
            if len(jobs) != 1: raise ValueError('Native ref has no unique immutable job')
            job = jobs[0]; saved = self.terminal['jobs'][job['job']]
            proofs = [r for r in self.bank['jobs'] if r['job'] == job['job']]
            if (len(proofs) != 1 or proofs[0]['status'] != 'verified'
                    or saved['status'] != 'COMPLETE' or saved['version_number'] != 1
                    or saved['ref'] != ref): raise ValueError('Verified terminal exact-v1 inventory required')
            spec = proofs[0]['inventory']; bound(spec)
            inv = WindowsArtifactInventory(spec['path'], job, saved, self.root)
            self.inventories[ref] = (job, inv, spec)
        return self.inventories[ref]

    def __call__(self, row):
        path = row['physical_native_path']; ref = path['ref']; number = int(path['batch']); slot = int(path['slot'])
        if (path['version'] != 1 or path['seed'] != 2026110201 or row['native_seed'] != path['seed']
                or row['batch'] != number or row['slot'] != slot):
            raise ValueError('Wrong actual native seed/version/batch/slot')
        job, inv, inventory_spec = self.inventory(ref)
        cache_key = (ref, number)
        if cache_key != self.cached_key:
            prefix = f'human_outputs/batches/batch_{number:04d}/'; meta = inv.json(prefix + 'batch.json')
            rawpath = inv.bound(prefix + 'activity.npz', meta['artifacts']['activity.npz'])
            selected_path = inv.bound(prefix + 'selected_readout.npz', meta['artifacts']['selected_readout.npz'])
            with np.load(rawpath, allow_pickle=False) as raw:
                evidence = raw['input_evidence'].copy(); gain = float(raw['gain_hz']); clock = raw['time_ms'].copy()
            if evidence.shape != (20, 30, 3) or clock.shape != (30000,):
                raise ValueError('Archived input/clock geometry differs')
            # Saved evidence already includes the class head, q95 and contrast.
            # Saved gain is physical. Never divide/transform either one again.
            schedule = construct_schedule(evidence, gain, dt_ms=.1, duration_ms=3000., onset_ms=50., offset_ms=1050.)
            receipt = meta['runtime_argument_receipt']; receipt_path = 'human_outputs/' + receipt['relative_path']
            if bind(inv.get(receipt_path))['sha256'] != receipt['sha256']:
                raise ValueError('Actual input transport receipt changed')
            verify_receipt(inv, receipt_path, [meta['circuit_parameters']] * 20, schedule)
            with np.load(selected_path, allow_pickle=False) as values: selected = {n: values[n].copy() for n in values.files}
            self.cached_key = cache_key; self.cached = meta, schedule, clock, selected
            self.artifacts[str(ref) + ':' + str(number)] = dict(inventory=inventory_spec,
                batch=bind(inv.get(prefix + 'batch.json')), activity=bind(rawpath),
                selected_readout=bind(selected_path), physical_input_receipt=bind(inv.get(receipt_path)),
                raw_evidence_and_physical_gain_reused_without_second_transform=True)
        meta, schedule, clock, selected = self.cached
        if (meta['index'] != number or meta['native_seed'] != path['seed'] or slot not in meta['valid_slots']
                or meta['setting'] != row['setting'] or meta['circuit_parameters'] != row['setting']['circuit']
                or meta['model_sha256'] != row['setting']['mapping_sha256']):
            raise ValueError('Actual archived physical/model/slot identity differs')
        item = meta['items'][slot]
        actual = {name: item[name] for name in ('source_id', 'noise_level', 'label', 'repeat', 'index')}
        actual.update(slot=slot, physical_native_path=dict(ref=job['kernel_slug'], version=1,
            batch=meta['index'], slot=slot, seed=meta['native_seed']))
        if observer.native_key(actual) != observer.native_key(row):
            raise ValueError('Archived batch image/noise/repetition/slot does not match endpoint')
        for name in ('choice', 'tie', 'timeout'):
            if selected[name][slot].item() != row[name]: raise ValueError('Archived locked decision differs')
        if row['choice'] >= 0:
            np.testing.assert_allclose(selected['neural_latency_ms'][slot], 1000. * row['L_s'], rtol=0, atol=1e-8)
            np.testing.assert_allclose(selected['confidence_rate_gap_hz'][slot], row['gap_hz'], rtol=0, atol=1e-8)
            crossing = float(selected['crossing_time_ms'][slot])
        else:
            crossing = None
        return dict(identity=observer.native_key(actual), sensory_hz=schedule[:, slot, :],
                    time_ms=clock, crossing_time_ms=crossing)


def prepare(registration, output):
    output = Path(output).resolve(); reg = policy(registration, PREP_SCHEMA, output)
    intent = output.with_name(output.name + '.prepare_intent.json')
    with state_lock(intent):
        if output.exists() or intent.exists(): raise FileExistsError('Preserve/reconcile existing preparation; never duplicate it')
        write_json(intent, dict(status='preparing', registration=bind(registration), new_fits=0))
        output.mkdir(parents=True)
    cpu, tick = time.process_time(), time.monotonic(); arms = {}; error = None
    try:
        data, parent = load_original(reg)
        for arm, name, bank in (('candidate', 'rows', data['bank']), ('reference', 'reference', data['reference_bank'])):
            rows = data[name]; provider = ArchivedSchedules(bank)
            # Unique-decision rows are validated by build_features itself.
            # Validate omitted paths separately without replaying all inputs twice.
            for row in rows:
                if row['choice'] < 0: provider(row)
            features = observer.build_features(rows, provider)
            _, _, support = observer.prepare(data['train'], rows, features, k=3, norms=dict(data['fold']['norms'], C=100.))
            np.savez_compressed(output / (arm + '_strength.npz'), values=features.values)
            write_json(output / (arm + '_proofs.json'), dict(keys=list(features.keys), proofs=list(features.proofs), artifacts=provider.artifacts))
            write_json(output / (arm + '_native_rows.json'), rows)
            arms[arm] = dict(values=bind(output / (arm + '_strength.npz')), proof=bind(output / (arm + '_proofs.json')),
                native_rows=bind(output / (arm + '_native_rows.json')), support=support,
                validated_archived_batches=len(provider.artifacts))
        splits = observer.source_folds(data['train']); write_json(output / 'source_folds.json', splits)
        result = dict(schema='prepared_goal34_incumbent_strength_v1', status='prepared_no_fits', registration=bind(registration),
            shared_objective=reg['shared_objective'], parent_measurement=reg['parent_measurement'],
            source_sha256=reg['source_sha256'], arms=arms, source_folds=bind(output / 'source_folds.json'),
            original_TRAIN_signature=EXPECTED_TRAIN, human_rows=8400, participants=20, native_paths_per_arm=420,
            original_norms=data['fold']['norms'], original_HH_margins=data['fold']['human_human_margins'],
            conditional_on_frozen_human_TRAIN_head=True, new_neural_paths=0, new_fits=0,
            held_human_outcomes_read=False, human_fit_accepted=False, goal_complete=False)
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
        result = dict(schema='prepared_goal34_incumbent_strength_v1', status='preparation_failed_preserved',
            registration=bind(registration), arms=arms, error=error, new_fits=0, held_human_outcomes_read=False)
    result.update(actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - tick)
    write_json(output / 'preparation.json', result)
    write_json(intent, dict(status=result['status'], result=bind(output / 'preparation.json')))
    if error: raise RuntimeError(error)
    return result


def require_native_terminal(path):
    current = read(path)
    if (current.get('status') != 'Ax_native_results_ready_for_tell'
            or current.get('phase') != 'awaiting_host_Ax_update'
            or any(name.startswith('score-') and child.get('status') != 'terminal'
                   for name, child in current.get('children', {}).items())):
        raise RuntimeError('Native controller/scorers are not terminal; no M2 fitter started')


def load_cache(reg):
    prepared = bound(reg['preparation'])
    if (prepared['status'] != 'prepared_no_fits' or prepared['source_sha256'] != reg['source_sha256']
            or prepared['shared_objective'] != reg['shared_objective']
            or prepared['parent_measurement'] != reg['parent_measurement']):
        raise ValueError('Exact independently reviewable prepared cache required')
    data, _ = load_original(reg); arms = {}
    for arm, name in (('candidate', 'rows'), ('reference', 'reference')):
        spec = prepared['arms'][arm]; rows = bound(spec['native_rows'])
        if rows != data[name]: raise ValueError('Cached native ownTRAIN rows changed')
        proof = bound(spec['proof'])
        if bind(spec['values']['path']) != spec['values']: raise ValueError('Feature cache bytes changed')
        with np.load(spec['values']['path'], allow_pickle=False) as archive: values = archive['values'].copy()
        values.setflags(write=False)
        features = observer.StrengthFeatures(tuple(proof['keys']), values, tuple(proof['proofs']))
        observer.prepare(data['train'], rows, features, k=3, norms=dict(data['fold']['norms'], C=100.))
        arms[arm] = rows, features
    splits = bound(prepared['source_folds'])
    if splits != observer.source_folds(data['train']): raise ValueError('Inner source grouping changed')
    return data, arms, splits


def subset(rows, features, source_ids):
    ids = [i for i, row in enumerate(rows) if row['source_id'] in source_ids]
    values = features.values[ids].copy(); values.setflags(write=False)
    return [rows[i] for i in ids], observer.StrengthFeatures(tuple(features.keys[i] for i in ids), values,
                                                         tuple(features.proofs[i] for i in ids))


def confidence_score(target, native, features, model, family):
    if model.get('status') != 'converged': return dict(status='invalid_model_no_score', fraction=None, raw_C_MAE=None)
    prediction = numeric.means(native, model) if family == 'M1' else observer.means(native, features, model)
    error = _mae(target.means['C'], prediction, 100.)
    if error['missing_model_groups'] or error['observed_groups'] != len(target.groups):
        return dict(status='incomplete_group_support_no_score', fraction=None, raw_C_MAE=None)
    return dict(status='valid', fraction=error['standardized'], raw_C_MAE=error['raw'],
        groups=[list(g) for g in target.groups], human=target.means['C'].tolist(), model=prediction.tolist())


def select(folds, margin=.001):
    if len(folds) != 5 or {r['fold'] for r in folds} != set(range(5)):
        raise ValueError('All five conditional inner folds are required')
    complete = {family: all(r['validation'][family]['status'] == 'valid' for r in folds) for family in ('M1', 'M2')}
    scores = {family: float(np.average([r['validation'][family]['fraction'] for r in folds],
            weights=[r['held_sources'] for r in folds])) if complete[family] else None for family in ('M1', 'M2')}
    winner = None if not complete['M1'] else 'M1'
    if all(complete.values()) and scores['M2'] < scores['M1'] - margin: winner = 'M2'
    return dict(winner=winner, complete_folds=complete, weighted_fraction=scores,
        improvement_margin_fraction=margin, raw_points_equivalent=100. * margin,
        M1_tie_preference=True, original_outer_held_used=False)


def fit_arm(registration, output, arm):
    output = Path(output).resolve(); reg = policy(registration, FIT_SCHEMA, output)
    if arm not in ('candidate', 'reference'): raise ValueError('One matched registered arm per worker')
    require_native_terminal(reg['native_controller'])
    folder = output / arm; intent = output / (arm + '.fit_intent.json')
    with state_lock(intent):
        if folder.exists() or intent.exists(): raise FileExistsError('Reconcile active/terminal arm; never restart unchanged fits')
        output.mkdir(parents=True, exist_ok=True); folder.mkdir()
        write_json(intent, dict(status='running', pid=os.getpid(), registration=bind(registration), arm=arm))
    cpu, tick = time.process_time(), time.monotonic(); folds = []; full = {}; error = None; selection = None
    def progress(value):
        if time.monotonic() - tick > float(reg['operational_worker_seconds']): raise TimeoutError('Registered M2 worker watchdog')
        write_json(folder / 'progress.json', dict(value, pid=os.getpid(), arm=arm,
            wall_seconds=time.monotonic() - tick, process_seconds=time.process_time() - cpu,
            updated_at=datetime.now(timezone.utc).isoformat()))
        print('INCUMBENT_STRENGTH ' + json.dumps(dict(value, arm=arm)), flush=True)
    def models(human, rows, features, destination):
        require_native_terminal(reg['native_controller']); destination.mkdir(parents=True, exist_ok=False)
        target, native, support = observer.prepare(human, rows, features, k=3, norms=dict(data['fold']['norms'], C=100.))
        write_json(destination / 'support.json', support)
        result = {}
        for family in ('M1', 'M2'):
            def report(event):
                progress(dict(event, family=family, model_directory=str(destination)))
                if 'start' in event:
                    # M1 producer callback exposes status/evaluations; all full
                    # optimizer records are persisted immediately on return.
                    write_json(destination / (family + '_attempt_' + str(event['start']) + '_progress.json'), event)
            if family == 'M1':
                model = numeric.fit(target, native, 'M1', attempt_seconds=reg['attempt_seconds'],
                    max_nfev=reg['max_nfev'], progress=report)
            elif result['M1']['status'] != 'converged':
                model = dict(status='blocked_invalid_same_TRAIN_M1', family='M2_past_strength', theta=None, objective=None, attempts=[])
            else:
                model = observer.fit(target, native, features, m1_model=result['M1'], attempt_seconds=reg['attempt_seconds'],
                    max_nfev=reg['max_nfev'], progress=report)
            write_json(destination / (family + '.json'), model)
            for attempt in model['attempts']:
                write_json(destination / (family + '_attempt_' + str(attempt['start']) + '.json'), attempt)
            result[family] = model
            progress(dict(phase='model_terminal', family=family, status=model['status'], model_directory=str(destination)))
        return result
    try:
        data, arms, splits = load_cache(reg); rows, features = arms[arm]
        with reserve(WORK / 'cpu_fit_slots', timeout=120., on_wait=lambda: progress(dict(phase='waiting_cpu_slot'))):
            require_native_terminal(reg['native_controller'])
            for f in range(5):
                train_ids = {s for s, v in splits.items() if v != f}; held_ids = set(splits) - train_ids
                human = [r for r in data['train'] if r['source_id'] in train_ids]
                validation = [r for r in data['train'] if r['source_id'] in held_ids]
                tr, tf = subset(rows, features, train_ids); vr, vf = subset(rows, features, held_ids)
                destination = folder / f'inner_{f}'; fitted = models(human, tr, tf, destination)
                target, native, counts = observer.prepare(validation, vr, vf, k=3, norms=dict(data['fold']['norms'], C=100.))
                scores = {name: confidence_score(target, native, vf, model, name) for name, model in fitted.items()}
                null = learn_noimage(human, 3); null_prediction = predict_noimage(null, [g[0] for g in target.groups])
                null_error = _mae(target.means['C'], null_prediction['means']['C'], 100.)
                write_json(destination / 'noimage_TRAIN.json', null)
                record = dict(fold=f, held_sources=len(held_ids), train_sources=sorted(train_ids), held_source_ids=sorted(held_ids),
                    human_TRAIN_signature=training_signature(human), human_inner_validation_signature=training_signature(validation),
                    validation=scores, validation_support=counts, noimage=dict(raw_C_MAE=null_error['raw'], fraction=null_error['standardized']),
                    models={name: bind(destination / (name + '.json')) for name in fitted})
                folds.append(record); write_json(destination / 'comparison.json', record)
            selection = select(folds, reg['inner_improvement_fraction'])
            write_json(folder / 'inner_selection_locked.json', selection)
            fitted = models(data['train'], rows, features, folder / 'fullTRAIN')
            target, native, _ = observer.prepare(data['train'], rows, features, k=3, norms=dict(data['fold']['norms'], C=100.))
            full = {name: dict(model=bind(folder / 'fullTRAIN' / (name + '.json')),
                score=confidence_score(target, native, features, model, name)) for name, model in fitted.items()}
            write_json(folder / 'fullTRAIN' / 'noimage_TRAIN.json', learn_noimage(data['train'], 3))
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    result = dict(schema='goal34_incumbent_strength_arm_TRAIN_v1', status='attempts_terminal' if error is None else 'incomplete_preserved',
        registration=bind(registration), arm=arm, error=error, folds=folds, inner_selection=selection, fullTRAIN=full,
        actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - tick,
        conditional_on_frozen_human_TRAIN_head=True, all_human_rows_preserved=True,
        all_attempts_preserved=error is None, original_outer_held_used=False, new_neural_paths=0,
        incomplete_attempt_progress_is_not_a_valid_fit=error is not None,
        primary_Ax_objective_changed=False, best_replaced=False, human_fit_accepted=False, goal_complete=False)
    write_json(folder / 'TRAIN_ledger.json', result)
    write_json(intent, dict(status=result['status'], result=bind(folder / 'TRAIN_ledger.json')))
    progress(dict(phase='TRAIN_worker_terminal', status=result['status'], error=error))
    return result


def summarize(registration, output):
    output = Path(output).resolve(); reg = policy(registration, FIT_SCHEMA, output)
    destination = output / 'TRAIN_summary.json'
    with state_lock(destination):
        if destination.exists(): raise FileExistsError('Preserve terminal summary; no repeat selection')
        arms = {}
        for arm in ('candidate', 'reference'):
            path = output / arm / 'TRAIN_ledger.json'; record = read(path); intent = read(output / (arm + '.fit_intent.json'))
            if (record['registration'] != bind(registration) or record['arm'] != arm
                    or record['status'] not in ('attempts_terminal', 'incomplete_preserved')
                    or intent['result'] != bind(path)):
                raise ValueError('Both actual arm workers must be terminal with exact provenance')
            arms[arm] = dict(ledger=bind(path), status=record['status'], selection=record['inner_selection'], fullTRAIN=record['fullTRAIN'])
        result = dict(schema='goal34_incumbent_strength_TRAIN_summary_v1', status='awaiting_independent_TRAIN_review',
            registration=bind(registration), arms=arms, equal_candidate_reference_family_and_effort=True,
            original_HH_margins=bound(reg['preparation'])['original_HH_margins'],
            original_outer_held_used=False, primary_Ax_objective_changed=False,
            best_replaced=False, human_fit_accepted=False, goal_complete=False)
        write_json(destination, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'fit', 'summarize'))
    parser.add_argument('--registration', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=('candidate', 'reference'))
    args = parser.parse_args()
    if args.action == 'prepare': result = prepare(args.registration, args.output)
    elif args.action == 'fit': result = fit_arm(args.registration, args.output, args.arm)
    else: result = summarize(args.registration, args.output)
    print(json.dumps(dict(status=result['status'], new_neural_paths=0)))
