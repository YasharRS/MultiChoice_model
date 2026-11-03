"""Prepare two exact ownTRAIN native-choice emulator workers; no GPU jobs.

All real-model scores still require actual full Wang. This optimizer pilot
does not fit human responses, neurons, connector weights or report observers.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import subprocess
import sys
import time
import traceback
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.native_conditional_critic import ALPHAS, features, weights, fit, predict, score, assignment
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.wang_bo_adaptive_observer_inputs import checked_inputs, context_arms
from tools.review_native_residual_observers import direct_probabilities
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import write_json


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Bound conditional-critic input changed')
    return read(spec['path'])


def source_guard(reg):
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered conditional-critic source changed: '+name)


def child_cpu(process):
    """Actual OS charge includes imports and failed attempts, without estimates."""
    if os.name != 'nt':
        return dict(status='unmeasured_not_zero', method='Windows process handle unavailable')
    try:
        import ctypes
        from ctypes import wintypes
        values = [wintypes.FILETIME() for _ in range(4)]
        call = ctypes.WinDLL('kernel32', use_last_error=True).GetProcessTimes
        call.argtypes = [wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
        call.restype = wintypes.BOOL
        if not call(int(process._handle), *[ctypes.byref(v) for v in values]):
            raise ctypes.WinError(ctypes.get_last_error())
        seconds = lambda v: ((v.dwHighDateTime << 32)+v.dwLowDateTime)/10_000_000.
        kernel, user = map(seconds, values[2:])
        return dict(status='measured', method='WindowsGetProcessTimes', kernel_seconds=kernel,
                    user_seconds=user, process_seconds=kernel+user)
    except (OSError, AttributeError, TypeError) as exc:
        return dict(status='unmeasured_not_zero', error=type(exc).__name__+': '+str(exc))


def prepare(registration, output):
    reg = read(registration)
    source_guard(reg)
    proposal = bound(reg['proposal'])
    proof = bound(reg['envelope_TRAIN_review'])
    if proof['status'] != 'verified' or proof['contexts_verified'] != 20 or proof['held_evaluation_performed']:
        raise ValueError('Independently sealed original ownTRAIN scopes required')
    # Only native outcomes become targets. No raw human table is opened.
    ereg = bound(bound(proof['producer_report'])['registration'])
    adaptive_reg, goal = bound(ereg['adaptive_registration']), bound(proposal['goal'])
    tasks = {}
    for task, name in proposal['pilot_contexts'].items():
        protocol, pilot, samples, initial, adaptive, bank = checked_inputs(adaptive_reg, task, ereg['adaptive_bank']['path'])
        own = next(c for c in proof['contexts'] if c['task'] == task and c['context'] == name)
        ownership = own['TRAIN_proof']
        fold = next(f for f in protocol['tasks'][task]['folds']['source'] if 'source_'+str(f['fold']) == name)
        allowed = set(fold['train_ids'])
        selected = [i for i in pilot if samples[i]['source_id'] in allowed]
        if sorted({samples[i]['source_id'] for i in selected}) != ownership['source_ids']:
            raise ValueError('OwnTRAIN sensory support differs from independently sealed proof')
        arms, owned, view = context_arms(bank, adaptive, task, name, ownership, initial)
        spec = goal['tasks'][task]
        cap = FrozenCaseEvidenceCapsule(Path(spec['capsule_manifest']['path']).parent,
            spec['capsule_manifest']['sha256'], task, spec['identity']['checkpoint_sha256'])
        if cap.samples['test_noisy'] != samples:
            raise ValueError('Exact frozen sensory order differs')
        raw, k = cap.arrays['causal-kernel']['test_noisy'], int(task[0])
        scale = cap.cases['causal-kernel']['positive_scale95']
        q, rate, parameter, source, point, label, noise, sample_indices = [], [], [], [], [], [], [], []
        endpoints, physical = {}, set()
        for arm, info in arms.items():
            if not info['eligible']:
                continue
            endpoint = info['endpoint']
            if bind(endpoint['path']) != endpoint or arm not in initial and arm != owned:
                raise ValueError('Changed endpoint or foreign adaptive point')
            probability, lookup = direct_probabilities(info['rows'], pilot, samples, k)
            setting = info['candidate']
            if setting['window_ms'] != 1000. or setting['mapping_sha256'] != spec['visual_connector']['mapping_sha256']:
                raise ValueError('Different visual mapping or native timing')
            circ = setting['circuit']
            pars = [np.log2(setting['gain']/goal['tasks'][task]['reference_candidate']['gain']),
                    setting['contrast']-1., circ['w_plus']-1.6, circ['inhibition_scale']-1.]
            e = setting['contrast']*raw+(1-setting['contrast'])*raw.mean(axis=-1, keepdims=True)
            hz = e*40*setting['gain']/scale
            if np.any(hz < 0) or np.max(hz)*.0001 > 1:
                raise ValueError('Invalid physical Poisson domain')
            for i in selected:
                for repeat in (0, 1, 2):
                    row = lookup[i, repeat]
                    p = row['physical_native_path']
                    identity = tuple(p[n] for n in ('ref', 'version', 'batch', 'slot', 'seed'))
                    if identity in physical:
                        raise ValueError('Actual native path duplicated across critic points')
                    physical.add(identity)
                q.append(probability[i])
                rate.append(hz[i])
                parameter.append(pars)
                source.append(samples[i]['source_id'])
                point.append(arm)
                label.append(samples[i]['label'])
                noise.append(samples[i]['noise_level'])
                sample_indices.append(i)
            endpoints[arm] = dict(endpoint=endpoint, setting=setting)
        if len(endpoints) < 4 or len(physical) != 3*len(q):
            raise ValueError('Insufficient complete independent native point support')
        path = output/(task+'_inputs.npz')
        np.savez_compressed(path, targets=np.asarray(q), rates=np.asarray(rate), parameters=np.asarray(parameter),
                            source_ids=np.asarray(source), point_ids=np.asarray(point), labels=np.asarray(label),
                            noise=np.asarray(noise), sample_indices=np.asarray(sample_indices))
        tasks[task] = dict(inputs=bind(path), context=name, classes=list(cap.classes), points=endpoints,
                           own_adaptive_view=view, TRAIN_proof=ownership, rows=len(q), actual_native_paths=len(physical),
                           capsule_manifest=spec['capsule_manifest'], static_clean_TRAIN_q95=scale,
                           excluded_native_ineligible=[a for a, v in arms.items() if not v['eligible']],
                           raw_human_rows_loaded=False, human_outcomes_used_as_fit_targets=False)
    result = dict(schema='prepared_conditional_native_critic_inputs_v29', registration=bind(registration),
                  status='prepared', tasks=tasks, new_native_paths=0, human_outcomes_used_as_fit_targets=False)
    write_json(output/'prepared.json', result)
    return result


def worker(registration, output, task):
    cpu, tick = time.process_time(), time.monotonic()
    reg = read(registration)
    source_guard(reg)
    proposal = bound(reg['proposal'])
    prepared = read(output/'prepared.json')
    if prepared['registration'] != bind(registration):
        raise ValueError('Wrong prepared pilot registration')
    spec = prepared['tasks'][task]
    bound_spec = spec['inputs']
    if bind(bound_spec['path']) != bound_spec:
        raise ValueError('Prepared native inputs changed')
    with np.load(bound_spec['path'], allow_pickle=False) as archive:
        data = {n: archive[n].copy() for n in archive.files}
    n = len(data['targets'])
    folder = output/task
    folder.mkdir(exist_ok=False)
    (folder/'fits').mkdir()
    (folder/'predictions').mkdir()
    fits, cache, outer, metrics = [], {}, [], {}
    result = dict(schema='conditional_native_critic_task_v29', status='running', task=task,
                  context=spec['context'], inputs=bound_spec, registration=bind(registration),
                  prepared_manifest=bind(output/'prepared.json'), fits=fits, outer_validation=outer,
                  new_native_paths=0, held_human_evaluation_performed=False, human_fit_accepted=False, goal_complete=False)
    designs = {model: features(data['rates'], data['parameters'], model) for model in ('temperature', 'conditional')}
    def progress(**values):
        write_json(folder/'progress.json', dict(task=task, elapsed_seconds=time.monotonic()-tick, **values))
    def fit_once(model, alpha, train):
        key = model, alpha, tuple(map(int, train))
        if key in cache:
            return cache[key]
        number = len(fits)
        progress(phase='native_choice_surrogate_fit', kind=model, alpha=alpha, fit=number, rows=len(train))
        write_json(folder/'fits'/f'{number:04d}_started.json', dict(kind=model, alpha=alpha, train_indices=train.tolist()))
        w = weights(data['source_ids'], data['labels'], data['point_ids'], train)
        limits = proposal['operational_limits']
        def callback(record):
            write_json(folder/'fits'/f'{number:04d}_inflight.json', dict(record, kind=model, alpha=alpha, train_indices=train.tolist()))
            progress(phase='native_choice_surrogate_fit', kind=model, alpha=alpha, fit=number,
                     evaluations=record['evaluations'], loss=record['loss'], valid_convergence=False)
        fitted = fit(designs[model][train], data['targets'][train], w, alpha,
                     attempt_seconds=limits['per_attempt_watchdog_seconds'],
                     maxiter=limits['solver_max_iterations'], progress=callback)
        if model == 'temperature' and fitted['status'] == 'converged':
            fitted['raw_temperature_slope'] = fitted['theta'][0]/fitted['rms'][0]
            if fitted['raw_temperature_slope'] < 0:
                fitted['status'] = 'invalid_negative_temperature'
        fitted.update(id=number, kind=model, train_indices=train.tolist())
        fits.append(fitted)
        cache[key] = number
        write_json(folder/'fits'/f'{number:04d}.json', fitted)
        return number
    def select_fit(model, train, mode):
        groups = assignment(data['source_ids'][train], data['labels'][train], data['point_ids'][train], mode, 2)
        attempts, eligible = [], []
        for alpha in ALPHAS:
            errors = []
            for inner in range(2):
                tr, va = train[groups != inner], train[groups == inner]
                if len(tr) == 0 or len(va) == 0:
                    raise ValueError('Empty nested native training/validation group')
                fit_id = fit_once(model, alpha, tr)
                entry = dict(alpha=alpha, fold=inner, fit_id=fit_id, train_indices=tr.tolist(), validation_indices=va.tolist(), score=None)
                if fits[fit_id]['status'] == 'converged':
                    prediction = predict(fits[fit_id], designs[model][va])
                    entry['score'] = score(data['targets'][va], prediction,
                        weights(data['source_ids'], data['labels'], data['point_ids'], va))
                    errors.append(entry['score']['NLL'])
                attempts.append(entry)
            if len(errors) == 2:
                eligible.append(dict(alpha=alpha, mean_inner_NLL=float(np.mean(errors))))
        if not eligible:
            return dict(status='all_regularizers_invalid', inner=attempts, eligible=[])
        minimum = min(c['mean_inner_NLL'] for c in eligible)
        alpha = max(c['alpha'] for c in eligible if c['mean_inner_NLL'] <= minimum+1e-12)
        fit_id = fit_once(model, alpha, train)
        return dict(status='converged' if fits[fit_id]['status'] == 'converged' else 'outer_refit_invalid',
                    inner=attempts, eligible=eligible, selected_alpha=alpha, fit_id=fit_id)
    with reserve(ROOT.parent/'work/cpu_fit_slots', timeout=60):
        for mode in ('source', 'point'):
            count = 5 if mode == 'source' else len(set(data['point_ids']))
            groups = assignment(data['source_ids'], data['labels'], data['point_ids'], mode, count)
            predictions = {model: np.full_like(data['targets'], np.nan) for model in designs}
            for group in range(count):
                train, held = np.flatnonzero(groups != group), np.flatnonzero(groups == group)
                entry = dict(mode=mode, fold=group, train_indices=train.tolist(), held_indices=held.tolist(), models={})
                for model in designs:
                    selected = select_fit(model, train, mode)
                    entry['models'][model] = selected
                    if selected['status'] == 'converged':
                        prediction = predict(fits[selected['fit_id']], designs[model][held])
                        selected['held_score'] = score(data['targets'][held], prediction,
                            weights(data['source_ids'], data['labels'], data['point_ids'], held))
                        predictions[model][held] = prediction
                        path = folder/'predictions'/f'{mode}_{group}_{model}.npz'
                        np.savez_compressed(path, indices=held, prediction=prediction)
                        selected['held_prediction'] = bind(path)
                outer.append(entry)
                write_json(folder/'partial.json', result)
                progress(phase='native_group_validation', mode=mode, folds_complete=group+1, folds_total=count, fits=len(fits))
                print(json.dumps(dict(task=task, mode=mode, fold=group, actual_unique_fits=len(fits))), flush=True)
            metrics[mode] = {}
            for model, prediction in predictions.items():
                if not np.isfinite(prediction).all():
                    metrics[mode][model] = dict(status='incomplete_invalid_native_validation', NLL=None, Brier=None)
                    continue
                metrics[mode][model] = dict(status='complete', **score(data['targets'], prediction,
                    weights(data['source_ids'], data['labels'], data['point_ids'], np.arange(n))))
        valid = all(metrics[mode][model]['status'] == 'complete' for mode in metrics for model in designs)
        qualifications = {}
        if valid:
            for mode in metrics:
                b, c = metrics[mode]['temperature'], metrics[mode]['conditional']
                gain = (b['NLL']-c['NLL'])/b['NLL'] if b['NLL'] > 0 else None
                qualifications[mode] = dict(NLL_relative_improvement=gain, Brier_difference=c['Brier']-b['Brier'],
                    passed=bool(gain is not None and gain >= .05 and c['Brier'] <= b['Brier']+1e-12))
        qualified = valid and all(v['passed'] for v in qualifications.values())
        final = {}
        if qualified:
            for model in designs:
                final[model] = select_fit(model, np.arange(n), 'source')
            qualified = all(v['status'] == 'converged' for v in final.values())
        result.update(status='producer_qualified_review_pending' if qualified else 'producer_negative_review_pending' if valid else 'producer_invalid_review_pending',
                      validation_metrics=metrics, qualification=qualifications, producer_qualified=qualified,
                      final_models=final, actual_unique_fits=len(fits), fit_process_seconds=sum(f['process_seconds'] for f in fits),
                      process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
                      new_human_fits=0, parameters_or_weights_in_neural_model_changed=False)
        write_json(folder/'result.json', result)
        progress(phase='native_surrogate_terminal_independent_review_pending', status=result['status'], fits=len(fits), producer_qualified=qualified)
    return result


def run(registration, output):
    cpu, tick = time.process_time(), time.monotonic()
    if output.exists():
        raise FileExistsError('Preserve every surrogate attempt; do not duplicate an existing controller')
    output.mkdir()
    reg = read(registration)
    source_guard(reg)
    prepared = prepare(registration, output)
    ledger = dict(schema='conditional_native_critic_pilot_ledger_v29', status='workers_starting',
                  controller_pid=os.getpid(), registration=bind(registration), prepared=bind(output/'prepared.json'),
                  attempts=[], started_at=datetime.now(timezone.utc).isoformat(), new_native_paths=0,
                  held_human_evaluation_performed=False, human_fit_accepted=False, goal_complete=False)
    write_json(output/'outer_ledger.json', ledger)
    def child(task):
        log = output/(task+'.log')
        with log.open('wb') as stream:
            process = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', '-m', 'tools.run_native_conditional_critic',
                '--registration', str(registration), '--output', str(output), '--worker', task],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            returncode = process.wait()
            charge = child_cpu(process)
        path = output/task/'result.json'
        return dict(task=task, pid=process.pid, returncode=returncode, log=bind(log),
                    actual_OS_process_charge=charge, result=bind(path) if path.exists() else None)
    with ThreadPoolExecutor(max_workers=2) as executor:
        for attempt in executor.map(child, ('3class', '4class')):
            ledger['attempts'].append(attempt)
            write_json(output/'outer_ledger.json', ledger)
    ledger.update(status='workers_terminal_review_pending' if all(a['returncode'] == 0 and a['result'] for a in ledger['attempts']) else 'workers_terminal_invalid_preserved',
                  process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_json(output/'outer_ledger.json', ledger)
    return ledger


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--registration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--worker', choices=('3class', '4class'))
    a = p.parse_args()
    registration, output = a.registration.resolve(), a.output.resolve()
    try:
        value = worker(registration, output, a.worker) if a.worker else run(registration, output)
    except Exception:
        if output.exists():
            (output/((a.worker or 'controller')+'_failure.txt')).write_text(traceback.format_exc(), encoding='utf-8')
        raise
    print(json.dumps(dict(status=value['status'], human_fit_accepted=False, goal_complete=False)))
    if value['status'] == 'workers_terminal_invalid_preserved':
        raise SystemExit(1)
