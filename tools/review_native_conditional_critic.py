"""Independent native-only emulator review; no producer math or optimizer.

Replay source ownership, real paths, scalar feature construction, RMS/loss/
gradient, nested selection and every held-native prediction. Human outcomes
are never validation targets and no new neural-model fit is accepted here.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import argparse
import hashlib
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import logsumexp
from behavioral.pilot.common import read, sha
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.wang_bo_adaptive_observer_inputs import checked_inputs, context_arms
from tools.check_native_precision_metrics import frequencies


def bind(p):
    return dict(path=str(Path(p).resolve()), sha256=sha(p))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Independent critic input changed')
    return read(spec['path'])


def need(value, message):
    if not value:
        raise ValueError(message)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def row_weights(data, ids):
    groups = {(str(data['point_ids'][i]), int(data['labels'][i])) for i in ids}
    sources = {g: {str(data['source_ids'][i]) for i in ids
                   if (str(data['point_ids'][i]), int(data['labels'][i])) == g} for g in groups}
    counts = Counter((str(data['point_ids'][i]), int(data['labels'][i]), str(data['source_ids'][i])) for i in ids)
    return np.array([1./(len(groups)*len(sources[str(data['point_ids'][i]), int(data['labels'][i])])
                          *counts[str(data['point_ids'][i]), int(data['labels'][i]), str(data['source_ids'][i])]) for i in ids])


def grouping(data, ids, mode, count):
    field = 'source_ids' if mode == 'source' else 'point_ids'
    lookup = {}
    sets = sorted(set(map(int, data['labels'][ids]))) if mode == 'source' else [None]
    for label in sets:
        names = {str(data[field][i]) for i in ids if label is None or int(data['labels'][i]) == label}
        ordered = sorted(names, key=lambda n: hashlib.sha256(('native-critic-'+mode+'-seed0:'+n).encode()).hexdigest())
        lookup.update({name: n % count for n, name in enumerate(ordered)})
    return np.array([lookup[str(data[field][i])] for i in ids])


def matrices(data):
    rates, parameter = data['rates'], data['parameters']
    n, _, k = rates.shape
    widths = np.diff(np.rint(np.linspace(50., 1050., 31)/.1).astype(int))
    conditional, baseline = np.zeros((n, k+2, 76)), np.zeros((n, k+2, 3))
    for i in range(n):
        logs = np.empty((k, 3))
        full = []
        for j in range(k):
            values = []
            for a, b in ((0, 5), (0, 30), (20, 30)):
                value = float(np.dot(rates[i, a:b, j], widths[a:b])/sum(widths[a:b]))
                values.append(np.log1p(value/40.))
                if a == 0 and b == 30:
                    full.append(value/40.)
            logs[j] = values
        for j in range(k):
            others = np.array([logs[m] for m in range(k) if m != j])
            rival = others.max(axis=0)
            local = list(logs[j])+list(rival)+list(others.mean(axis=0))+list(logs[j]-rival)
            conditional[i, j, :60] = local+[value*par for value in local for par in parameter[i]]
            baseline[i, j, 0] = full[j]
        common = [1.]+list(logs.mean(axis=0))+list(parameter[i])
        conditional[i, k, 60:68] = common
        conditional[i, k+1, 68:76] = common
        baseline[i, k, 1] = 1.
        baseline[i, k+1, 2] = 1.
    return dict(conditional=conditional, temperature=baseline)


def prediction(fitted, design):
    logits = np.einsum('nrd,d->nr', design/np.asarray(fitted['rms']), np.asarray(fitted['theta']))
    return np.exp(logits-logsumexp(logits, axis=1, keepdims=True))


def metrics(target, p, weight):
    need(np.isfinite(p).all() and (p > 0).all(), 'Missing/zero technical predictions')
    close(p.sum(axis=1), 1.)
    return dict(NLL=-float(np.sum(weight*np.sum(target*np.log(p), axis=1))),
                Brier=float(np.sum(weight*np.sum((target-p)**2, axis=1))))


def input_check(registration, prepared, task):
    proposal = bound(registration['proposal'])
    proof = bound(registration['envelope_TRAIN_review'])
    er = bound(bound(proof['producer_report'])['registration'])
    adaptive_reg, goal = bound(er['adaptive_registration']), bound(proposal['goal'])
    protocol, pilot, samples, initial, adaptive, bank = checked_inputs(adaptive_reg, task, er['adaptive_bank']['path'])
    name = proposal['pilot_contexts'][task]
    own = next(c for c in proof['contexts'] if c['task'] == task and c['context'] == name)
    fold = next(f for f in protocol['tasks'][task]['folds']['source'] if 'source_'+str(f['fold']) == name)
    selected = [i for i in pilot if samples[i]['source_id'] in set(fold['train_ids'])]
    need(sorted({samples[i]['source_id'] for i in selected}) == own['TRAIN_proof']['source_ids'], 'Native TRAIN ownership changed')
    arms, owner, view = context_arms(bank, adaptive, task, name, own['TRAIN_proof'], initial)
    item = prepared['tasks'][task]
    need(item['own_adaptive_view'] == view and item['TRAIN_proof'] == own['TRAIN_proof']
         and not item['raw_human_rows_loaded'] and not item['human_outcomes_used_as_fit_targets'], 'Wrong targets or owner')
    need(bind(item['inputs']['path']) == item['inputs'], 'Native input NPZ changed')
    with np.load(item['inputs']['path'], allow_pickle=False) as archive:
        data = {n: archive[n].copy() for n in archive.files}
    capspec = goal['tasks'][task]['capsule_manifest']
    cap = FrozenCaseEvidenceCapsule(Path(capspec['path']).parent, capspec['sha256'], task,
                                   goal['tasks'][task]['identity']['checkpoint_sha256'])
    need(cap.samples['test_noisy'] == samples and item['classes'] == list(cap.classes), 'Frozen stimulus/class order changed')
    raw, k = cap.arrays['causal-kernel']['test_noisy'], int(task[0])
    scale = cap.cases['causal-kernel']['positive_scale95']
    expected_order = []
    physical = set()
    eligible = [a for a, v in arms.items() if v['eligible']]
    need(set(item['points']) == set(eligible), 'Unexpected or missing eligible point')
    for arm in eligible:
        info = arms[arm]
        need(item['points'][arm] == dict(endpoint=info['endpoint'], setting=info['candidate'])
             and bind(info['endpoint']['path']) == info['endpoint'], 'Point input bytes or parameters changed')
        probability, lookup, _ = frequencies(info['rows'], pilot, samples, k, goal['tasks'][task]['readout'])
        setting = info['candidate']
        for i in selected:
            expected_order.append((arm, i))
            at = len(expected_order)-1
            need(data['point_ids'][at] == arm and int(data['sample_indices'][at]) == i
                 and data['source_ids'][at] == samples[i]['source_id'] and int(data['labels'][at]) == samples[i]['label']
                 and float(data['noise'][at]) == samples[i]['noise_level'], 'Native data row alignment changed')
            close(data['targets'][at], probability[i])
            c, gain = setting['contrast'], setting['gain']
            values = raw[i]*c+(1-c)*raw[i].mean(axis=-1, keepdims=True)
            close(data['rates'][at], values*40*gain/scale)
            close(data['parameters'][at], [np.log2(gain/goal['tasks'][task]['reference_candidate']['gain']), c-1,
                  setting['circuit']['w_plus']-1.6, setting['circuit']['inhibition_scale']-1])
            for repeat in (0, 1, 2):
                p = lookup[i, repeat]['physical_native_path']
                key = tuple(p[n] for n in ('ref', 'version', 'batch', 'slot', 'seed'))
                need(key not in physical, 'Physical path duplicated in training')
                physical.add(key)
    need(len(data['targets']) == len(expected_order) == item['rows'] and len(physical) == 3*len(expected_order),
         'Missing native rows or actual repeats')
    return data


def review(registration_path, output):
    cpu, tick = time.process_time(), time.monotonic()
    policy = read(registration_path)
    for name, digest in policy['source_sha256'].items():
        need(sha(ROOT/name) == digest, 'Registered independent review source changed')
    ledger = bound(policy['producer_ledger'])
    execution = bound(ledger['registration'])
    for name, digest in execution['source_sha256'].items():
        need(sha(ROOT/name) == digest, 'Completed producer source changed')
    need(ledger['status'] == 'workers_terminal_review_pending' and len(ledger['attempts']) == 2,
         'Both native-only fit workers must be terminal')
    prepared = bound(ledger['prepared'])
    charge_audit = bound(policy['charge_scope_audit'])
    need(charge_audit['records'][0]['actual_PID_matches_handle'] is False
         and charge_audit['records'][1]['actual_PID_matches_handle'] is True,
         'Windows redirector accounting scope not independently established')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent native-critic review')
    output.mkdir()
    tasks = {}
    for attempt in ledger['attempts']:
        need(attempt['returncode'] == 0 and attempt['result'], 'Failed producer worker cannot be treated as valid')
        saved = bound(attempt['result'])
        task = attempt['task']
        data = input_check(execution, prepared, task)
        design = matrices(data)
        fits = saved['fits']
        folder = Path(attempt['result']['path']).parent
        keys, valid = set(), {}
        for number, fitted in enumerate(fits):
            need(fitted['id'] == number and read(folder/'fits'/f'{number:04d}.json') == fitted, 'Fit record differs')
            ids = np.array(fitted['train_indices'], int)
            need(ids.tolist() == sorted(set(ids.tolist())) and ids.min() >= 0 and ids.max() < len(data['targets']),
                 'Unexpected fit training rows')
            key = fitted['kind'], fitted['alpha'], tuple(ids)
            need(key not in keys, 'Identical training fit duplicated')
            keys.add(key)
            x, q, w = design[fitted['kind']][ids], data['targets'][ids], row_weights(data, ids)
            close(fitted['initial_loss'], np.log(q.shape[1]))
            valid[number] = False
            if 'theta' not in fitted:
                need(fitted['status'] != 'converged', 'Missing valid weights')
                continue
            rms = np.sqrt(np.average(np.sum(x*x, axis=1), weights=w, axis=0)/x.shape[1])
            rms[rms == 0] = 1.
            close(rms, fitted['rms'])
            theta = np.asarray(fitted['theta'])
            scaled = x/rms
            logits = np.einsum('nrd,d->nr', scaled, theta)
            logp = logits-logsumexp(logits, axis=1, keepdims=True)
            alpha = fitted['alpha']
            value = -float(np.dot(w, np.sum(q*logp, axis=1)))+.5*alpha*float(theta@theta)
            residual = (w[:, None]*(np.exp(logp)-q)).reshape(-1)
            gradient = scaled.reshape(-1, scaled.shape[-1]).T@residual+alpha*theta
            norm = float(np.max(np.abs(gradient)))
            close(value, fitted['loss'])
            close(norm, fitted['gradient_inf'])
            accepted = bool(fitted['solver_success'] and np.isfinite(value) and value <= fitted['initial_loss']+1e-12
                            and norm <= 1e-4 and (fitted['kind'] != 'temperature' or theta[0]/rms[0] >= 0))
            need((fitted['status'] == 'converged') == accepted, 'Unchanged convergence guard differs')
            valid[number] = accepted
        def inspect_model(record, model, train, mode):
            inner = grouping(data, train, mode, 2)
            eligible = []
            for alpha in (.001, .01, .1, 1.):
                errors = []
                for fold in (0, 1):
                    tr, va = train[inner != fold], train[inner == fold]
                    matches = [r for r in record['inner'] if r['alpha'] == alpha and r['fold'] == fold]
                    need(len(matches) == 1, 'Inner cell missing/duplicated')
                    cell = matches[0]
                    need(cell['train_indices'] == tr.tolist() and cell['validation_indices'] == va.tolist(), 'Nested source/point split changed')
                    f = fits[cell['fit_id']]
                    need(f['kind'] == model and f['alpha'] == alpha and f['train_indices'] == tr.tolist(), 'Validation outcomes used in training')
                    if valid[cell['fit_id']]:
                        value = metrics(data['targets'][va], prediction(f, design[model][va]), row_weights(data, va))
                        for n in value:
                            close(value[n], cell['score'][n])
                        errors.append(value['NLL'])
                    else:
                        need(cell['score'] is None, 'Invalid fit gained a validation score')
                if len(errors) == 2:
                    eligible.append(dict(alpha=alpha, mean_inner_NLL=float(np.mean(errors))))
            need(len(record['inner']) == 8 and len(eligible) == len(record['eligible']), 'Regularizer eligibility changed')
            for actual, expected in zip(record['eligible'], eligible):
                need(actual['alpha'] == expected['alpha'], 'Alpha set differs')
                close(actual['mean_inner_NLL'], expected['mean_inner_NLL'])
            if not eligible:
                need(record['status'] == 'all_regularizers_invalid', 'Missing eligible regularizer gained a model')
                return None
            minimum = min(r['mean_inner_NLL'] for r in eligible)
            alpha = max(r['alpha'] for r in eligible if r['mean_inner_NLL'] <= minimum+1e-12)
            f = fits[record['fit_id']]
            need(record['selected_alpha'] == alpha and f['alpha'] == alpha and f['kind'] == model
                 and f['train_indices'] == train.tolist(), 'Alpha selection or outer refit changed')
            need((record['status'] == 'converged') == valid[record['fit_id']], 'Outer model validity differs')
            return f if valid[record['fit_id']] else None
        n = len(data['targets'])
        scores = {}
        expected_outer = set()
        for mode in ('source', 'point'):
            count = 5 if mode == 'source' else len(set(data['point_ids']))
            groups = grouping(data, np.arange(n), mode, count)
            aggregate = {kind: np.full_like(data['targets'], np.nan) for kind in design}
            for fold in range(count):
                expected_outer.add((mode, fold))
                matches = [r for r in saved['outer_validation'] if r['mode'] == mode and r['fold'] == fold]
                need(len(matches) == 1, 'Outer validation missing/duplicated')
                record = matches[0]
                train, held = np.flatnonzero(groups != fold), np.flatnonzero(groups == fold)
                need(record['train_indices'] == train.tolist() and record['held_indices'] == held.tolist(), 'Outer native holdout changed')
                for model in design:
                    m = record['models'][model]
                    f = inspect_model(m, model, train, mode)
                    if f is None:
                        need('held_score' not in m, 'Invalid model gained held-native metrics')
                        continue
                    p = prediction(f, design[model][held])
                    spec = m['held_prediction']
                    need(bind(spec['path']) == spec, 'Held-native prediction bytes changed')
                    with np.load(spec['path'], allow_pickle=False) as archive:
                        close(archive['indices'], held)
                        close(archive['prediction'], p)
                    values = metrics(data['targets'][held], p, row_weights(data, held))
                    for metric in values:
                        close(values[metric], m['held_score'][metric])
                    aggregate[model][held] = p
            scores[mode] = {}
            for model, prediction_values in aggregate.items():
                need(np.isfinite(prediction_values).all(), 'Complete qualified validation required')
                scores[mode][model] = metrics(data['targets'], prediction_values, row_weights(data, np.arange(n)))
                need(saved['validation_metrics'][mode][model]['status'] == 'complete', 'Complete metric status differs')
                for name, value in scores[mode][model].items():
                    close(saved['validation_metrics'][mode][model][name], value)
        need(len(saved['outer_validation']) == len(expected_outer), 'Extra outer validation model')
        qualified = True
        for mode, values in scores.items():
            b, c = values['temperature'], values['conditional']
            improvement = (b['NLL']-c['NLL'])/b['NLL']
            qualifies = improvement >= .05 and c['Brier'] <= b['Brier']+1e-12
            need(saved['qualification'][mode]['passed'] == qualifies, 'Qualification threshold changed')
            close(saved['qualification'][mode]['NLL_relative_improvement'], improvement)
            close(saved['qualification'][mode]['Brier_difference'], c['Brier']-b['Brier'])
            qualified = qualified and qualifies
        if qualified:
            need(set(saved['final_models']) == set(design), 'Missing final native-only models')
            for model in design:
                qualified = (inspect_model(saved['final_models'][model], model, np.arange(n), 'source') is not None) and qualified
        need(saved['producer_qualified'] == qualified and not saved['held_human_evaluation_performed']
             and not saved['human_fit_accepted'] and saved['new_human_fits'] == 0
             and not saved['parameters_or_weights_in_neural_model_changed'], 'Native emulator mislabeled a human-model fit')
        tasks[task] = dict(context=saved['context'], status='qualified_native_emulator' if qualified else 'not_qualified',
                           unique_fits_replayed=len(fits), invalid_fits_preserved=sum(not v for v in valid.values()),
                           validation=scores, producer_result=attempt['result'], worker_body_process_seconds=saved['process_seconds'],
                           launcher_charge_is_not_actual_worker=attempt['actual_OS_process_charge'],
                           final_native_only_model_ids={m:v['fit_id'] for m,v in saved['final_models'].items()})
    result = dict(schema='independent_native_conditional_critic_review_v29', status='verified',
                  recorded_at=datetime.now(timezone.utc).isoformat(), registration=bind(registration_path),
                  producer_ledger=policy['producer_ledger'], tasks=tasks, raw_human_rows_loaded=False,
                  human_outcomes_used_as_fit_targets=False, held_human_evaluation_performed=False,
                  new_native_paths=0, human_fit_accepted=False, goal_complete=False,
                  accounting_scope_audit=policy['charge_scope_audit'],
                  accounting_caveat='Producer OS handles are Windows venv redirectors, not numerical workers. Preserve their charges separately; worker body process_time is a positive measured lower bound, with bootstrap CPU unmeasured rather than zero. No valid numerical fit repeated for bookkeeping.',
                  process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
                  limitation='Technical source_0/task emulator pilot, not all20contexts, a new fitted SNN/Wang identity, true-probability CI or human-fit acceptance.')
    (output/'TRAIN_verification.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--registration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    value = review(a.registration, a.output.resolve())
    print(json.dumps(dict(status=value['status'], tasks={k:v['status'] for k,v in value['tasks'].items()}, process_seconds=value['process_seconds'])))
