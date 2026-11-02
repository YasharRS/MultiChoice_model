"""Prepare frozen features, fit TRAIN-only bridge heads, then review held choices.

Two fresh single-thread workers, atomic progress and intermediate heads. Raw
human observations never enter any GPU bundle. This CPU study does not run
Wang or fit its human time/confidence reporting layer.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.pooled_protocol import read_rows, training_signature
from behavioral.research.human_spike_bridge import (PREFIXES, LAMBDAS, human_counts, inner_assignment,
    ridge_grid, prediction_mse, choose_alpha, evidence, diagnostic_probabilities, choice_summary, qualify)
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel, project_prefixes, frequencies, anchored_features
from bridge.frozen_case_data import load_case
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.kaggle_parallel_vision import write_json

BASE = ROOT.parent / 'work/pooled_human_fit_20261101'
CURRENT = ROOT.parent / 'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z'
REGISTRATION = ROOT / 'research/HUMAN_GUIDED_BRIDGE_20261102.json'
AUTHORIZATION = ROOT / 'research/LOCAL_FITTING_AUTHORIZATION_20261102.json'


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def checked_registration():
    reg, auth = read(REGISTRATION), read(AUTHORIZATION)
    if (reg['authorization'] != binding(AUTHORIZATION) or not auth['human_TRAIN_supervised_bridge_approved']
            or auth['local_numerical_cap_seconds_per_task'] is not None
            or reg['lambdas'] != list(LAMBDAS) or reg['inner_folds'] != 3):
        raise ValueError('Current explicit learning-scope/local-budget authorization required')
    if reg['protocol'] != binding(BASE / 'protocol_01.json'):
        raise ValueError('Do not change original human protocol')
    return reg


def source_model(task):
    caproot = CURRENT / (task + '_portable/evidence_inputs')
    m = read(caproot / 'manifest.json')
    cap = FrozenCaseEvidenceCapsule(caproot, sha(caproot / 'manifest.json'), task, m['identity']['checkpoint_sha256'])
    model = CumulativeKernelEvidenceModel.load(caproot / 'mapping.npz')
    study = Path(read(caproot / 'training_review.json')['study'])
    proto = read(study / 'protocol.json')
    cache = Path(proto['proofs'][model.representation]['path'])
    if sha(cache) != proto['proofs'][model.representation]['sha256']:
        raise ValueError('Frozen first-spike cache proof changed')
    return cap, model, cache, caproot


def feature_file(path, data, ids, model):
    phi = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64,
        shape=(len(ids), 30, model.weights.shape[0]))
    omega = frequencies(len(model.inverse_rms), model.weights.shape[0] // 2, model.seed)
    for start in range(0, len(ids), 64):
        part = ids[start:start+64]
        projection = project_prefixes(data['matrices']['times'], part, model.inverse_rms, omega, range(1, 31))
        phi[start:start+len(part)] = anchored_features(projection, model.gamma)
    phi.flush()
    return phi


def prepare(output):
    checked_registration()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each feature/target preparation')
    # Float64 frozen features plus modest targets/models and a512MiB reserve.
    required = (540 + 720 + 1122 + 1496) * 30 * 256 * 8 + 64 * 1024**2 + 512 * 1024**2
    if shutil.disk_usage(ROOT.anchor).free < required:
        raise OSError('Insufficient space for complete features/models plus save reserve')
    output.mkdir(parents=True)
    protocol = read(BASE / 'protocol_01.json')
    if sha(protocol['dataset']['trials_path']) != protocol['dataset']['trials_sha256']:
        raise ValueError('Original human data changed')
    all_humans = read_rows(protocol['dataset']['trials_path'])
    manifest = dict(schema='human_spike_bridge_preparation_v1', status='preparing',
        protocol=binding(BASE / 'protocol_01.json'), registration=binding(REGISTRATION), tasks={},
        human_data_uploaded=False, SNN_training=False, Wang_simulated=False, goal_complete=False)
    for task in ('3class', '4class'):
        print('HUMAN_BRIDGE ' + json.dumps(dict(task=task, phase='frozen_spike_feature_preparation')), flush=True)
        folder = output / task
        folder.mkdir()
        cap, model, cache, caproot = source_model(task)
        k = len(model.classes)
        data = load_case(cache, 'trained', 'test_noisy', model.representation)
        samples = [{n: r[n] for n in ('source_id', 'label', 'noise_level')} for r in data['rows']]
        if samples != [{n: r[n] for n in ('source_id', 'label', 'noise_level')} for r in cap.samples['test_noisy']]:
            raise ValueError('Source/noise/class order differs from actual Wang bank')
        phi_path = folder / 'frozen_phi.npy'
        phi = feature_file(phi_path, data, np.arange(len(samples)), model)
        old = evidence(phi, model.weights)
        np.testing.assert_allclose(old, cap.arrays['causal-kernel']['test_noisy'], rtol=1e-10, atol=1e-10)
        del data
        train = load_case(cache, 'trained', 'train_augmented', model.representation)
        clean_ids = np.array([i for i, row in enumerate(train['rows']) if row['noise_level'] == 0.])
        if len(clean_ids) != (1122 if k == 3 else 1496):
            raise ValueError('Full original clean visual TRAIN required for rate scale')
        clean_path = folder / 'clean_visual_TRAIN_phi.npy'
        clean_phi = feature_file(clean_path, train, clean_ids, model)
        old_clean = evidence(clean_phi, model.weights)
        scale = float(np.quantile(old_clean[old_clean > 0], .95))
        np.testing.assert_allclose(scale, model.positive_scale95, rtol=1e-10, atol=1e-10)
        del train, clean_phi, old_clean
        prior_path = folder / 'visual_prior.npy'
        np.save(prior_path, model.weights)
        lengths = np.diff(np.rint(np.linspace(50., 1050., 31) / .1) * .1) / 1000.
        baseline_p = diagnostic_probabilities(old, lengths)
        baseline_path = folder / 'visual_diagnostic.npy'
        np.save(baseline_path, baseline_p)
        del old, phi
        humans = [r for r in all_humans if r['task'] == task]
        if len(humans) != 20 * len(samples):
            raise ValueError('All original20people/observations required')
        contexts, held_paths = [], {}
        for grouping in ('source', 'subject'):
            field = 'source_id' if grouping == 'source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                train_ids, held_ids = set(fold['train_ids']), set(fold['validation_ids'])
                if train_ids & held_ids:
                    raise ValueError('Outer groups overlap')
                rows = [r for r in humans if r[field] in train_ids]
                held = [r for r in humans if r[field] in held_ids]
                if training_signature(rows) != fold['train_signature']:
                    raise ValueError('OwnTRAIN signature differs')
                assignment = inner_assignment(rows, grouping, k)
                inner_train, inner_valid, partitions = [], [], []
                for number in range(3):
                    tr = [r for r in rows if assignment[r[field]] != number]
                    va = [r for r in rows if assignment[r[field]] == number]
                    inner_train.append(human_counts(tr, samples, k))
                    inner_valid.append(human_counts(va, samples, k))
                    partitions.append(dict(fold=number, train_signature=training_signature(tr),
                        validation_signature=training_signature(va), train_rows=len(tr), validation_rows=len(va)))
                name = grouping + '_' + str(fold['fold'])
                target = folder / (name + '_TRAIN.npz')
                np.savez_compressed(target, full=human_counts(rows, samples, k),
                    inner_train=np.stack(inner_train), inner_valid=np.stack(inner_valid))
                held_folder = folder / 'held_for_review_only'
                held_folder.mkdir(exist_ok=True)
                path = held_folder / (name + '.npz')
                np.savez_compressed(path, counts=human_counts(held, samples, k))
                held_paths[name] = dict(**binding(path), human_rows=len(held))
                contexts.append(dict(name=name, grouping=grouping, fold=fold['fold'],
                    train_signature=fold['train_signature'], train_rows=len(rows),
                    targets=binding(target), inner_partitions=partitions))
        features = dict(phi=binding(phi_path), clean_phi=binding(clean_path), prior=binding(prior_path),
            visual_probabilities=binding(baseline_path), samples=samples, classes=list(model.classes),
            lengths_s=lengths.tolist(), native_gain=16. if k == 3 else 8., fixed_basis_manifest=binding(caproot / 'manifest.json'),
            fixed_visual_mapping=binding(caproot / 'mapping.npz'), case_identity=cap.manifest['identity'],
            spike_cache_proof=binding(cache), baseline_scale95=model.positive_scale95,
            original_visual_evidence_reproduced=True, original_clean_scale_reproduced=True)
        # The numerical worker plan does not contain held response targets.
        plan = dict(task=task, features=features, contexts=contexts, registration=binding(REGISTRATION),
            worker_watchdog_seconds=900., source_sha256={n: sha(ROOT/n) for n in (
                'tools/run_human_spike_bridge.py', 'behavioral/research/human_spike_bridge.py')})
        write_json(folder / 'worker_plan.json', plan)
        manifest['tasks'][task] = dict(worker_plan=binding(folder / 'worker_plan.json'), held_targets=held_paths,
            images=len(samples), human_rows=len(humans), fixed_identity=cap.manifest['identity'])
        write_json(output / 'manifest.json', manifest)
    manifest['status'] = 'prepared'
    write_json(output / 'manifest.json', manifest)
    return manifest


def mean_scores(values):
    return {name: float(np.mean([v[name] for v in values])) for name in ('choice_jsd', 'accuracy_mae', 'argmax_balanced_accuracy')} | {
        'recall': np.mean([v['recall'] for v in values], axis=0).tolist()}


def worker(plan_path, output):
    tick = time.monotonic()
    plan, output = read(plan_path), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Never overwrite a bridge fit')
    output.mkdir(parents=True)
    deadline = tick + plan['worker_watchdog_seconds'] - 10
    for name, digest in plan['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Bound bridge implementation changed')
    if binding(REGISTRATION) != plan['registration']:
        raise ValueError('Registered learning plan changed')
    features = plan['features']
    for key in ('phi', 'clean_phi', 'prior', 'visual_probabilities'):
        if binding(features[key]['path']) != features[key]:
            raise ValueError('Frozen feature/prior bytes changed')
    phi = np.load(features['phi']['path'], mmap_mode='r', allow_pickle=False)
    clean = np.load(features['clean_phi']['path'], mmap_mode='r', allow_pickle=False)
    prior = np.load(features['prior']['path'], allow_pickle=False)
    old_p = np.load(features['visual_probabilities']['path'], allow_pickle=False)
    prefix_phi = phi[:, np.array(PREFIXES)-1]
    k = len(features['classes'])
    labels = np.array([s['label'] for s in features['samples']])
    noise = np.array([s['noise_level'] for s in features['samples']])
    result = dict(schema='human_spike_bridge_TRAIN_fit_v1', status='running', task=plan['task'],
        contexts=[], held_outcomes_evaluated=False, SNN_retrained=False, Wang_simulated=False,
        human_fit_accepted=False, goal_complete=False)
    def progress(**extra):
        if time.monotonic() >= deadline:
            raise TimeoutError('Per-attempt watchdog; retain completed heads and all costs')
        entry = dict(task=plan['task'], phase='human_TRAIN_spike_bridge', elapsed_seconds=time.monotonic()-tick,
            remaining_watchdog_seconds=max(0, deadline-time.monotonic()), **extra)
        write_json(output / 'progress.json', entry)
        print('HUMAN_BRIDGE ' + json.dumps(entry), flush=True)
    try:
        for ctx in plan['contexts']:
            progress(context=ctx['name'], contexts_done=len(result['contexts']), phase_detail='grouped_inner_Ridge')
            if binding(ctx['targets']['path']) != ctx['targets']:
                raise ValueError('TRAIN supervision changed')
            with np.load(ctx['targets']['path'], allow_pickle=False) as z:
                full, tr, va = z['full'], z['inner_train'], z['inner_valid']
            errors = {a: [] for a in LAMBDAS}
            inner_weights, scores, old_scores = [], {a: [] for a in LAMBDAS}, []
            for number in range(3):
                fitted = ridge_grid(prefix_phi, tr[number], prior)
                inner_weights.append(np.stack([item['weights'] for item in fitted]))
                old_scores.append(choice_summary(va[number], old_p, labels, noise))
                for item in fitted:
                    a, w = item['alpha'], item['weights']
                    errors[a].append(prediction_mse(prefix_phi, va[number], w))
                    p = diagnostic_probabilities(evidence(phi, w), features['lengths_s'])
                    scores[a].append(choice_summary(va[number], p, labels, noise))
                progress(context=ctx['name'], inner_fold=number, contexts_done=len(result['contexts']))
            inner_mse = {a: float(np.mean(v)) for a, v in errors.items()}
            alpha = choose_alpha(inner_mse)
            fitted = ridge_grid(prefix_phi, full, prior, (alpha,))[0]
            w = fitted['weights']
            clean_e = evidence(clean, w)
            positive = clean_e[clean_e > 0]
            scale = float(np.quantile(positive, .95)) if len(positive) else 0.
            all_e = evidence(phi, w)
            p = diagnostic_probabilities(all_e, features['lengths_s'])
            maximum = float(max(all_e.max(), clean_e.max()) * 40. * features['native_gain'] / scale * .0001) if scale > 0 else None
            new, old = mean_scores(scores[alpha]), mean_scores(old_scores)
            eligible = maximum is not None and qualify(new, old, positive_scale=scale, maximum_step_probability=maximum, k=k)
            model_path = output / (ctx['name'] + '_model.npz')
            np.savez_compressed(model_path, weights=w, inner_weights=np.stack(inner_weights))
            prediction_path = output / (ctx['name'] + '_evidence.npz')
            np.savez_compressed(prediction_path, evidence=all_e, diagnostic_probabilities=p)
            record = dict(name=ctx['name'], grouping=ctx['grouping'], fold=ctx['fold'], train_signature=ctx['train_signature'],
                status='converged', alpha=alpha, inner_mse={str(a): v for a, v in inner_mse.items()},
                inner_diagnostic= new, visual_inner_diagnostic=old, normal_equation_residual=fitted['residual'],
                clean_visual_TRAIN_positive_scale95=scale, maximum_Poisson_step_probability=maximum,
                ownTRAIN_gate_qualified=bool(eligible), model=binding(model_path), evidence=binding(prediction_path),
                feature_plan=binding(plan_path), held_responses_used=False,
                rate_input='Unnormalized positive head output; diagnostic normalization is not a Wang input')
            write_json(output / (ctx['name'] + '_lock.json'), record)
            result['contexts'].append(record)
            write_json(output / 'result.json', result)
        source = [c for c in result['contexts'] if c['grouping'] == 'source']
        result.update(status='TRAIN_heads_locked', source_contexts_qualified=sum(c['ownTRAIN_gate_qualified'] for c in source),
            ready_for_native_preparation=sum(c['ownTRAIN_gate_qualified'] for c in source) >= 3,
            all_contexts_converged=len(result['contexts']) == 10)
    except Exception as exc:
        result.update(status='failed_or_incomplete', error=type(exc).__name__ + ': ' + str(exc), ready_for_native_preparation=False)
    result['worker_wall_seconds'] = time.monotonic()-tick
    write_json(output / 'result.json', result)
    return result


def run(prepared, output):
    checked_registration()
    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    manifest = read(prepared)
    if output.exists() or manifest['status'] != 'prepared':
        raise ValueError('Fresh output and completed immutable preparation required')
    if manifest['registration'] != binding(REGISTRATION):
        raise ValueError('Preparation uses a different registration')
    output.mkdir(parents=True)
    parent = dict(schema='human_spike_bridge_CPU_controller_v1', status='running', pid=os.getpid(),
        started_at=datetime.now(timezone.utc).isoformat(), prepared=binding(prepared),
        registration=binding(REGISTRATION), authorization=binding(AUTHORIZATION), attempts=[],
        raw_human_uploaded=False, new_native_jobs=0, human_fit_accepted=False, goal_complete=False)
    write_json(output / 'controller.json', parent)
    def one(task):
        item = manifest['tasks'][task]['worker_plan']
        if binding(item['path']) != item:
            raise ValueError('Task preparation changed')
        log = output / (task + '.log')
        start = time.monotonic()
        command = [sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()), '--worker-plan', item['path'], '--output', str(output/task)]
        with log.open('w', encoding='utf-8') as stream:
            try:
                code = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=900, check=False).returncode
            except subprocess.TimeoutExpired:
                code = -1
        path = output/task/'result.json'
        value = read(path) if path.exists() else {}
        return dict(task=task, returncode=code, status=value.get('status', 'no_result'),
            process_wall_seconds=time.monotonic()-start, result=binding(path) if path.exists() else None,
            log=binding(log), ready_for_native_preparation=value.get('ready_for_native_preparation', False))
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = list(pool.map(one, ('3class', '4class')))
    ledger = dict(schema='human_spike_bridge_CPU_cost_ledger_v1',
        status='complete' if all(a['returncode'] == 0 and a['status'] == 'TRAIN_heads_locked' for a in attempts) else 'incomplete_or_failed',
        authorization=binding(AUTHORIZATION), prior_actual_ledger=binding(BASE/'background_drive_fit_01/outer_ledger.json'),
        attempts=attempts, additional_process_wall_seconds=sum(a['process_wall_seconds'] for a in attempts),
        local_numerical_cap_seconds_per_task=None, all_prior_costs_retained=True,
        human_fit_accepted=False, goal_complete=False)
    write_json(output / 'outer_ledger.json', ledger)
    parent.update(status=ledger['status'], attempts=attempts, ledger=binding(output/'outer_ledger.json'))
    write_json(output / 'controller.json', parent)
    return ledger


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--worker-plan', type=Path)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.output)
    elif args.worker_plan:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent / 'work/cpu_fit_slots', timeout=30):
            result = worker(args.worker_plan, args.output)
    else:
        result = run(args.prepared, args.output)
    print(json.dumps(dict(status=result['status'], human_fit_accepted=False, goal_complete=False)))
    raise SystemExit(0 if result['status'] in ('prepared', 'complete', 'TRAIN_heads_locked') else 2)
