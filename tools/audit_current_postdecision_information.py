"""TRAIN-only information audit of the current fixed full-R10 Wang traces.

No observation optimizer, candidate selection, held-out scoring, new neural
trial or calibration. The original choices and decision times remain fixed.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from collections import defaultdict
from pathlib import Path
import json
import sys
import time

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha, write
from behavioral.research.current_R10_fit import split
from behavioral.research.current_postdecision_features import measure, DELAYS_MS
from behavioral.research.pooled_observation import make_target, endpoint_valid, FIELDS
from behavioral.research.pooled_protocol import read_rows, fingerprint
from tools.audit_current_confidence_constraints import dominance_constraints
from tools.collect_kaggle_wang_results import Inventory
from tools.fit_current_R10_human import checked_inputs


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Only aligned finite descriptive measurements may be correlated')
    if len(x) < 3 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return None
    return float(spearmanr(x, y).statistic)


def residuals(values, groups):
    values = np.asarray(values, float); result = values.copy()
    for group in set(groups):
        indices = [i for i, value in enumerate(groups) if value == group]
        result[indices] -= values[indices].mean()
    return result


def image_means(train, field):
    groups = defaultdict(list)
    for row in train:
        if endpoint_valid(row, field):
            groups[row['source_id'], float(row['noise_level'])].append(row[FIELDS[field]])
    return {key: float(np.mean(values)) for key, values in groups.items()}


def context(rows, features, train, target, grouping, fold):
    sources = {r['source_id'] for r in train}
    usable = np.array([r['source_id'] in sources for r in rows]) & features['available'].all(1)
    groups = target.groups
    ids = {(float(n), int(c)): i for i, (n, c) in enumerate(groups)}
    original_groups = [(float(r['noise_level']), int(r['label'])) for r in rows]
    ni = np.flatnonzero(usable)
    selected_group = np.array([ids[original_groups[i]] for i in ni], dtype=int)
    group_counts = np.bincount(selected_group, minlength=len(groups))
    human_images = image_means(train, 'C')
    image_indices = defaultdict(list)
    for i in ni:
        image_indices[rows[i]['source_id'], float(rows[i]['noise_level'])].append(i)
    keys = sorted(set(image_indices) & set(human_images))
    image_groups = [original_groups[image_indices[key][0]] for key in keys]
    human_c = [human_images[key] for key in keys]
    results = []
    for d, delay in enumerate(DELAYS_MS):
        values = features['signed_gap_hz'][ni, d]
        means = np.divide(np.bincount(selected_group, weights=values, minlength=len(groups)), group_counts,
                          out=np.full(len(groups), np.nan), where=group_counts > 0)
        support, inverse = np.unique(values, return_inverse=True)
        mass = np.zeros((len(groups), len(support)))
        np.add.at(mass, (selected_group, inverse), 1.)
        mass = np.divide(mass, group_counts[:, None], out=np.zeros_like(mass), where=group_counts[:, None] > 0)
        pairs = dominance_constraints(mass, target.means['C'], groups)
        image_gap = [float(np.mean(features['signed_gap_hz'][image_indices[key], d])) for key in keys]
        present = group_counts > 0
        results.append(dict(delay_ms=delay, same_native_paths=int(usable.sum()), matched_images=len(keys),
            condition_C_spearman=rho(means[present], target.means['C'][present]),
            image_C_spearman=rho(image_gap, human_c),
            within_class_noise_image_C_spearman=rho(residuals(image_gap, image_groups), residuals(human_c, image_groups)),
            signed_gap_by_class_noise=[None if not np.isfinite(v) else float(v) for v in means],
            original_choice_no_longer_leads_fraction=float(features['other_pool_leads'][ni, d].mean()) if len(ni) else None,
            TRAIN_confidence_order_reversals=pairs,
            empirical_monotone_C_MAE_lower_bound=max([p['pair_absolute_error_sum_lower_bound'] for p in pairs]+[0.])/len(groups)))
    image_latency = [float(np.mean([rows[i]['L_s'] for i in image_indices[key]])) for key in keys]
    time_relations = {}
    for endpoint in ('DT', 'RT'):
        observations = image_means(train, endpoint)
        common = [i for i, key in enumerate(keys) if key in observations]
        x = [image_latency[i] for i in common]; y = [observations[keys[i]] for i in common]
        g = [image_groups[i] for i in common]
        time_relations[endpoint] = dict(matched_images=len(common), image_spearman=rho(x, y),
            within_class_noise_image_spearman=rho(residuals(x, g), residuals(y, g)))
    return dict(grouping=grouping, fold=int(fold['fold']), train_signature=fold['train_signature'],
        train_human_rows=len(train), groups=[list(g) for g in groups], human_TRAIN_C=target.means['C'].tolist(),
        missing_native_groups=int(np.count_nonzero(group_counts == 0)), delays=results,
        native_latency_to_human_time=time_relations)


def audit(registration, output):
    registration, output = Path(registration).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Never replace an information audit')
    reg = read(registration)
    if reg['status'] != 'registered_descriptive_only' or reg['delays_ms'] != list(DELAYS_MS):
        raise ValueError('The fixed prospective diagnostic is required')
    for name, spec in reg['inputs'].items():
        if sha(spec['path']) != spec['sha256']:
            raise ValueError('Registered input changed: '+name)
    for name, value in reg['code_sha256'].items():
        if sha(ROOT/name) != value:
            raise ValueError('Registered analysis changed: '+name)
    start = time.monotonic(); deadline = start+reg['data_processing_limit_seconds']
    protocol, bank, states = checked_inputs(reg['inputs']['protocol']['path'], reg['inputs']['bank']['path'])
    native_root = Path(reg['inputs']['bank']['path']).parent.parent
    terminal = native_root/'terminal_deployment_01.json'
    if sha(terminal) != bank['deployment_sha256']:
        raise ValueError('Original exact native versions changed')
    deployment = read(terminal); source_jobs = read(reg['inputs']['native_jobs']['path'])
    if sha(reg['inputs']['native_jobs']['path']) != bank['jobs_manifest_sha256']:
        raise ValueError('Wrong current full-R10 source jobs')
    output.mkdir(parents=True)
    def progress(**fields):
        value = dict(status='data_processing', elapsed_seconds=time.monotonic()-start, **fields)
        write(output/'progress.json', value); print('POSTDECISION_AUDIT '+json.dumps(value), flush=True)
    inventories = {}
    for shard in bank['shards']:
        job = next(j for j in source_jobs['jobs'] if j['kernel_slug'] == shard['ref'])
        path = native_root/'artifact_inventory'/(job['job']+'.json')
        if sha(path) != shard['inventory_sha256']:
            raise ValueError('Bound raw native inventory changed')
        inventories[shard['ref']] = Inventory(path, job, deployment['jobs'][job['job']], native_root)
        progress(phase='verify_existing_published_inputs', ref=shard['ref'])
    people = read_rows(protocol['dataset']['trials_path']); tasks = {}; consumed = []
    for task, state in states.items():
        rows = state['rows']; k = int(task[0]); n = len(rows); seen = np.zeros(n, bool)
        features = dict(rates_hz=np.full((n, len(DELAYS_MS), k), np.nan),
            signed_gap_hz=np.full((n, len(DELAYS_MS)), np.nan), available=np.zeros((n, len(DELAYS_MS)), bool),
            other_pool_leads=np.zeros((n, len(DELAYS_MS)), bool), delays_ms=np.array(DELAYS_MS))
        batches = defaultdict(list)
        for i, row in enumerate(rows):
            physical = row['physical_native_path']
            if physical['version'] != 1 or physical['slot'] != row['slot']:
                raise ValueError('Canonical native version or slot changed')
            batches[physical['ref'], physical['batch']].append(i)
        for number, ((ref, index), indices) in enumerate(sorted(batches.items()), 1):
            if time.monotonic() > deadline:
                raise TimeoutError('Data extraction deadline; no fit or retry')
            inv = inventories[ref]; prefix = f'human_outputs/batches/batch_{index:04d}/'
            meta = inv.json(prefix+'batch.json'); aligned = [rows[i] for i in indices]
            for row in aligned:
                item = meta['items'][row['slot']]
                if (any(item[name] != row[name] for name in ('source_id', 'noise_level', 'label', 'index', 'repeat'))
                        or meta['decision_readout_policy'] != state['entry']['decision_readout']
                        or meta['native_seed'] != row['physical_native_path']['seed']):
                    raise ValueError('Source/noise/label/repetition/clock alignment changed')
            file = inv.bound(prefix+'activity.npz', meta['artifacts']['activity.npz'])
            with np.load(file, allow_pickle=False) as a:
                measured = measure(a['pool_counts'], a['time_ms'], aligned)
            for name in features:
                if name != 'delays_ms':
                    features[name][indices] = measured[name]
            seen[indices] = True
            consumed.append(dict(ref=ref, version=1, batch=index, activity_sha256=meta['artifacts']['activity.npz']['sha256']))
            if number % 20 == 0 or number == len(batches):
                progress(phase='derive_existing_native_scores', task=task, batches=number, total_batches=len(batches))
        if not seen.all():
            raise ValueError('Incomplete original native-path measurement')
        np.savez_compressed(output/(task+'_features.npz'), **features)
        human = [r for r in people if r['task'] == task]
        contexts = []
        for grouping in ('source', 'subject'):
            for fold in protocol['tasks'][task]['folds'][grouping]:
                train, _, _, _ = split(human, rows, fold, grouping)
                target = make_target(train, k, norms=fold['norms'])
                contexts.append(context(rows, features, train, target, grouping, fold))
        tasks[task] = dict(native_paths=n, noisy_images=180*k, original_unique_decisions=int(features['available'][:, 0].sum()),
            available_by_delay=features['available'].sum(0).tolist(), common_native_paths=int(features['available'].all(1).sum()),
            original_native_endpoints=dict(path=state['entry']['endpoint_path'], sha256=state['entry']['endpoint_sha256']),
            feature_cache=binding(output/(task+'_features.npz')), row_order='Exact order of the original bound endpoint JSONL',
            original_human_rows=len(human), TRAIN_contexts=contexts)
        progress(phase='TRAIN_only_descriptive_associations_complete', task=task, contexts=len(contexts))
    result = dict(schema='current_full_R10_postdecision_information_v1', status='descriptive_only_complete',
        registration=binding(registration), tasks=tasks, consumed_native_artifacts=consumed,
        measured_delays_ms=list(DELAYS_MS), new_neural_paths=0, new_GPU_jobs=0, new_fits=0,
        observation_parameters_changed=False, choices_changed=False, held_outcomes_evaluated=False,
        selected_model=False, acceptance_changed=False, raw_human_values_changed=False,
        retained_local_fit_seconds=reg['retained_local_fit_seconds'], data_processing_wall_seconds=time.monotonic()-start,
        caveats=['Post-decision scores measure the originally chosen pool, even if another pool later leads.',
                 'Missing original/late responses are missing, never clipped or filled; delays use a common observed-native subset.',
                 'Descriptive TRAIN associations and finite-sample dominance are not a fitted behavioral model, validation score or information-theoretic bound.',
                 'No confidence interval, significance claim, new bootstrap or calibration is produced.',
                 'A different confidence score cannot repair incorrect choices.'], human_fit_accepted=False, goal_complete=False)
    write(output/'comparison.json', result)
    write(output/'progress.json', dict(status=result['status'], wall_seconds=result['data_processing_wall_seconds'], new_fits=0))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); value = audit(args.registration, args.output)
    print(json.dumps(dict(status=value['status'], paths=sum(t['native_paths'] for t in value['tasks'].values()), new_fits=0)))
