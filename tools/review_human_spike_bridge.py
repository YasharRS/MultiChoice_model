"""Independent TRAIN reconstruction and optional subsequent held-choice review.

Recompute weighted normal equations and inner predictions without importing
the producer's fit, target, split, selection or scoring functions. No fitting.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.pilot.observation import balanced_weights
from behavioral.research.pooled_protocol import read_rows, training_signature
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel
from bridge.frozen_case_data import load_case
from tools.kaggle_parallel_vision import write_json


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def target(rows, samples, k):
    good = [r for r in rows if r['valid_choice']]
    counts = np.zeros((len(samples), k))
    lookup = {(s['source_id'], float(s['noise_level'])): i for i, s in enumerate(samples)}
    for row, w in zip(good, balanced_weights(good, True)):
        counts[lookup[row['source_id'], float(row['noise_level'])], row['choice_vision']] += w
    return counts


def assignment(rows, grouping, k):
    def ranked(s):
        return hashlib.sha256(('human-spike-bridge|seed0|' + grouping + '|' + s).encode()).digest()
    if grouping == 'subject':
        return {s: i % 3 for i, s in enumerate(sorted({r['subject_id'] for r in rows}, key=ranked))}
    classes = {r['source_id']: r['true_label_vision'] for r in rows}
    answer = {}
    for label in range(k):
        members = sorted((s for s in classes if classes[s] == label), key=ranked)
        answer.update({s: i % 3 for i, s in enumerate(members)})
    return answer


def probabilities(e, lengths):
    totals = np.sum(e * np.asarray(lengths)[None, :, None], axis=1)
    p = np.zeros((len(totals), totals.shape[1] + 2))
    for i, row in enumerate(totals):
        if row.sum() <= 0:
            p[i, -1] = 1
        elif np.sum(row == row.max()) > 1:
            p[i, -2] = 1
        else:
            p[i, :-2] = row / row.sum()
    return p


def metrics(counts, p, samples):
    mass = counts.sum(axis=1)
    k = counts.shape[1]
    labels = np.array([s['label'] for s in samples])
    levels = np.array([s['noise_level'] for s in samples])
    groups = sorted({(float(levels[i]), int(labels[i])) for i in np.flatnonzero(mass > 0)})
    result, acc, human, model = [], [], [], []
    for n, c in groups:
        ids = (mass > 0) & (levels == n) & (labels == c)
        h = np.pad(counts[ids].sum(axis=0) / mass[ids].sum(), (0, 2))
        m = np.sum(p[ids] * mass[ids, None], axis=0) / mass[ids].sum()
        mid = .5 * (h+m)
        value = 0.
        for v in (h, m):
            good = v > 0
            value += .5 * np.sum(v[good] * np.log(v[good]/mid[good])) / np.log(2)
        result.append(value); acc.append(abs(h[c]-m[c])); human.append(h.tolist()); model.append(m.tolist())
    winners = np.argmax(p, axis=1)
    recall = [float(np.average(winners[(labels == c) & (mass > 0)] == c,
        weights=mass[(labels == c) & (mass > 0)])) for c in range(k)]
    return dict(choice_jsd=float(np.mean(result)), accuracy_mae=float(np.mean(acc)),
        argmax_balanced_accuracy=float(np.mean(recall)), recall=recall, groups=[list(g) for g in groups],
        human_matrix=human, model_matrix=model)


def average(values):
    return {key: float(np.mean([v[key] for v in values])) for key in ('choice_jsd', 'accuracy_mae', 'argmax_balanced_accuracy')} | {
        'recall': np.mean([v['recall'] for v in values], axis=0).tolist()}


def normal_equations(phi, counts, prior, weights, alpha):
    mass = counts.sum(axis=1)
    ids = np.flatnonzero(mass > 0)
    x = phi[ids].reshape(-1, phi.shape[2])
    w = np.repeat(mass[ids]/mass.sum()/phi.shape[1], phi.shape[1])
    y = np.repeat(counts[ids]/mass[ids, None], phi.shape[1], axis=0)
    g = np.einsum('n,ni,nj->ij', w, x, x, optimize=True)
    rhs = np.einsum('n,ni,nk->ik', w, x, y, optimize=True) + alpha*prior
    residual = np.linalg.norm((g+alpha*np.eye(len(g)))@weights-rhs)/max(np.linalg.norm(rhs), 1e-15)
    if residual > 1e-8:
        raise ValueError('Independent normal-equation residual failed')
    return float(residual)


def mse(phi, counts, weights):
    m = counts.sum(axis=1)
    selected = m > 0
    errors = np.sum((phi[selected] @ weights - (counts[selected]/m[selected, None])[:, None, :])**2, axis=2).mean(axis=1)
    return float(np.sum(errors*m[selected])/m[selected].sum())


def inspect_features(features):
    model = CumulativeKernelEvidenceModel.load(features['fixed_visual_mapping']['path'])
    data = load_case(features['spike_cache_proof']['path'], 'trained', 'test_noisy', model.representation)
    phi = np.load(features['phi']['path'], mmap_mode='r', allow_pickle=False)
    chosen = []
    for c in range(len(model.classes)):
        ids = [i for i, s in enumerate(features['samples']) if s['label'] == c]
        chosen += sorted(ids, key=lambda i: hashlib.sha256(str(i).encode()).digest())[:4]
    x = data['matrices']['times'][(np.array(chosen)[:, None]*30+np.arange(30)).ravel()].toarray()
    x = x.reshape(len(chosen), 30, -1)
    omega = np.random.default_rng(model.seed).standard_normal((len(model.inverse_rms), model.weights.shape[0]//2))
    projected = np.cumsum(x @ (omega*model.inverse_rms[:, None]), axis=1)
    angle = projected*np.sqrt(2*model.gamma)
    expected = np.concatenate([np.cos(angle)-1., np.sin(angle)], axis=2)/np.sqrt(omega.shape[1])
    np.testing.assert_allclose(phi[chosen], expected, rtol=1e-10, atol=1e-10)
    # The full frozen baseline is also already embedded in the current capsule.
    cap = Path(features['fixed_basis_manifest']['path']).parent
    m = read(cap/'manifest.json')
    source = cap/m['cases']['causal-kernel']['splits']['test_noisy']['relative_path']
    with np.load(source, allow_pickle=False) as z:
        np.testing.assert_allclose(np.maximum(phi@model.weights, 0.), z['evidence'], rtol=1e-10, atol=1e-10)
    return dict(source_spike_paths_replayed=len(chosen), temporal_bins=30, full_visual_evidence_replayed=len(phi))


def train_review(prepared, fitted, output):
    start = time.monotonic()
    prepared, fitted, output = Path(prepared).resolve(), Path(fitted).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each independent review')
    output.mkdir(parents=True)
    prep, protocol = read(prepared), read(read(prepared)['protocol']['path'])
    if prep['protocol'] != binding(prep['protocol']['path']):
        raise ValueError('Original protocol changed')
    humans = read_rows(protocol['dataset']['trials_path'])
    tasks, normal_residuals = {}, []
    for task, item in prep['tasks'].items():
        plan = read(item['worker_plan']['path'])
        if item['worker_plan'] != binding(item['worker_plan']['path']):
            raise ValueError('Task source plan changed')
        f = plan['features']; k = len(f['classes'])
        for key in ('phi', 'clean_phi', 'prior', 'visual_probabilities', 'spike_cache_proof', 'fixed_visual_mapping'):
            if f[key] != binding(f[key]['path']):
                raise ValueError('Feature/prior/source binding changed: '+key)
        feature_check = inspect_features(f)
        phi = np.load(f['phi']['path'], mmap_mode='r', allow_pickle=False)
        clean = np.load(f['clean_phi']['path'], mmap_mode='r', allow_pickle=False)
        x = phi[:, np.array([5, 10, 15, 20, 25, 30])-1]
        prior = np.load(f['prior']['path'], allow_pickle=False)
        old = probabilities(np.maximum(phi@prior, 0.), f['lengths_s'])
        np.testing.assert_allclose(old, np.load(f['visual_probabilities']['path']), rtol=0, atol=1e-12)
        value = read(fitted/task/'result.json')
        assert value['status'] == 'TRAIN_heads_locked' and len(value['contexts']) == 10
        rows = [r for r in humans if r['task'] == task]
        contexts = []
        for ctx in value['contexts']:
            cp = next(v for v in plan['contexts'] if v['name'] == ctx['name'])
            outer = next(v for v in protocol['tasks'][task]['folds'][ctx['grouping']] if v['fold'] == ctx['fold'])
            field = 'source_id' if ctx['grouping'] == 'source' else 'subject_id'
            tr = [r for r in rows if r[field] in set(outer['train_ids'])]
            assert training_signature(tr) == ctx['train_signature'] == outer['train_signature']
            assert not set(outer['train_ids']) & set(outer['validation_ids'])
            for key in ('model', 'evidence'):
                assert ctx[key] == binding(ctx[key]['path'])
            with np.load(ctx['model']['path'], allow_pickle=False) as z:
                w, inner = z['weights'], z['inner_weights']
            with np.load(cp['targets']['path'], allow_pickle=False) as z:
                full, cached_tr, cached_va = z['full'], z['inner_train'], z['inner_valid']
            np.testing.assert_allclose(target(tr, f['samples'], k), full, atol=1e-15, rtol=0)
            groups = assignment(tr, ctx['grouping'], k)
            errors, new_scores, old_scores, final_scores = [], [], [], []
            for n in range(3):
                inside = [r for r in tr if groups[r[field]] != n]
                valid = [r for r in tr if groups[r[field]] == n]
                tc, vc = target(inside, f['samples'], k), target(valid, f['samples'], k)
                np.testing.assert_allclose(tc, cached_tr[n], atol=1e-15, rtol=0)
                np.testing.assert_allclose(vc, cached_va[n], atol=1e-15, rtol=0)
                assert training_signature(inside) == cp['inner_partitions'][n]['train_signature']
                assert training_signature(valid) == cp['inner_partitions'][n]['validation_signature']
                row_errors = []
                for j, a in enumerate((.0001, .001, .01)):
                    normal_residuals.append(normal_equations(x, tc, prior, inner[n, j], a))
                    row_errors.append(mse(x, vc, inner[n, j]))
                errors.append(row_errors)
            error_means = np.mean(errors, axis=0)
            alphas = np.array([.0001, .001, .01])
            expected = float(max(alphas[error_means <= error_means.min()+1e-12]))
            assert expected == ctx['alpha']
            np.testing.assert_allclose(error_means, [ctx['inner_mse'][str(a)] for a in alphas], rtol=1e-10, atol=1e-12)
            chosen = list(alphas).index(expected)
            prefix = {str(v): [] for v in (5, 10, 15, 20, 25, 30)}
            for n in range(3):
                vc = cached_va[n]
                e = np.maximum(phi@inner[n, chosen], 0.)
                new_scores.append(metrics(vc, probabilities(e, f['lengths_s']), f['samples']))
                old_scores.append(metrics(vc, old, f['samples']))
                final_scores.append(metrics(vc, probabilities(e[:, -1:], [1.]), f['samples']))
                for length in (5, 10, 15, 20, 25, 30):
                    prefix[str(length)].append(metrics(vc, probabilities(e[:, :length], f['lengths_s'][:length]), f['samples']))
            new, baseline = average(new_scores), average(old_scores)
            for key in ('choice_jsd', 'accuracy_mae', 'argmax_balanced_accuracy', 'recall'):
                np.testing.assert_allclose(new[key], ctx['inner_diagnostic'][key], rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(baseline[key], ctx['visual_inner_diagnostic'][key], rtol=1e-10, atol=1e-12)
            normal_residuals.append(normal_equations(x, full, prior, w, expected))
            ce = np.maximum(clean@w, 0.); scale = float(np.quantile(ce[ce > 0], .95))
            e = np.maximum(phi@w, 0.); maximum = max(ce.max(), e.max())*40*f['native_gain']/scale*.0001
            np.testing.assert_allclose(scale, ctx['clean_visual_TRAIN_positive_scale95'], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(maximum, ctx['maximum_Poisson_step_probability'], rtol=1e-12, atol=1e-12)
            qualified = bool(new['choice_jsd'] < baseline['choice_jsd']-1e-12
                and new['accuracy_mae'] < baseline['accuracy_mae']-1e-12
                and new['argmax_balanced_accuracy'] > 1/k and min(new['recall']) > 0 and 0 <= maximum <= 1)
            assert qualified == ctx['ownTRAIN_gate_qualified']
            with np.load(ctx['evidence']['path'], allow_pickle=False) as z:
                np.testing.assert_allclose(z['evidence'], e, rtol=0, atol=1e-12)
                np.testing.assert_allclose(z['diagnostic_probabilities'], probabilities(e, f['lengths_s']), rtol=0, atol=1e-12)
            contexts.append(dict(name=ctx['name'], grouping=ctx['grouping'], fold=ctx['fold'], alpha=expected,
                ownTRAIN_gate_qualified=qualified, inner_diagnostic=new, visual_inner_diagnostic=baseline,
                final_bin_inner_diagnostic=average(final_scores), prefix_inner_diagnostic={key: average(v) for key, v in prefix.items()},
                held_outcomes_used=False))
        number = int(sum(c['ownTRAIN_gate_qualified'] for c in contexts if c['grouping'] == 'source'))
        assert number == value['source_contexts_qualified'] and value['ready_for_native_preparation'] == (number >= 3)
        tasks[task] = dict(status='verified', feature_check=feature_check, contexts=contexts,
            source_contexts_qualified=number, ready_for_native_preparation=number >= 3,
            all_original_TRAIN_signatures_verified=True, held_outcomes_used=False)
        print('BRIDGE_REVIEW '+json.dumps(dict(task=task, verified_contexts=10, source_gates=number)), flush=True)
    review = dict(schema='independent_human_spike_bridge_TRAIN_review_v1', status='verified', tasks=tasks,
        prepared=binding(prepared), fitted_ledger=binding(fitted/'outer_ledger.json'),
        contexts_verified=20, normal_equations_verified=len(normal_residuals), maximum_residual=max(normal_residuals),
        held_outcomes_read=False, new_fits=0, new_native_jobs=0, review_wall_seconds=time.monotonic()-start,
        source_sha256=sha(__file__), human_fit_accepted=False, goal_complete=False)
    write_json(output/'TRAIN_verification.json', review)
    return review


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--fitted', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = train_review(args.prepared, args.fitted, args.output)
    print(json.dumps(dict(status=result['status'], held_outcomes_read=False, human_fit_accepted=False)))
