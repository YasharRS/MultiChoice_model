"""Independently check human-TRAIN likelihood heads, including partial tasks.

No optimization or held-out evaluation. The previous feature/target audit is
reused by exact binding; TRAIN targets and partitions are rebuilt again.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.pooled_protocol import read_rows, training_signature
from tools.review_human_spike_bridge import (binding, target, assignment, probabilities,
    metrics, average, normal_equations)
from tools.kaggle_parallel_vision import write_json

ALPHAS = (.0001, .001, .01)


def independent_objective(w, phi, counts, prior, alpha, lengths):
    """Separate einsum calculation of the specified objective and derivative."""
    ids = np.flatnonzero(counts.sum(axis=1) > 0)
    x = np.asarray(phi[ids], float)
    c = np.asarray(counts[ids], float); c /= c.sum()
    raw = np.einsum('ntf,fk->ntk', x, w, optimize=True)
    strength = np.einsum('ntk,t->nk', np.maximum(raw, 0.), lengths, optimize=True)
    mass = c.sum(axis=1)
    denominator = strength.sum(axis=1) + c.shape[1]*1e-9
    log_p = np.log(strength+1e-9) - np.log(denominator[:, None])
    ce = -float(np.sum(c*log_p))
    delta = w-prior
    objective = ce + alpha*float(np.sum(delta*delta))
    derivative_s = mass[:, None]/denominator[:, None] - c/(strength+1e-9)
    gradient = np.einsum('ntf,ntk,nk,t->fk', x, raw > 0, derivative_s, lengths, optimize=True)
    gradient += 2*alpha*delta
    return objective, float(np.max(np.abs(gradient))), ce


def check_accepted(record, w, warm, phi, counts, prior, alpha, lengths):
    if (record['status'] != 'converged' or not record['solver_success']
            or record['gradient_inf'] > 1e-4 or not np.isfinite(w).all()):
        raise ValueError('An invalid fit cannot receive an accuracy or promotion score')
    value, grad, _ = independent_objective(w, phi, counts, prior, alpha, lengths)
    first, _, _ = independent_objective(warm, phi, counts, prior, alpha, lengths)
    np.testing.assert_allclose([value, first, grad],
        [record['loss'], record['initial_loss'], record['gradient_inf']], rtol=1e-8, atol=1e-10)
    if value > first+1e-12 or grad > 1e-4:
        raise ValueError('Independent convergence/start guard failed')
    return dict(loss=value, initial_loss=first, gradient_inf=grad)


def review(prepared, fitted, previous_review, output):
    start = time.monotonic()
    prepared, fitted, previous_review, output = map(lambda p: Path(p).resolve(),
        (prepared, fitted, previous_review, output))
    if output.exists():
        raise FileExistsError('Preserve every independent review')
    output.mkdir(parents=True)
    prep, old, ledger = read(prepared), read(previous_review), read(fitted/'outer_ledger.json')
    if old['status'] != 'verified' or old['prepared'] != binding(prepared) or old['contexts_verified'] != 20:
        raise ValueError('Exact previously verified frozen feature bank required')
    protocol = read(prep['protocol']['path'])
    if prep['protocol'] != binding(prep['protocol']['path']):
        raise ValueError('Original protocol changed')
    if sha(protocol['dataset']['trials_path']) != protocol['dataset']['trials_sha256']:
        raise ValueError('Human sources changed')
    humans = read_rows(protocol['dataset']['trials_path'])
    tasks, checked_inner, checked_final, invalid_count = {}, 0, 0, 0
    source_checks = []
    for task in ('3class', '4class'):
        plan_path = fitted/(task+'_worker_plan.json'); plan = read(plan_path)
        for name, digest in plan['source_sha256'].items():
            if sha(ROOT/name) != digest:
                raise ValueError('Completed numerical source changed: '+name)
        if binding(plan['registration']['path']) != plan['registration']:
            raise ValueError('Prospective numerical specification changed')
        f = plan['features']; k = len(f['classes'])
        old_plan = read(prep['tasks'][task]['worker_plan']['path'])
        assert old_plan['features'] == f
        for key in ('phi', 'clean_phi', 'prior', 'visual_probabilities', 'fixed_visual_mapping', 'spike_cache_proof'):
            assert f[key] == binding(f[key]['path']), key
        phi = np.load(f['phi']['path'], mmap_mode='r', allow_pickle=False)
        clean = np.load(f['clean_phi']['path'], mmap_mode='r', allow_pickle=False)
        prior = np.load(f['prior']['path'], allow_pickle=False)
        visual_p = probabilities(np.maximum(phi@prior, 0.), f['lengths_s'])
        lengths = np.asarray(f['lengths_s'])
        np.testing.assert_allclose(visual_p, np.load(f['visual_probabilities']['path']), atol=1e-12, rtol=0)
        result = read(fitted/task/'result.json')
        assert len(result['contexts']) == 10
        assert binding(fitted/task/'result.json') == next(a['result'] for a in ledger['attempts'] if a['task'] == task)
        rows = [r for r in humans if r['task'] == task]
        contexts, failure_reasons = [], Counter()
        for cp in plan['contexts']:
            ctx = next(c for c in result['contexts'] if c['name'] == cp['name'])
            outer = next(o for o in protocol['tasks'][task]['folds'][cp['grouping']] if o['fold'] == cp['fold'])
            field = 'source_id' if cp['grouping'] == 'source' else 'subject_id'
            own_train = [r for r in rows if r[field] in set(outer['train_ids'])]
            assert not set(outer['train_ids']) & set(outer['validation_ids'])
            assert training_signature(own_train) == cp['train_signature'] == outer['train_signature']
            assert cp['targets'] == binding(cp['targets']['path'])
            assert cp['warm_model'] == binding(cp['warm_model']['path'])
            with np.load(cp['targets']['path'], allow_pickle=False) as z:
                full, itrain, ivalid = z['full'], z['inner_train'], z['inner_valid']
            np.testing.assert_allclose(target(own_train, f['samples'], k), full, rtol=0, atol=1e-15)
            groups = assignment(own_train, cp['grouping'], k)
            for n in range(3):
                tr = [r for r in own_train if groups[r[field]] != n]
                va = [r for r in own_train if groups[r[field]] == n]
                assert training_signature(tr) == cp['inner_partitions'][n]['train_signature']
                assert training_signature(va) == cp['inner_partitions'][n]['validation_signature']
                np.testing.assert_allclose(target(tr, f['samples'], k), itrain[n], rtol=0, atol=1e-15)
                np.testing.assert_allclose(target(va, f['samples'], k), ivalid[n], rtol=0, atol=1e-15)
            with np.load(cp['warm_model']['path'], allow_pickle=False) as z:
                warm = z['inner_weights'].copy()
            checkpoint = fitted/task/(cp['name']+'_inner_checkpoint.npz')
            with np.load(checkpoint, allow_pickle=False) as z:
                inner = z['inner_weights'].copy()
            errors, scores, trial_proofs = {a: [] for a in ALPHAS}, {a: [] for a in ALPHAS}, []
            assert len(ctx['attempts']) == 9
            for item in ctx['attempts']:
                n, a = item['inner_fold'], item['alpha']; j = ALPHAS.index(a)
                if item['status'] == 'converged':
                    proof = check_accepted(item, inner[n,j], warm[n,j], phi, itrain[n], prior, a, lengths)
                    _, _, held = independent_objective(inner[n,j], phi, ivalid[n], prior, a, lengths)
                    np.testing.assert_allclose(held, item['inner_held_crossentropy'], rtol=1e-10, atol=1e-12)
                    errors[a].append(held)
                    p = probabilities(np.maximum(phi@inner[n,j], 0.), lengths)
                    scores[a].append(metrics(ivalid[n], p, f['samples']))
                    trial_proofs.append(dict(inner_fold=n, alpha=a, **proof))
                    checked_inner += 1
                else:
                    assert 'inner_held_crossentropy' not in item
                    # The producer retains no invalid optimizer weights. Never
                    # mistake the zero checkpoint placeholder for such a fit.
                    assert np.all(inner[n,j] == 0)
                    valid_record = (item.get('solver_success', False)
                        and item.get('gradient_inf', float('inf')) <= 1e-4
                        and item.get('loss', float('inf')) <= item['initial_loss']+1e-12)
                    assert not valid_record
                    invalid_count += 1
                    failure_reasons[item.get('message', item['status'])] += 1
            eligible = [a for a in ALPHAS if len(errors[a]) == 3]
            if not eligible:
                assert ctx['status'] == 'invalid_all_regularizers' and not ctx['ownTRAIN_gate_qualified']
                assert 'model' not in ctx and 'evidence' not in ctx
                contexts.append(dict(name=cp['name'], status='invalid_all_regularizers',
                    ownTRAIN_gate_qualified=False, valid_score=None, accepted_inner_checks=trial_proofs))
                continue
            means = {a: float(np.mean(errors[a])) for a in eligible}
            best = min(means.values()); chosen = max(a for a in eligible if means[a] <= best+1e-12)
            assert ctx['status'] == 'converged' and ctx['alpha'] == chosen and ctx['valid_regularizers'] == eligible
            for a, value in means.items():
                np.testing.assert_allclose(value, ctx['inner_held_crossentropy'][str(a)], rtol=1e-10, atol=1e-12)
            for key in ('model', 'evidence'):
                assert ctx[key] == binding(ctx[key]['path'])
            with np.load(ctx['model']['path'], allow_pickle=False) as z:
                w, final_warm = z['weights'], z['final_warm_weights']
                np.testing.assert_array_equal(z['inner_weights'], inner)
            normal_equations(phi[:, np.array([5,10,15,20,25,30])-1], full, prior, final_warm, chosen)
            final_proof = check_accepted(ctx['final_attempt'], w, final_warm, phi, full, prior, chosen, lengths)
            checked_final += 1
            old_scores = [metrics(v, visual_p, f['samples']) for v in ivalid]
            new, old_summary = average(scores[chosen]), average(old_scores)
            for key in ('choice_jsd', 'accuracy_mae', 'argmax_balanced_accuracy', 'recall'):
                np.testing.assert_allclose(new[key], ctx['inner_diagnostic'][key], rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(old_summary[key], ctx['visual_inner_diagnostic'][key], rtol=1e-10, atol=1e-12)
            e = np.maximum(phi@w, 0.); ce = np.maximum(clean@w, 0.)
            scale = float(np.quantile(ce[ce > 0], .95))
            maximum = float(max(ce.max(), e.max())*40*f['native_gain']/scale*.0001)
            np.testing.assert_allclose([scale, maximum],
                [ctx['clean_visual_TRAIN_positive_scale95'], ctx['maximum_Poisson_step_probability']], rtol=1e-12, atol=1e-12)
            gate = bool(new['choice_jsd'] < old_summary['choice_jsd']-1e-12
                and new['accuracy_mae'] < old_summary['accuracy_mae']-1e-12
                and new['argmax_balanced_accuracy'] > 1/k and min(new['recall']) > 0 and 0 <= maximum <= 1)
            assert gate == ctx['ownTRAIN_gate_qualified']
            with np.load(ctx['evidence']['path'], allow_pickle=False) as z:
                np.testing.assert_allclose(z['evidence'], e, rtol=0, atol=1e-12)
                np.testing.assert_allclose(z['diagnostic_probabilities'], probabilities(e, lengths), rtol=0, atol=1e-12)
            zero = np.maximum(np.zeros((1,30,w.shape[0]))@w, 0.)
            assert np.count_nonzero(zero) == 0
            altered = np.array(phi[:1]); altered[:,20:] = 0.
            np.testing.assert_array_equal(np.maximum(altered@w,0.)[:,:20], e[:1,:20])
            contexts.append(dict(name=cp['name'], grouping=cp['grouping'], fold=cp['fold'], status='verified',
                alpha=chosen, ownTRAIN_gate_qualified=gate, model=ctx['model'], evidence=ctx['evidence'],
                ownTRAIN_signature=cp['train_signature'], inner_diagnostic=new, visual_inner_diagnostic=old_summary,
                accepted_inner_checks=trial_proofs, final_check=final_proof,
                positive_cleanTRAIN_scale95=scale, maximum_step_probability=maximum,
                own_context_held_outcomes_used=False))
        source_number = int(sum(c['ownTRAIN_gate_qualified'] for c in contexts if c['name'].startswith('source_')))
        valid_contexts = int(sum(c['status'] == 'verified' for c in contexts))
        ready = valid_contexts == 10 and source_number >= 3
        assert source_number == result['source_contexts_qualified']
        assert ready == result['ready_for_native_preparation']
        tasks[task] = dict(status='verified' if valid_contexts == 10 else 'verified_partial_invalid_contexts_retained',
            valid_contexts=valid_contexts, source_gates=source_number, ready_for_native_preparation=ready,
            contexts=contexts, invalid_attempt_reasons=dict(failure_reasons),
            invalid_contexts=[c['name'] for c in contexts if c['status'] != 'verified'])
        source_checks.append(dict(task=task, prepared_plan=binding(prep['tasks'][task]['worker_plan']['path']),
            likelihood_plan=binding(plan_path), result=binding(fitted/task/'result.json')))
        write_json(output/(task+'_TRAIN_verification.json'), tasks[task])
        print('LIKELIHOOD_REVIEW '+json.dumps(dict(task=task, valid_contexts=valid_contexts,
            source_gates=source_number, native_preparation_qualified=ready)), flush=True)
    summary = dict(schema='independent_human_spike_likelihood_TRAIN_review_v1', status='verified', tasks=tasks,
        prior_feature_target_review=binding(previous_review), prepared=binding(prepared), fitted_ledger=binding(fitted/'outer_ledger.json'),
        source_checks=source_checks, accepted_inner_fits_replayed=checked_inner, accepted_final_fits_replayed=checked_final,
        invalid_inner_fits_preserved=invalid_count, held_evaluation_performed=False, held_target_files_opened=False,
        original_human_data_loaded_for_ownTRAIN_reconstruction=True, own_context_held_outcomes_used=False,
        no_new_fits=True, no_new_native_jobs=True, nonlinear_global_optimum_proved=False,
        review_wall_seconds=time.monotonic()-start, source_sha256=sha(__file__), human_fit_accepted=False, goal_complete=False)
    write_json(output/'TRAIN_verification.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--fitted', type=Path, required=True)
    parser.add_argument('--previous-review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    value = review(a.prepared, a.fitted, a.previous_review, a.output)
    print(json.dumps(dict(status=value['status'], native_qualified={t:v['ready_for_native_preparation']
        for t,v in value['tasks'].items()}, human_fit_accepted=False)))
