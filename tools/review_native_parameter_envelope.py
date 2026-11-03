"""Independent ownTRAIN recount and scalar replay of empirical box bounds.

This reviewer never imports the envelope producer or its numerical routines.
It produces no parameter selection, behavioral fit, held score or GP scalar.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import math
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.spatial.distance import jensenshannon
from behavioral.pilot.common import read, sha
from behavioral.research.pooled_protocol import read_rows, training_signature
from tools.wang_bo_adaptive_observer_inputs import checked_inputs, context_arms
from tools.review_native_residual_rank1 import observed_counts
from tools.review_native_residual_observers import direct_probabilities, direct_scores


def need(condition, message):
    if not condition:
        raise ValueError(message)


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    need(bind(spec['path']) == spec, 'Registered input bytes changed')
    return read(spec['path'])


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-12)


def scalar_box(human, measured, labels):
    """Loop-based scalar derivation; no producer clamp/JSD implementation."""
    h, p = np.asarray(human, float), np.asarray(measured, float)
    labels = np.asarray(labels, int)
    need(h.ndim == 2 and p.ndim == 3 and len(p) > 0 and p.shape[1:] == h.shape,
         'Aligned, nonempty measured response bank required')
    need(labels.shape == (len(h),) and np.all((labels >= 0) & (labels < h.shape[1]-2)),
         'Correct-class indices and both unresolved response coordinates required')
    need(np.isfinite(h).all() and np.isfinite(p).all() and (h >= 0).all() and (p >= 0).all(),
         'Finite, nonnegative recorded probabilities required')
    close(h.sum(axis=-1), 1.)
    close(p.sum(axis=-1), 1.)
    lo, hi, relaxed, group_js, group_acc = [], [], [], [], []
    for g, target in enumerate(h):
        lower, upper, clipped, terms = [], [], [], []
        for j, value in enumerate(target):
            a = min(float(model[g, j]) for model in p)
            b = max(float(model[g, j]) for model in p)
            q = a if value < a else b if value > b else float(value)
            term = 0.
            if value > 0:
                term += .5*value*math.log2(2*value/(value+q))
            if q > 0:
                term += .5*q*math.log2(2*q/(value+q))
            lower.append(a)
            upper.append(b)
            clipped.append(q)
            terms.append(term)
        lo.append(lower)
        hi.append(upper)
        relaxed.append(clipped)
        group_js.append(max(0., math.fsum(terms)))
        j = int(labels[g])
        group_acc.append(max(lower[j]-target[j], target[j]-upper[j], 0.))
    points_js = [float(np.mean([jensenshannon(a, b, base=2)**2 for a, b in zip(h, m)])) for m in p]
    points_acc = [float(np.mean([abs(m[g, label]-h[g, label]) for g, label in enumerate(labels)])) for m in p]
    js, accuracy = float(np.mean(group_js)), float(np.mean(group_acc))
    need(js <= min(points_js)+1e-12 and accuracy <= min(points_acc)+1e-12,
         'Optimistic bound exceeds a measured point')
    return dict(response_min=lo, response_max=hi, relaxed_clipped_mass=relaxed,
                group_JSD_lower_bound=group_js, group_accuracy_MAE_lower_bound=group_acc,
                choice_JSD_lower_bound=js, accuracy_MAE_lower_bound=accuracy,
                point_choice_JSD=points_js, point_accuracy_MAE=points_acc)


def review(registration, output):
    cpu, tick = time.process_time(), time.monotonic()
    reg = read(registration)
    for name, digest in reg['review_source_sha256'].items():
        need(sha(ROOT/name) == digest, 'Registered independent review source changed')
    saved = bound(reg['producer_report'])
    producer = bound(saved['registration'])
    need(saved['registration'] == reg['producer_registration'], 'Wrong diagnostic registration')
    for name, digest in producer['source_sha256'].items():
        need(sha(ROOT/name) == digest, 'Completed producer/source bytes changed')
    need(saved['status'] == 'producer_diagnostic_independent_review_pending'
         and not saved['held_evaluation_performed'] and saved['new_fits'] == 0
         and saved['new_native_paths'] == 0 and not saved['feeds_GP_history']
         and not saved['human_fit_accepted'] and not saved['goal_complete'],
         'Unexpected fit, simulation, held result or acceptance in diagnostic')
    keys = [(r['task'], r['context']) for r in saved['records']]
    expected = {(t, g+'_'+str(i)) for t in ('3class', '4class') for g in ('source', 'subject') for i in range(5)}
    need(len(keys) == 20 and set(keys) == expected, 'Every original context exactly once required')
    adaptive_reg = bound(producer['adaptive_registration'])
    bound(producer['adaptive_bank'])
    reference_ledger = bound(producer['reference_ledger'])
    seal = bound(producer['reference_TRAIN_review'])
    need(seal['status'] == 'verified' and seal['observer_ledger'] == producer['reference_ledger']
         and not seal['held_evaluation_performed'], 'Independently sealed original reference required')
    goal = bound(producer['goal'])
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each independent review attempt')
    output.mkdir()
    verified = []
    for task in ('3class', '4class'):
        protocol, pilot, samples, initial, adaptive, bank = checked_inputs(
            adaptive_reg, task, producer['adaptive_bank']['path'])
        humans = [r for r in read_rows(protocol['dataset']['trials_path']) if r['task'] == task]
        need(len(humans) == {'3class': 10800, '4class': 14400}[task]
             and len({r['subject_id'] for r in humans}) == 20, 'Original full cohort changed')
        prior = bound(next(a['result'] for a in reference_ledger['attempts'] if a['task'] == task))
        classes = bound(goal['tasks'][task]['capsule_manifest'])['classes']
        k, sources = len(classes), {samples[i]['source_id'] for i in pilot}
        cache = {}
        for grouping in ('source', 'subject'):
            for fold in protocol['tasks'][task]['folds'][grouping]:
                name = grouping+'_'+str(fold['fold'])
                row = next(r for r in saved['records'] if (r['task'], r['context']) == (task, name))
                field = 'source_id' if grouping == 'source' else 'subject_id'
                train_ids = set(fold['train_ids'])
                full = [r for r in humans if r[field] in train_ids]
                train = [r for r in full if r['source_id'] in sources]
                need(training_signature(full) == fold['train_signature'], 'Original ownTRAIN grouping changed')
                proof = dict(original_ownTRAIN_signature=fold['train_signature'], original_ownTRAIN_rows=len(full),
                             pilot_TRAIN_signature=training_signature(train), pilot_TRAIN_rows=len(train),
                             source_ids=sorted({r['source_id'] for r in train}), held_rows_used_for_fitting=False)
                original = next(c for c in prior['contexts'] if c['name'] == name)
                need(proof == row['TRAIN_proof'] == original['TRAIN_proof'], 'TRAIN proof differs')
                need(row['classes'] == classes and row['grouping'] == grouping and row['fold'] == fold['fold'],
                     'Class, grouping or context alignment differs')
                arms, owned, view = context_arms(bank, adaptive, task, name, proof, initial)
                need(row['own_logical_adaptive_candidate'] == owned and row['owned_view'] == view,
                     'Wrong adaptive proposal owner')
                eligible = [a for a, v in arms.items() if v['eligible']]
                excluded = [a for a, v in arms.items() if not v['eligible']]
                need(eligible == row['eligible_arms'] and excluded == row['excluded_native_ineligible']
                     and 'reference' in eligible and all(a in initial or a == owned for a in eligible+excluded),
                     'Physical eligibility or adaptive ownership differs')
                indices = [i for i in pilot if samples[i]['source_id'] in set(proof['source_ids'])]
                counts = observed_counts(train, samples, k)
                matrices, common = [], None
                reference_lookup = None
                for arm in eligible:
                    endpoint = arms[arm]['endpoint']
                    need(row['native_endpoints'][arm] == bind(endpoint['path']) == endpoint, 'Endpoint bytes changed')
                    if endpoint['sha256'] not in cache:
                        cache[endpoint['sha256']] = direct_probabilities(arms[arm]['rows'], pilot, samples, k)
                    probability, lookup = cache[endpoint['sha256']]
                    if arm == 'reference':
                        reference_lookup = lookup
                    need(reference_lookup is not None, 'Missing reference streams')
                    for cell, event in lookup.items():
                        need(all(event[n] == reference_lookup[cell][n] for n in
                                 ('index', 'repeat', 'source_id', 'label', 'noise_level', 'slot', 'native_seed')),
                             'Actual streams, repeats or stimulus alignment differs')
                    actual, _ = direct_scores(counts, probability, samples, indices)
                    if common is None:
                        common = actual
                    need(actual['groups'] == row['groups'] == common['groups'], 'Class/noise groups differ')
                    close(actual['human_matrix'], row['human_matrix'])
                    close(actual['model_matrix'], row['model_matrices'][eligible.index(arm)])
                    matrices.append(actual['model_matrix'])
                need(len(common['groups']) == 5*k, 'All original class/noise groups required')
                old_training = bound(original['models']['reference']['TRAIN_result'])['calibrations']['parametric']['training']
                close(old_training['human_response_matrix'], row['human_matrix'])
                close(old_training['native_response_matrix'], matrices[eligible.index('reference')])
                labels = [g[1] for g in common['groups']]
                values = scalar_box(common['human_matrix'], matrices, labels)
                for key, value in values.items():
                    close(row['bounds'][key], value)
                margins = fold['human_human_margins']
                need(row['original_TRAIN_margins'] == margins and all(margins[n] > 0 for n in ('choice_jsd', 'accuracy')),
                     'Original positive human-human margins changed')
                j_ex = values['choice_JSD_lower_bound'] > margins['choice_jsd']
                a_ex = values['accuracy_MAE_lower_bound'] > margins['accuracy']
                need(row['empirical_box_excludes_JSD_margin'] == j_ex
                     and row['empirical_box_excludes_accuracy_margin'] == a_ex
                     and row['no_physical_parameter_or_global_mixture_selected']
                     and not row['held_evaluation_performed'] and row['new_fits'] == 0
                     and not row['human_fit_accepted'], 'Incorrect interpretation of relaxed diagnostic')
                flags = row['bounds']
                need(flags['clipped_mass_is_not_a_probability_model'] and flags['empirical_bank_only']
                     and not flags['global_mixture_weights_fitted'] and not flags['true_probability_confidence_bound'],
                     'Relaxation or R3 uncertainty misrepresented')
                unresolved = []
                h = np.asarray(common['human_matrix'])
                lo, hi = np.asarray(values['response_min']), np.asarray(values['response_max'])
                for g, group in enumerate(common['groups']):
                    outside = [dict(response=classes[j] if j < k else 'tie' if j == k else 'timeout',
                                    human=float(h[g, j]), minimum=float(lo[g, j]), maximum=float(hi[g, j]),
                                    distance=float(max(lo[g, j]-h[g, j], h[g, j]-hi[g, j], 0.)))
                               for j in range(k+2) if h[g, j] < lo[g, j]-1e-12 or h[g, j] > hi[g, j]+1e-12]
                    if outside:
                        unresolved.append(dict(noise=group[0], true_class=classes[group[1]], responses=outside))
                verified.append(dict(task=task, context=name, grouping=grouping, eligible_points=len(eligible),
                                     JSD_lower_over_margin=values['choice_JSD_lower_bound']/margins['choice_jsd'],
                                     accuracy_lower_over_margin=values['accuracy_MAE_lower_bound']/margins['accuracy'],
                                     JSD_margin_excluded=j_ex, accuracy_margin_excluded=a_ex,
                                     outside_empirical_coordinates=unresolved, TRAIN_proof=proof))
    result = dict(schema='independent_empirical_native_envelope_TRAIN_review_v29', status='verified',
                  recorded_at=datetime.now(timezone.utc).isoformat(), registration=bind(registration),
                  producer_report=reg['producer_report'], contexts=verified, contexts_verified=len(verified),
                  independent_human_and_native_recounts=True, scalar_lower_bound_and_SciPy_point_replay=True,
                  no_producer_numeric_import=True, no_models_selected=True, new_fits=0, new_native_paths=0,
                  held_evaluation_performed=False, feeds_GP_history=False, human_fit_accepted=False,
                  goal_complete=False, process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
                  limits=producer['limits'])
    (output/'TRAIN_verification.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.registration, args.output)
    print(json.dumps({key: result[key] for key in ('status', 'contexts_verified', 'process_seconds')}))
