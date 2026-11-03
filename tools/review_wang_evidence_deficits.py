"""Independently expand physical input ticks for ownTRAIN response deficits.

No producer support/averaging functions are imported. Accepted diagnostic
records remain empirical R3 descriptions, never a calibrated human fit.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.pooled_protocol import read_rows, training_signature
from behavioral.research.human_spike_bridge import human_counts
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.wang_bo_adaptive_observer_inputs import checked_inputs, context_arms
from tools.review_native_residual_observers import direct_probabilities


def bind(p):
    return dict(path=str(Path(p).resolve()), sha256=sha(p))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Registered review input changed')
    return read(spec['path'])


def need(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def expanded_features(e, rows, indices, window_ms):
    """Expand actual 0.1 ms bins, rather than reusing analytic overlap code."""
    edges = np.rint(np.linspace(50., 50.+window_ms, 31)/.1).astype(int)
    result = {}
    for i in indices:
        ticks = np.repeat(e[i], np.diff(edges), axis=0)
        full = ticks.mean(axis=0)
        before = []
        for repeat in (0, 1, 2):
            row = rows[i, repeat]
            if row['choice'] < 0:
                before.append(None)
                continue
            n = round(float(row['L_s'])*10000)
            need(0 <= n <= 29500 and abs(n*.0001-float(row['L_s'])) < 1e-10,
                 'Native latency differs from sensory-onset tick grid')
            before.append(np.zeros(e.shape[-1]) if n == 0 else ticks[:min(n, len(ticks))].sum(axis=0)/n)
        result[i] = dict(full=full, positive=np.any(e[i] > 0, axis=0), before=before)
    return result


def replay_summary(features, lookup, indices, weights, target):
    weight = np.asarray(weights, float)
    need(weight.shape == (len(indices),) and (weight >= 0).all() and weight.sum() > 0,
         'Positive aligned ownTRAIN human target mass required')
    weight = weight/weight.sum()
    totals = dict(positive=0., leader=0., tied=0., target=0., other=0., choice=0., unresolved=0.)
    prefix = dict(positive=0., leader=0., target=0., strongest_other=0.)
    prefix_mass = 0.
    for i, w in zip(indices, weight):
        f = features[i]
        other = max(float(x) for j, x in enumerate(f['full']) if j != target)
        target_value = float(f['full'][target])
        totals['positive'] += w*float(f['positive'][target])
        totals['leader'] += w*float(target_value > other)
        totals['tied'] += w*float(target_value == other and target_value > 0)
        totals['target'] += w*target_value
        totals['other'] += w*other
        for repeat in (0, 1, 2):
            row = lookup[i, repeat]
            if row['choice'] < 0:
                totals['unresolved'] += w/3
                continue
            totals['choice'] += w/3*float(row['choice'] == target)
            prefix_mass += w/3
            values = f['before'][repeat]
            rival = max(float(x) for j, x in enumerate(values) if j != target)
            prefix['positive'] += w/3*float(values[target] > 0)
            prefix['leader'] += w/3*float(values[target] > rival)
            prefix['target'] += w/3*float(values[target])
            prefix['strongest_other'] += w/3*rival
    return dict(images=len(indices), positive_human_mass_images=int(np.count_nonzero(weight)),
                full_window_target_positive_fraction=float(totals['positive']),
                full_window_target_unique_leader_fraction=float(totals['leader']),
                full_window_target_tied_leader_fraction=float(totals['tied']),
                full_window_target_mean=float(totals['target']), full_window_strongest_other_mean=float(totals['other']),
                human_response_conditioned_native_target_frequency=float(totals['choice']),
                human_response_conditioned_native_unresolved_fraction=float(totals['unresolved']),
                unique_native_mass_for_prefix=float(prefix_mass),
                before_native_decision={n: float(v/prefix_mass) if prefix_mass > 0 else None for n, v in prefix.items()})


def compare_summary(saved, actual):
    for key, value in actual.items():
        if key == 'before_native_decision':
            for name, number in value.items():
                if number is None:
                    need(saved[key][name] is None, 'Unresolved response gained a prefix observation')
                else:
                    close(saved[key][name], number)
        else:
            close(saved[key], value)


def review(registration, output):
    cpu, tick = time.process_time(), time.monotonic()
    reg = read(registration)
    for name, digest in reg['review_source_sha256'].items():
        need(sha(ROOT/name) == digest, 'Registered reviewer source changed')
    produced = bound(reg['producer_report'])
    original = bound(produced['registration'])
    need(produced['registration'] == reg['producer_registration'], 'Wrong producer registration')
    for name, digest in original['source_sha256'].items():
        need(sha(ROOT/name) == digest, 'Completed producer bytes changed')
    need(produced['status'] == 'producer_diagnostic_independent_review_pending'
         and produced['new_fits'] == produced['new_native_paths'] == produced['new_input_programs'] == 0
         and not produced['held_evaluation_performed'] and not produced['new_parameters_selected'],
         'Diagnostic became a new fit or parameter selection')
    es = bound(original['envelope_TRAIN_review'])
    need(es['status'] == 'verified' and es['contexts_verified'] == 20 and not es['held_evaluation_performed'],
         'Independent original envelope review required')
    envelope = bound(es['producer_report'])
    er = bound(envelope['registration'])
    adaptive_reg, goal = bound(er['adaptive_registration']), bound(er['goal'])
    expected = {(t, g+'_'+str(i)) for t in ('3class', '4class') for g in ('source', 'subject') for i in range(5)}
    keys = [(r['task'], r['context']) for r in produced['records']]
    need(len(keys) == 20 and set(keys) == expected, 'All20contexts required exactly once')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every review attempt')
    output.mkdir()
    checked = []
    program_count = 0
    for task in ('3class', '4class'):
        protocol, pilot, samples, initial, adaptive, bank = checked_inputs(adaptive_reg, task, er['adaptive_bank']['path'])
        capsule_spec = goal['tasks'][task]['capsule_manifest']
        cap = FrozenCaseEvidenceCapsule(Path(capsule_spec['path']).parent, capsule_spec['sha256'], task,
                                       goal['tasks'][task]['identity']['checkpoint_sha256'])
        need(cap.samples['test_noisy'] == samples, 'Raw evidence stimulus order changed')
        e, classes = cap.arrays['causal-kernel']['test_noisy'], list(cap.classes)
        k, scale = len(classes), cap.cases['causal-kernel']['positive_scale95']
        humans = [r for r in read_rows(protocol['dataset']['trials_path']) if r['task'] == task]
        need(len(humans) == {'3class': 10800, '4class': 14400}[task]
             and len({r['subject_id'] for r in humans}) == 20, 'Original cohort changed')
        cache, raw_cache = {}, None
        for source in [r for r in envelope['records'] if r['task'] == task]:
            record = next(r for r in produced['records'] if (r['task'], r['context']) == (task, source['context']))
            need(record['TRAIN_proof'] == source['TRAIN_proof'] and record['capsule_manifest'] == capsule_spec
                 and record['static_visual_TRAIN_q95'] == scale and record['classes'] == classes,
                 'Frozen identity, class order or ownTRAIN scope differs')
            fold = next(f for f in protocol['tasks'][task]['folds'][source['grouping']] if f['fold'] == source['fold'])
            field = 'source_id' if source['grouping'] == 'source' else 'subject_id'
            full = [r for r in humans if r[field] in set(fold['train_ids'])]
            train = [r for r in full if r['source_id'] in set(source['TRAIN_proof']['source_ids'])]
            need(training_signature(full) == fold['train_signature']
                 and training_signature(train) == source['TRAIN_proof']['pilot_TRAIN_signature'], 'OwnTRAIN membership changed')
            counts = human_counts(train, samples, k)
            arms, owned, view = context_arms(bank, adaptive, task, source['context'], source['TRAIN_proof'], initial)
            eligible = [a for a, v in arms.items() if v['eligible']]
            need(eligible == source['eligible_arms'] == record['eligible_arms'] and view == source['owned_view'],
                 'Native eligibility or adaptive ownership changed')
            for arm in eligible:
                info = arms[arm]
                need(bind(info['endpoint']['path']) == source['native_endpoints'][arm], 'Native endpoint changed')
                key = info['endpoint']['sha256']
                if key not in cache:
                    _, lookup = direct_probabilities(info['rows'], pilot, samples, k)
                    setting = info['candidate']
                    transformed = setting['contrast']*e+(1-setting['contrast'])*e.mean(axis=-1, keepdims=True)
                    features = expanded_features(transformed, lookup, pilot, setting['window_ms'])
                    for row in info['rows']:
                        np.testing.assert_allclose(features[row['index']]['full']*40*setting['gain']/scale,
                                                   row['input_mean_hz'], rtol=1e-10, atol=1e-9)
                    cache[key] = features, lookup
                    program_count += 1
                if arm == 'reference' and raw_cache is None:
                    raw_cache = expanded_features(e, cache[key][1], pilot, info['candidate']['window_ms'])
            need(raw_cache is not None, 'Reference raw prefix clock missing')
            wanted = {(float(g[0]), classes[g[1]], classes[j])
                      for at, g in enumerate(source['groups']) for j in range(k)
                      if source['human_matrix'][at][j] > source['bounds']['response_max'][at][j]+1e-12}
            actual = [(r['noise'], r['true_class'], r['response']) for r in record['deficits']]
            need(len(actual) == len(wanted) and set(actual) == wanted, 'Deficit coordinates added, omitted or changed')
            verified_deficits = []
            ids = [i for i in pilot if samples[i]['source_id'] in set(source['TRAIN_proof']['source_ids'])]
            for deficit in record['deficits']:
                truth, target = classes.index(deficit['true_class']), classes.index(deficit['response'])
                indices = [i for i in ids if samples[i]['noise_level'] == deficit['noise'] and samples[i]['label'] == truth]
                group = source['groups'].index([deficit['noise'], truth])
                need(indices == deficit['image_indices'], 'Conditioned image support changed')
                close(counts[indices, target], deficit['human_target_weights'])
                h, high = source['human_matrix'][group][target], source['bounds']['response_max'][group][target]
                close(deficit['human_group_frequency'], h)
                close(deficit['maximum_recorded_native_group_frequency'], high)
                close(deficit['human_minus_recorded_max'], h-high)
                reference_features, reference_lookup = cache[arms['reference']['endpoint']['sha256']]
                raw = replay_summary(raw_cache, reference_lookup, indices, counts[indices, target], target)
                compare_summary(deficit['raw_visual_evidence'], raw)
                need(set(deficit['actual_native_inputs']) == set(eligible), 'Missing or foreign native input')
                for arm in eligible:
                    features, lookup = cache[arms[arm]['endpoint']['sha256']]
                    value = replay_summary(features, lookup, indices, counts[indices, target], target)
                    compare_summary(deficit['actual_native_inputs'][arm], value)
                verified_deficits.append(dict(noise=deficit['noise'], true_class=deficit['true_class'], response=deficit['response'],
                                              human_group_frequency=h, max_recorded_native_group_frequency=high,
                                              raw_support=raw, reference_input_support=deficit['actual_native_inputs']['reference']))
            checked.append(dict(task=task, context=source['context'], grouping=source['grouping'],
                                deficits=verified_deficits, TRAIN_proof=source['TRAIN_proof']))
        print(json.dumps(dict(task=task, contexts_verified=10, expanded_programs=len(cache))), flush=True)
    result = dict(schema='independent_ownTRAIN_evidence_deficit_review_v29', status='verified',
                  recorded_at=datetime.now(timezone.utc).isoformat(), registration=bind(registration),
                  producer_report=reg['producer_report'], contexts_verified=len(checked), contexts=checked,
                  native_endpoint_programs_independently_expanded=program_count,
                  temporal_method='Full tick expansion and independent weighted loops; no producer overlap/support imports',
                  independent_human_counts=True, before_decision_clock_verified=True,
                  new_fits=0, new_native_paths=0, held_evaluation_performed=False, human_fit_accepted=False,
                  goal_complete=False, process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    (output/'TRAIN_verification.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.registration, args.output)
    print(json.dumps({n: result[n] for n in ('status', 'contexts_verified', 'process_seconds')}))
