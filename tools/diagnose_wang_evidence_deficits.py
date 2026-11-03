"""Trace ownTRAIN missing response alternatives through frozen Wang inputs.

No weights, neural parameters, observer or probability decoder are fitted.
The newly reviewed envelope defines descriptive coordinates, never a TEST set.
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
from behavioral.research.evidence_support import time_average, support
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.wang_bo_adaptive_observer_inputs import checked_inputs, context_arms
from tools.review_native_residual_rank1 import observed_counts
from tools.review_native_residual_observers import direct_probabilities, direct_scores


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Registered input changed')
    return read(spec['path'])


def run(registration, output):
    cpu, tick = time.process_time(), time.monotonic()
    reg = read(registration)
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered diagnostic source changed')
    seal = bound(reg['envelope_TRAIN_review'])
    if seal['status'] != 'verified' or seal['contexts_verified'] != 20 or seal['held_evaluation_performed']:
        raise ValueError('Independently reviewed complete ownTRAIN envelope required')
    envelope = bound(seal['producer_report'])
    ereg = bound(envelope['registration'])
    adaptive_reg, goal = bound(ereg['adaptive_registration']), bound(ereg['goal'])
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every diagnosis')
    output.mkdir()
    records = []
    for task in ('3class', '4class'):
        protocol, pilot, samples, initial, adaptive, bank = checked_inputs(adaptive_reg, task, ereg['adaptive_bank']['path'])
        item = goal['tasks'][task]
        cap = FrozenCaseEvidenceCapsule(Path(item['capsule_manifest']['path']).parent,
                                       item['capsule_manifest']['sha256'], task, item['identity']['checkpoint_sha256'])
        if cap.samples['test_noisy'] != samples:
            raise ValueError('Capsule image/class/noise order changed')
        e = cap.arrays['causal-kernel']['test_noisy']
        scale = cap.cases['causal-kernel']['positive_scale95']
        classes, k = list(cap.classes), len(cap.classes)
        humans = [r for r in read_rows(protocol['dataset']['trials_path']) if r['task'] == task]
        if len(humans) != {'3class': 10800, '4class': 14400}[task] or len({r['subject_id'] for r in humans}) != 20:
            raise ValueError('Original complete cohort required')
        cache = {}
        for source in [r for r in envelope['records'] if r['task'] == task]:
            fold = next(f for f in protocol['tasks'][task]['folds'][source['grouping']] if f['fold'] == source['fold'])
            field = 'source_id' if source['grouping'] == 'source' else 'subject_id'
            full = [r for r in humans if r[field] in set(fold['train_ids'])]
            train = [r for r in full if r['source_id'] in set(source['TRAIN_proof']['source_ids'])]
            if training_signature(full) != fold['train_signature'] or training_signature(train) != source['TRAIN_proof']['pilot_TRAIN_signature']:
                raise ValueError('Original ownTRAIN partition changed')
            arms, owned, view = context_arms(bank, adaptive, task, source['context'], source['TRAIN_proof'], initial)
            eligible = [a for a, v in arms.items() if v['eligible']]
            if eligible != source['eligible_arms'] or view != source['owned_view']:
                raise ValueError('Foreign adaptive proposal or changed physical eligibility')
            counts = observed_counts(train, samples, k)
            ids = [i for i in pilot if samples[i]['source_id'] in set(source['TRAIN_proof']['source_ids'])]
            for arm in eligible:
                info = arms[arm]
                if bind(info['endpoint']['path']) != source['native_endpoints'][arm]:
                    raise ValueError('Actual native point bytes differ')
                key = info['endpoint']['sha256']
                if key not in cache:
                    probability, lookup = direct_probabilities(info['rows'], pilot, samples, k)
                    setting = info['candidate']
                    gain, c, window = setting['gain'], setting['contrast'], setting['window_ms']
                    compressed = c*e+(1-c)*e.mean(axis=2, keepdims=True)
                    if np.any(compressed < 0) or np.max(compressed)*40*gain/scale*.0001 > 1:
                        raise ValueError('Input compression or actual Hz domain differs')
                    means = time_average(compressed, np.full(len(e), window/1000), window_ms=window)*40*gain/scale
                    for row in info['rows']:
                        np.testing.assert_allclose(means[row['index']], row['input_mean_hz'], rtol=1e-10, atol=1e-9)
                    cache[key] = probability, lookup, compressed, setting
                probability, lookup, compressed, setting = cache[key]
                observed, _ = direct_scores(counts, probability, samples, ids)
                np.testing.assert_allclose(observed['human_matrix'], source['human_matrix'], rtol=0, atol=1e-12)
                np.testing.assert_allclose(observed['model_matrix'], source['model_matrices'][eligible.index(arm)], rtol=0, atol=1e-12)
            deficient = []
            human = np.asarray(source['human_matrix'])
            high = np.asarray(source['bounds']['response_max'])
            for group, (noise, truth) in enumerate(source['groups']):
                use = [i for i in ids if samples[i]['label'] == truth and samples[i]['noise_level'] == noise]
                for target in range(k):
                    if human[group, target] <= high[group, target]+1e-12:
                        continue
                    weights = counts[use, target]
                    if not weights.sum() > 0:
                        raise ValueError('Missing human alternative mass')
                    arm_support = {}
                    for arm in eligible:
                        _, lookup, compressed, setting = cache[arms[arm]['endpoint']['sha256']]
                        rows = [[lookup[i, repeat] for repeat in (0, 1, 2)] for i in use]
                        arm_support[arm] = support(compressed[use], target, weights, rows, window_ms=setting['window_ms'])
                    raw = support(e[use], target, weights,
                                  [[cache[arms['reference']['endpoint']['sha256']][1][i, repeat] for repeat in (0, 1, 2)] for i in use])
                    deficient.append(dict(noise=noise, true_class=classes[truth], response=classes[target],
                                          human_group_frequency=float(human[group, target]),
                                          maximum_recorded_native_group_frequency=float(high[group, target]),
                                          human_minus_recorded_max=float(human[group, target]-high[group, target]),
                                          image_indices=use, human_target_weights=weights.tolist(),
                                          raw_visual_evidence=raw, actual_native_inputs=arm_support))
            records.append(dict(task=task, context=source['context'], grouping=source['grouping'], classes=classes,
                                TRAIN_proof=source['TRAIN_proof'], eligible_arms=eligible, deficits=deficient,
                                capsule_manifest=item['capsule_manifest'], static_visual_TRAIN_q95=scale))
        print(json.dumps(dict(task=task, contexts=10, native_input_endpoints_verified=len(cache))), flush=True)
    result = dict(schema='ownTRAIN_frozen_evidence_native_response_deficit_v29',
                  status='producer_diagnostic_independent_review_pending', registration=bind(registration),
                  recorded_at=datetime.now(timezone.utc).isoformat(), records=records,
                  interpretation='Conditioned on ownTRAIN response coordinates above the finite recorded native-bank envelope. Human-response weights are descriptive only. Positive weak drive is not proof of recoverable class information; low head evidence is not proof SNN information is lost. Native decision latency is not human timing.',
                  empirical_R3_only=True, held_evaluation_performed=False, new_fits=0, new_native_paths=0,
                  new_input_programs=0, new_parameters_selected=False, human_fit_accepted=False, goal_complete=False,
                  process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    (output/'report.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--registration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    r = run(a.registration, a.output)
    print(json.dumps(dict(status=r['status'], contexts=len(r['records']), process_seconds=r['process_seconds'])))
