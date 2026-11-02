"""Localize the current fixed R10 mismatch without fitting or new simulation.

Input ranks are descriptive evidence summaries, not Wang decisions. Every
reported neural outcome is an existing actual full-circuit trajectory. The
previously inspected cohort is used for diagnosis, never to claim a fresh test.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import spearmanr
from behavioral.pilot.common import read, sha, write
from behavioral.pilot.protocol import contrast
from behavioral.research.pooled_protocol import read_rows
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.audit_causal_confidence_evidence import integrate_before
from tools.fit_current_R10_human import checked_inputs


def choice(vector):
    a = np.asarray(vector, float)
    if a.ndim != 1 or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('Finite nonnegative class vector required')
    if not np.any(a):
        return len(a) + 1
    winners = np.flatnonzero(a == a.max())
    return int(winners[0]) if len(winners) == 1 else len(a)


def input_features(rates, bounds, native):
    """Check the independently reconstructed full physical mean and causality."""
    rates, bounds = np.asarray(rates, float), np.asarray(bounds, float)
    full = integrate_before(rates, bounds, bounds[-1])
    average = full / bounds[-1]
    for row in native:
        if not np.allclose(average, row['input_mean_hz'], rtol=1e-11, atol=1e-10):
            raise ValueError('Frozen evidence and actual native input means differ')
    ordered = np.sort(full)
    features = dict(input_mean_total_hz=float(average.sum()),
                    input_largest_mean_hz=float(average.max()),
                    input_integral_gap_hz_s=float(ordered[-1] - ordered[-2]),
                    input_relative_margin=float((ordered[-1] - ordered[-2]) / full.sum()) if full.sum() else 0.,
                    full_input_choice=choice(full),
                    prefix_input_choices={str(n): choice(integrate_before(rates, bounds, bounds[n]))
                                          for n in (5, 10, 15, 20, 25, 30)})
    causal, gaps, latencies, decisions = [], [], [], []
    for row in native:
        decisions.append(int(row['choice']) if row['choice'] >= 0 else len(full) if row['tie'] else len(full) + 1)
        if row['choice'] < 0:
            continue
        latency = float(row['L_s'])
        if not np.isfinite(latency) or latency < 0 or not np.isfinite(row['gap_hz']):
            raise ValueError('Actual unique decisions require finite latency/gap')
        causal.append(choice(integrate_before(rates, bounds, latency)))
        latencies.append(latency)
        gaps.append(float(row['gap_hz']))
    features.update(native_decisions=decisions, causal_input_choices=causal,
                    native_unique_fraction=len(latencies) / len(native),
                    native_latency_s=float(np.mean(latencies)) if latencies else None,
                    native_gap_hz=float(np.mean(gaps)) if gaps else None,
                    native_gap_std_hz=float(np.std(gaps)) if gaps else None,
                    native_before_half_input_fraction=float(np.mean(np.array(latencies) < bounds[-1] / 2)) if latencies else None,
                    native_before_input_end_fraction=float(np.mean(np.array(latencies) < bounds[-1])) if latencies else None,
                    native_matches_full_input_fraction=float(np.mean(np.array(decisions) == features['full_input_choice'])))
    return features


def matrix_for(records, k, field):
    table = np.zeros((k, k + 2), float)
    for r in records:
        outcomes = r[field] if isinstance(r[field], list) else [r[field]]
        for outcome in outcomes:
            table[r['label'], outcome] += 1 / len(outcomes)
    if np.any(table.sum(1) == 0):
        raise ValueError('Each class must remain present')
    normalized = table / table.sum(1, keepdims=True)
    return dict(accuracy=float(np.trace(table[:, :k]) / table.sum()),
                response_frequencies=(normalized.mean(0)).tolist(),
                confusion=normalized.tolist())


def statistics(records, k):
    fields = ('input_mean_total_hz', 'input_largest_mean_hz', 'input_relative_margin',
              'native_unique_fraction', 'native_latency_s', 'native_gap_hz',
              'native_gap_std_hz', 'native_before_half_input_fraction',
              'native_before_input_end_fraction', 'native_matches_full_input_fraction')
    values = {name: float(np.mean([r[name] for r in records if r[name] is not None]))
              if any(r[name] is not None for r in records) else None for name in fields}
    values.update(images=len(records), human=matrix_for(records, k, 'human_decisions'),
                  native=matrix_for(records, k, 'native_decisions'),
                  full_input_rank=matrix_for(records, k, 'full_input_choice'),
                  input_prefixes={str(n): matrix_for([dict(r, prefix=r['prefix_input_choices'][str(n)])
                                                     for r in records], k, 'prefix')
                                  for n in (5, 10, 15, 20, 25, 30)})
    for name in ('human', 'native', 'full_input_rank'):
        values[name]['accuracy_gap_vs_human'] = values[name]['accuracy'] - values['human']['accuracy']
    return values


def correlations(records):
    fields = ('input_integral_gap_hz_s', 'input_relative_margin', 'input_mean_total_hz',
              'native_gap_hz', 'native_latency_s')
    result = {}
    for name in fields:
        matched = [r for r in records if r[name] is not None]
        for target in ('DT', 'RT', 'C'):
            x = np.array([r[name] for r in matched]); y = np.array([r['human_' + target] for r in matched])
            def coefficient(a, b):
                return float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None
            groups = [(r['noise_level'], r['label']) for r in matched]
            xr, yr = x.copy(), y.copy()
            for group in set(groups):
                loc = np.array([g == group for g in groups])
                xr[loc] -= x[loc].mean(); yr[loc] -= y[loc].mean()
            result.setdefault(name, {})[target] = dict(images=len(matched), rho=coefficient(x, y),
                                                        within_class_noise_rho=coefficient(xr, yr))
    return result


def audit(protocol_path, bank_path, output):
    protocol_path, bank_path, output = map(lambda p: Path(p).resolve(), (protocol_path, bank_path, output))
    if output.exists():
        raise FileExistsError('Preserve every diagnostic; no automatic repeated audit')
    started = time.monotonic()
    protocol, bank, states = checked_inputs(protocol_path, bank_path)
    human = read_rows(protocol['dataset']['trials_path'])
    manifest_path = Path(read(ROOT/'research/CURRENT_REFERENCE_R10_REGISTRATION_20261101.json')['jobs']['path'])
    manifest = read(manifest_path)
    result = dict(schema='current_full_R10_evidence_transfer_diagnostic_v1', status='diagnostic_only',
                  binding={n: dict(path=str(p), sha256=sha(p)) for n, p in (('protocol', protocol_path), ('bank', bank_path), ('jobs', manifest_path))},
                  code_sha256=sha(__file__), tasks={}, new_human_fits=0, new_native_paths=0,
                  data_changed=False, model_selected=False, acceptance_changed=False,
                  previously_inspected_images=True, independent_final_test=False, goal_complete=False,
                  caveats=['Full-window evidence ranks include future bins before window end and are not Wang choices.',
                           'Causal evidence summaries stop at each actual neural decision; future bins never enter them.',
                           'Correlations and class/noise summaries are descriptive on this previously inspected cohort.',
                           'Strong input or transfer agreement is not a proof of saturation or a unique causal mechanism.'])
    output.mkdir(parents=True)
    for task, state in states.items():
        k = int(task[0]); job = next(j for j in manifest['jobs'] if j['tasks'] == [task])
        capsule_root = manifest_path.parents[3].parent/'work'  # Actual portable is beside the verified bank.
        capsule_root = bank_path.parent.parent/(task + '_portable')/'evidence_inputs'
        cap = FrozenCaseEvidenceCapsule(capsule_root, job['evidence_capsule']['manifest_sha256'], task,
                                        job['expected_checkpoint_sha256'][task])
        setting = state['entry']['locked_candidate']; native = defaultdict(list); people = defaultdict(list)
        for row in state['rows']:
            native[row['source_id'], row['noise_level']].append(row)
        for row in human:
            if row['task'] == task:
                people[row['source_id'], row['noise_level']].append(row)
        if set(native) != set(people) or len(native) != 180 * k:
            raise ValueError('Actual full human/native image identities differ')
        bounds = (np.rint(np.linspace(50, 50 + setting['window_ms'], 31) / .1) * .1 - 50) / 1000
        records = []; distinct = set()
        for index, item in enumerate(cap.samples['test_noisy']):
            identity = item['source_id'], item['noise_level']; hs, ns = people[identity], native[identity]
            if len(hs) != 20 or len({r['subject_id'] for r in hs}) != 20 or len(ns) != 10:
                raise ValueError('20 actual people and 10 actual native repetitions per image required')
            if any(r['label'] != item['label'] for r in ns) or any(r['true_label_vision'] != item['label'] for r in hs):
                raise ValueError('Human/native/evidence class order differs')
            e = contrast(cap.evidence(setting['evidence_case'], dict(item, index=index))[None], setting['contrast'])[0]
            rates = e * cap.gain_hz(setting['evidence_case'], setting['gain'])
            distinct.add(np.ascontiguousarray(e).tobytes())
            f = input_features(rates, bounds, ns)
            hfields = dict(DT=('decision_time_s', 'valid_DT'), RT=('reaction_time_s', 'valid_RT'), C=('confidence_0_100', 'valid_C'))
            hm = {('human_' + name): float(np.mean([r[field] for r in hs if r[flag]])) for name, (field, flag) in hfields.items()}
            records.append(dict(index=index, source_id=identity[0], noise_level=identity[1], label=item['label'],
                                human_decisions=[r['choice_vision'] for r in hs if r['valid_choice']], **hm, **f))
        result['tasks'][task] = dict(classes=list(cap.classes), human_rows=20 * len(records), actual_native_paths=10 * len(records),
            unique_ordered_evidence_vectors=len(distinct), evidence_manifest_sha256=job['evidence_capsule']['manifest_sha256'],
            full=statistics(records, k), by_noise={str(n): statistics([r for r in records if r['noise_level'] == n], k)
                                                 for n in sorted({r['noise_level'] for r in records})},
            descriptive_correlations=correlations(records), image_records=records)
        print('CURRENT_TRANSFER ' + task + ' checked ' + str(len(records)) + ' images', flush=True)
        result['wall_seconds'] = time.monotonic() - started
        write(output/'comparison.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('protocol', 'bank', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    a = p.parse_args(); report = audit(a.protocol, a.bank, a.output)
    print(json.dumps({t: d['full'] for t, d in report['tasks'].items()}))
