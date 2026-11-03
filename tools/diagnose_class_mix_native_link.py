"""TRAIN-only diagnostic of the evidence-loss/native-decision mismatch.

All probabilities below are diagnostics. No rate, neuron, output head, readout,
human observation or previously measured native path is changed or refitted.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import time

import numpy as np
from scipy.special import rel_entr

from tools.screen_class_mix_native import inputs
from tools.screen_nmda_charge_choices import bound
from tools.seal_nmda_charge_image_review import meta, write_new, read

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'work/pooled_human_fit_20261103_v29'
REG = ROOT / 'research/CLASS_MIX_NATIVE_LINK_DIAGNOSIS_20261103_v29.json'
RUN = ROOT.parent / 'work/kaggle_parallel_vision/20261031t201300z-class-mix-20261103t193209z'


def fractions(e):
    e = np.asarray(e, dtype=np.float64)
    total = e.sum(axis=-1, keepdims=True)
    return np.divide(e, total, out=np.zeros_like(e), where=total > 0)


def prefix_integral(e, latency_s):
    """Integrate only sensory ticks actually available by the dwell END.

    L is measured from sensory onset50ms; one endpoint time denotes the current
    simulation tick, hence its sensory tick is included. Future bins contribute0.
    """
    e = np.asarray(e, dtype=np.float64)
    if e.shape != (30, 4) or not np.isfinite(e).all() or np.any(e < 0):
        raise ValueError('One finite nonnegative30x4 evidence schedule required')
    if not np.isfinite(latency_s) or latency_s < 0:
        raise ValueError('Actual unique native decision latency required')
    edges = np.rint(np.linspace(50., 1050., 31) / .1).astype(np.int64)
    last = min(int(round((50. + latency_s * 1000.) / .1)) + 1, int(edges[-1]))
    widths = np.maximum(0, np.minimum(edges[1:], last) - edges[:-1])
    return widths @ e, int(np.count_nonzero(widths)), float(widths.sum() / 10000.)


def js(a, b):
    m = (a + b) / 2
    return float(np.sum(.5 * rel_entr(a, m) + .5 * rel_entr(b, m)) / np.log(2))


def cells(prob, labels, noise):
    return np.asarray([prob[(labels == c) & (noise == n)].mean(axis=0)
                       for n in sorted(set(noise)) for c in range(4)])


def register():
    value = dict(schema='prospective_class_mix_TRAIN_native_link_diagnosis_v29',
        registered_at=datetime.now(timezone.utc).isoformat(),
        scope='Fixed source0 ownTRAIN200images/40sources/all5noises/20people; existing600candidate and600cached pairedR3 paths only. Descriptive diagnosis, not model selection or a new fit.',
        completed_native_result=meta(ROOT/'research/POST_RELU_CLASS_MIX_NATIVE_RESULT_20261103_v29.json'),
        choice_registration=meta(ROOT/'research/POST_RELU_CLASS_MIX_BEHAVIOR_POLICY_20261103_v29.json'),
        native_bank=meta(RUN/'verified_01/comparison.json'),
        producer_choice=meta(BASE/'class_mix_native_choice_screen_01.json'),
        independent_choice=meta(BASE/'class_mix_native_choice_TRAIN_review_01.json'),
        source_sha256={n: meta(ROOT/n)['sha256'] for n in (
            'tools/diagnose_class_mix_native_link.py', 'tools/review_class_mix_native_link.py')},
        questions=['Do time-integrated evidence fractions reproduce native response distributions?',
            'Does the native decision precede completion of the30-bin input?',
            'Are the intended off-diagonal human confusions expressed in evidence but absent in native decisions?'],
        probability_warning='Evidence fractions are a supervised CPU-loss quantity only, not calibrated native choice probabilities or Poisson inputs. R3 empirical per-image native fractions are noisy diagnostics, not precise probabilities.',
        timing='Latency is native dwell-END relative to50ms onset, not humanDT/RT; exact0.1ms input-bin boundaries used.',
        fitted_models=0, new_native_paths=0, held_outcomes_used=False,
        new_time_confidence_fits=0, best_replaced=False, goal_complete=False,
        prior_local_costs=meta(BASE/'class_mix_native_finalization_costs_01.json'))
    write_new(REG, value)


def run(output):
    cpu, tick = time.process_time(), time.monotonic()
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve each diagnostic attempt')
    registration = read(REG)
    for name, digest in registration['source_sha256'].items():
        if meta(ROOT/name)['sha256'] != digest:
            raise ValueError('Registered diagnostic source changed')
    review = bound(registration['independent_choice'])
    result = bound(registration['completed_native_result'])
    if (review['status'] != 'verified' or result['status'] != 'scientific_negative_independently_verified'
            or result['eligible_for_new_observers'] or result['best_replaced']):
        raise ValueError('Immutable verified negative native result required')
    reg, bank, fold, train, native, scope = inputs(
        registration['choice_registration']['path'], registration['native_bank']['path'])
    jobs = bound(reg['jobs_manifest']); job = jobs['jobs'][0]
    cap_manifest = Path(job['evidence_origin_manifest'])
    m = read(cap_manifest); base_root = cap_manifest.parent.parent / 'evidence_inputs'
    base = read(base_root/'manifest.json')
    split = base['cases']['causal-kernel']['splits']['test_noisy']
    source_path = base_root/split['relative_path']
    if meta(source_path)['sha256'] != split['sha256']:
        raise ValueError('Frozen raw evidence changed')
    with np.load(source_path, allow_pickle=False) as z:
        ids = np.asarray(scope['image_indices']); raw = z['evidence'][ids].copy()
        labels = z['labels'][ids].copy(); noise = z['noise'][ids].copy()
        sources = z['source_ids'][ids].copy()
    matrix_path = cap_manifest.parent/m['matrix_path']
    if meta(matrix_path)['sha256'] != m['matrix_sha256']:
        raise ValueError('Frozen human-TRAIN matrix changed')
    matrix = np.load(matrix_path, allow_pickle=False)
    evidence = dict(reference=raw, candidate=raw@matrix)
    if any(np.any(e.sum(axis=(1, 2)) == 0) for e in evidence.values()):
        raise ValueError('Silent evidence requires a separately declared missing-evidence diagnostic; never fill probabilities')
    human = np.zeros((len(ids), 6)); observations = np.zeros(len(ids), dtype=np.int64)
    key_to_i = {(str(s), float(n)): i for i, (s, n) in enumerate(zip(sources, noise))}
    for row in train:
        i = key_to_i[(row['source_id'], row['noise_level'])]
        observations[i] += 1
        if row['valid_choice']:
            human[i, row['choice_vision']] += 1
    if not np.all(observations == 20) or not np.all(human.sum(axis=1) == 20):
        raise ValueError('This complete-choice diagnostic cannot impute or drop human responses')
    human /= 20.
    human_cells = cells(human, labels, noise)
    arrays = dict(image_indices=ids, labels=labels, noise=noise, source_ids=sources,
                  human_fractions=human, matrix=matrix, raw=raw, mixed=evidence['candidate'])
    summaries = {}
    id_map = {int(index): i for i, index in enumerate(ids)}
    for name, ee in evidence.items():
        soft = np.pad(fractions(ee.sum(axis=1)), ((0, 0), (0, 2)))
        empirical = np.zeros_like(human)
        prefix_winner_agree, full_winner_agree = [], []
        used_fraction, used_bins, latencies, aligned_input_errors = [], [], [], []
        prefix_matches_full = []
        for row in native[name]:
            i = id_map[row['index']]
            if (row['source_id'] != str(sources[i]) or row['label'] != labels[i]
                    or row['noise_level'] != noise[i]):
                raise ValueError('Image/class/noise ordering changed')
            column = int(row['choice']) if row['choice'] >= 0 else 4 if row['tie'] else 5
            empirical[i, column] += 1/3
            expected_mean = ee[i].mean(axis=0) * (40.*8./m['fixed_scale95'])
            aligned_input_errors.append(float(np.max(abs(expected_mean-row['input_mean_hz']))))
            if row['choice'] >= 0:
                prefix, bins, fraction = prefix_integral(ee[i], row['L_s'])
                full = ee[i].sum(axis=0)
                prefix_winner_agree.append(int(np.argmax(prefix)) == row['choice'])
                full_winner_agree.append(int(np.argmax(full)) == row['choice'])
                prefix_matches_full.append(int(np.argmax(prefix)) == int(np.argmax(full)))
                used_fraction.append(fraction); used_bins.append(bins); latencies.append(row['L_s'])
        if max(aligned_input_errors) > 1e-10 or not np.allclose(empirical.sum(1), 1., atol=1e-15):
            raise ValueError('Actual native input or completeR3 outcomes differ')
        sc, nc = cells(soft, labels, noise), cells(empirical, labels, noise)
        pear = labels == 3
        summaries[name] = dict(
            evidence_vs_human_cell_JSD=float(np.mean([js(a, b) for a, b in zip(sc, human_cells)])),
            native_vs_human_cell_JSD=float(np.mean([js(a, b) for a, b in zip(nc, human_cells)])),
            evidence_vs_native_cell_JSD=float(np.mean([js(a, b) for a, b in zip(sc, nc)])),
            native_choice_agrees_full_evidence_winner=float(np.mean(full_winner_agree)),
            native_choice_agrees_decision_prefix_winner=float(np.mean(prefix_winner_agree)),
            decision_prefix_winner_agrees_full_winner=float(np.mean(prefix_matches_full)),
            unique_decisions=len(latencies), decisions_before_input_end=int(np.sum(np.asarray(latencies)<1.)),
            median_native_latency_s=float(np.median(latencies)),
            median_consumed_input_fraction=float(np.median(used_fraction)),
            median_exposed_bin_count=float(np.median(used_bins)),
            pear_to_cup=dict(human=float(human[pear, 2].mean()),
                time_integrated_evidence_fraction=float(soft[pear, 2].mean()),
                actual_native_fraction=float(empirical[pear, 2].mean())),
            maximum_native_input_mean_hz_error=max(aligned_input_errors),
            unique_decision_mask_not_used_to_fill_omissions=True)
        arrays[name+'_evidence_fractions'] = soft
        arrays[name+'_native_fractions'] = empirical
        arrays[name+'_native_latencies_s'] = np.asarray(latencies)
        arrays[name+'_consumed_fraction'] = np.asarray(used_fraction)
    output.mkdir(parents=True)
    np.savez_compressed(output/'diagnostic_arrays.npz', **arrays)
    report = dict(schema='class_mix_ownTRAIN_native_link_diagnosis_v29', status='producer_complete_independent_review_pending',
        registration=meta(REG), source_evidence=meta(source_path), matrix=meta(matrix_path),
        scope=dict(task='4class', context='source_0', images=200, sources=40, human_rows=4000,
            native_paths_per_arm=600, actual_repeats=3, original_TRAIN_signature=fold['train_signature']),
        arrays=meta(output/'diagnostic_arrays.npz'), results=summaries,
        source_manifest=meta(cap_manifest), choices=registration['producer_choice'],
        new_fits=0, new_native_paths=0, held_outcomes_used=False, best_replaced=False,
        human_fit_accepted=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_new(output/'report.json', report)
    print(json.dumps(dict(status=report['status'], results=summaries)))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--register', action='store_true'); p.add_argument('--output', type=Path)
    a=p.parse_args()
    if a.register: register()
    else: run(a.output)
