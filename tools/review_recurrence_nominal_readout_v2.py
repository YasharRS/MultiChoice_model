"""Independently decode contiguous same-winner runs; no producer readout calls."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
import argparse
import json
import time
from fractions import Fraction

import numpy as np

from tools.seal_nmda_charge_image_review import read, meta, write_new
from tools.windows_artifact_inventory import WindowsArtifactInventory


def choices_from_runs(rates, clock, threshold, gate):
    decisions = np.full(rates.shape[0], -1, dtype=np.int16)
    for slot, row in enumerate(rates):
        largest = row.max(axis=0)
        unique = np.sum(row == largest[None, :], axis=0) == 1
        labels = np.where(unique & (largest > threshold) & (clock >= gate), row.argmax(axis=0), -1)
        edges = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1], True])
        starts, ends = edges[:-1], edges[1:]
        acceptable = (labels[starts] >= 0) & (clock[ends-1] - clock[starts] + 1e-9 >= 50.)
        if np.any(acceptable):
            decisions[slot] = labels[starts[np.flatnonzero(acceptable)[0]]]
    return decisions


def preference(items, decisions, k):
    chosen = [(i, row['preferred']) for i, row in enumerate(items) if row['control'] == 'preferred']
    recall = [sum(decisions[i] == c for i, label in chosen if label == c) /
              sum(label == c for _, label in chosen) for c in range(k)]
    correct = sum(decisions[i] == label for i, label in chosen) / len(chosen)
    unique = sum(decisions[i] >= 0 for i, _ in chosen) / len(chosen)
    return dict(n=len(chosen), unique_fraction=float(unique), preferred_accuracy=float(correct),
                recall=list(map(float, recall)), eligible=bool(unique >= .5 and correct > 1/k and min(recall) > 0))


def review(producer, output):
    cpu, tick = time.process_time(), time.monotonic()
    producer, output = Path(producer), Path(output)
    if output.exists(): raise FileExistsError('Preserve each independent readout review')
    result = read(producer); reg = read(result['registration']['path'])
    assert meta(result['registration']['path']) == result['registration']
    assert meta(reg['bank']['path']) == reg['bank']
    bank = read(reg['bank']['path']); manifest = read(bank['jobs_manifest']['path'])
    state_path = Path(bank['terminal_state']['path']); state = read(state_path)
    checks = []
    for job in manifest['jobs']:
        k = job['n_choices']; gate = 50. + reg['task_gates']['K'+str(k)] * 1000.
        inv = WindowsArtifactInventory(state_path.parent / 'artifact_inventory' / (job['job']+'.json'),
                                      job, state['jobs'][job['job']], state_path.parent)
        for gpu in (0, 1):
            case = next(c for c in result['cases'] if c['task'] == f'{k}class' and c['recurrence_off'] == bool(gpu))
            expected = {h: dict(threshold_Hz=h, preferred=[]) for h in reg['thresholds_Hz']}
            for phase in ('background_control','rotating_g1','rotating_g4','rotating_g16','rotating_g64'):
                prefix = f'human_outputs/K{k}/gpu{gpu}/nominal/{phase}/'
                metadata = inv.json(prefix+'batch.json')
                with np.load(inv.get(prefix+'activity.npz'), allow_pickle=False) as z:
                    counts, clock = z['pool_counts'], z['time_ms']
                    cumulative = np.cumsum(counts, axis=2, dtype=np.int64)
                # Inclusive causal500-sample window, independently indexed.
                window = cumulative.copy(); window[:, :, 500:] -= cumulative[:, :, :-500]
                rates = window / 12.
                for h in reg['thresholds_Hz']:
                    decoded = choices_from_runs(rates, clock, h, gate)
                    if phase == 'background_control':
                        expected[h]['background_crossings'] = int(np.sum(decoded >= 0))
                    else:
                        expected[h]['preferred'].append(dict(gain=metadata['gain'], **preference(metadata['items'], decoded, k)))
            for point in expected.values():
                point['eligible'] = point['background_crossings'] <= 1 and any(p['eligible'] for p in point['preferred'])
                point['mean_preferred_accuracy'] = sum(p['preferred_accuracy'] for p in point['preferred']) / 4
            for point, saved in zip(expected.values(), case['thresholds']):
                # All decisions/count-derived fractions are exact; only the
                # four-condition mean differs by a final float64 rounding bit.
                np.testing.assert_allclose(point['mean_preferred_accuracy'], saved['mean_preferred_accuracy'], rtol=0, atol=1e-15)
                assert {n:v for n,v in point.items() if n!='mean_preferred_accuracy'} == {n:v for n,v in saved.items() if n!='mean_preferred_accuracy'}, 'Independent contiguous-run choices/metrics differ'
            valid = [v for v in expected.values() if v['eligible']]
            def exact_score(v):
                return sum((Fraction(round(p['preferred_accuracy']*p['n']), p['n']) for p in v['preferred']), Fraction(0))/4
            selected = sorted(valid, key=lambda v: (-exact_score(v), abs(v['threshold_Hz']-20), v['threshold_Hz']))[0] if valid else None
            assert bool(valid) == case['grid_eligible']
            assert (selected is None) == (case['selected'] is None)
            if selected is not None:
                assert {n:v for n,v in selected.items() if n!='mean_preferred_accuracy'} == {n:v for n,v in case['selected'].items() if n!='mean_preferred_accuracy'}
                np.testing.assert_allclose(selected['mean_preferred_accuracy'], case['selected']['mean_preferred_accuracy'], rtol=0, atol=1e-15)
            checks.append(dict(task=f'{k}class', recurrence_off=bool(gpu), thresholds_checked=7,
                selected=selected, original_policy_unchanged=True, human_outcomes_used=False))
    proof = dict(schema='independent_label_free_recurrence_readout_review_v29', status='verified_control_only',
        producer=meta(producer), registration=result['registration'], native_bank=reg['bank'], cases=checks,
        native_paths=400, actual_readout_path_views=2800, new_native_repetitions=0,
        independent_contiguous_run_decoder=True, human_fitting=False, primary_models_modified=False,
        human_fit_accepted=False, Wang_added_value_established=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_new(output, proof)
    print(json.dumps(dict(status=proof['status'], cases=len(checks), native_paths=400)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--producer', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); review(a.producer, a.output)
