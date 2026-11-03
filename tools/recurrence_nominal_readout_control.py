"""One registered label-free readout control on the preserved on/off bank."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse
import time
import json

import numpy as np

from behavioral.research.dominance_readout import population_order
from behavioral.research.gated_sustained_readout import evaluate_gated
from tools.review_archived_operating_controls import scalar_preference
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.seal_nmda_charge_image_review import read, meta, write_new
from tools.kaggle_parallel_vision import write_json

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT.parent / 'work/kaggle_parallel_vision/20261031t201300z-recurrence-iofix-20261103t191024z'
REG = ROOT / 'research/RECURRENCE_NOMINAL_READOUT_CONTROL_20261103_v29.json'


def register():
    bank_path = RUN / 'verified_02/comparison.json'; bank = read(bank_path)
    assert bank['status'] == 'verified' and bank['all84argument_receipts_independently_verified']
    write_new(REG, dict(schema='prospective_label_free_on_off_readout_control_v29',
        registered_at=datetime.now(timezone.utc).isoformat(), bank=meta(bank_path),
        trigger='Both off arms at unchanged20Hz cross with no sensory stimulation in20/20circuits, versus0/20 on. A fair readout calibration is required before claiming recurrent value.',
        thresholds_Hz=[10., 15., 20., 25., 30., 35., 40.],
        same_budget_both_arms=True, existing_readout_algorithm_unchanged=True,
        fixed_causal_window_ms=50., fixed_same_winner_dwell_ms=50., fixed_margin_Hz=0.,
        task_gates=dict(K3=.25, K4=0.), nominal_gains=[1., 4., 16., 64.],
        selection='Per task/arm, background crossings<=1/20 and at least one eligible preferred-control gain. Among eligible thresholds maximize mean preferred accuracy over all4gains, ties nearest20Hz thenlower threshold. No human/image outcome selection.',
        original20Hz_policy_unchanged_for_primary_models=True,
        no_images_or_human_outcomes=True, no_GPU_rerun=True,
        unsuccessful_grid_not_automatically_expanded=True,
        source_sha256=meta(Path(__file__))['sha256'], human_fit_accepted=False,
        Wang_added_value_established=False, goal_complete=False))


def run(output):
    cpu, tick = time.process_time(), time.monotonic()
    output = Path(output)
    if output.exists(): raise FileExistsError('Preserve every label-free readout control')
    reg = read(REG)
    assert reg['source_sha256'] == meta(Path(__file__))['sha256']
    assert meta(reg['bank']['path']) == reg['bank']
    bank = read(reg['bank']['path']); manifest = read(bank['jobs_manifest']['path'])
    state = read(bank['terminal_state']['path']); results = []
    output.mkdir(parents=True)
    for job in manifest['jobs']:
        k = job['n_choices']
        inv = WindowsArtifactInventory(RUN / 'artifact_inventory' / (job['job'] + '.json'),
                                      job, state['jobs'][job['job']], RUN)
        policy = job['decision_readout']
        if policy['dwell_ms'] != 50 or policy['margin_hz'] != 0 or policy['gate_fraction'] != reg['task_gates']['K' + str(k)]:
            raise ValueError('Unchanged causal/dwell/margin/availability policy required')
        for gpu in (0, 1):
            configs = [dict(policy, id='h' + str(int(h)), threshold_hz=h) for h in reg['thresholds_Hz']]
            points = {c['id']: dict(threshold_Hz=c['threshold_hz'], preferred=[]) for c in configs}
            for phase in ('background_control', 'rotating_g1', 'rotating_g4', 'rotating_g16', 'rotating_g64'):
                prefix = f'human_outputs/K{k}/gpu{gpu}/nominal/{phase}/'
                metadata = inv.json(prefix + 'batch.json')
                with np.load(inv.get(prefix + 'activity.npz'), allow_pickle=False) as z:
                    counts, clock = z['pool_counts'], z['time_ms']
                    sums = np.concatenate((np.zeros((*counts.shape[:2], 1), dtype=np.int64),
                                           np.cumsum(counts, axis=2, dtype=np.int64)), axis=2)
                right = np.arange(1, 30001); left = np.maximum(0, right - 500)
                rates = (sums[..., right] - sums[..., left]).astype(np.float64) / 12.
                decoded = evaluate_gated(population_order(rates), clock, configs,
                                         window_ms=1000., stimulus_on_ms=50.)
                for j, config in enumerate(configs):
                    point = points[config['id']]
                    if phase == 'background_control':
                        point['background_crossings'] = int(np.count_nonzero(~decoded['timeout'][j]))
                    else:
                        p = scalar_preference(metadata['items'], decoded['choice'][j], k)
                        point['preferred'].append(dict(gain=metadata['gain'], **p))
                    if config['threshold_hz'] == 20.:
                        with np.load(inv.get(prefix + 'readout.npz'), allow_pickle=False) as old:
                            if not np.array_equal(decoded['choice'][j], old['choice']):
                                raise ValueError('Original20Hz decisions changed')
                write_json(output / 'progress.json', dict(task=k, arm='off' if gpu else 'on', phase=phase,
                    human_fitting=False, new_native_paths=0, complete=False))
            for point in points.values():
                point['eligible'] = point['background_crossings'] <= 1 and any(p['eligible'] for p in point['preferred'])
                point['mean_preferred_accuracy'] = float(np.mean([p['preferred_accuracy'] for p in point['preferred']]))
            eligible = [p for p in points.values() if p['eligible']]
            selected = min(eligible, key=lambda p: (-p['mean_preferred_accuracy'], abs(p['threshold_Hz'] - 20.), p['threshold_Hz'])) if eligible else None
            results.append(dict(task=f'{k}class', recurrence_off=bool(gpu), thresholds=list(points.values()),
                selected=selected, grid_eligible=bool(eligible), input_neural_data_paths=100,
                human_choice_DT_RT_confidence_evaluated=False))
    result = dict(schema='label_free_recurrence_readout_control_v29',
        status='completed_label_free_control_only_independent_review_pending', registration=meta(REG),
        native_bank=reg['bank'], cases=results, original20Hz_replayed_all20batches=True,
        new_native_paths=0, new_human_fits=0, held_human_outcomes_used=False,
        primary_models_modified=False, best_replaced=False, human_fit_accepted=False,
        Wang_added_value_established=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_new(output / 'report.json', result)
    print(json.dumps(dict(status=result['status'], cases=[dict(task=c['task'], off=c['recurrence_off'],
        selected_threshold=c['selected']['threshold_Hz'] if c['selected'] else None) for c in results])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--register', action='store_true'); p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.register: register()
    else: run(a.output)
