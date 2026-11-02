"""Independent checks of a descriptive cache; no fit, selection or simulation."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha, write
from behavioral.research.pooled_protocol import make_grid, grid_summary, read_rows, training_signature
from decision.readout import causal_rates
from tools.fit_current_R10_human import checked_inputs


def rank_rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def equal(left, right):
    return left is right if left is None or right is None else np.isclose(left, right, rtol=1e-10, atol=1e-10)


def review(report_path, output):
    report_path, output = Path(report_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Keep every independent review')
    r = read(report_path); reg = read(r['registration']['path'])
    assert sha(r['registration']['path']) == r['registration']['sha256']
    assert r['status'] == 'descriptive_only_complete' and not r['held_outcomes_evaluated']
    assert r['new_fits'] == r['new_GPU_jobs'] == r['new_neural_paths'] == 0
    assert not r['choices_changed'] and not r['selected_model'] and not r['acceptance_changed']
    for spec in reg['inputs'].values():
        assert sha(spec['path']) == spec['sha256']
    protocol, bank, states = checked_inputs(reg['inputs']['protocol']['path'], reg['inputs']['bank']['path'])
    people = read_rows(protocol['dataset']['trials_path'])
    jobs = read(reg['inputs']['native_jobs']['path'])['jobs']
    run = Path(reg['inputs']['bank']['path']).parent.parent
    artifact_maps = {}
    for shard in bank['shards']:
        job = next(j for j in jobs if j['kernel_slug'] == shard['ref'])
        inv = run/'artifact_inventory'/(job['job']+'.json')
        assert sha(inv) == shard['inventory_sha256']
        artifact_maps[shard['ref']] = {f['name']:f for f in read(inv)['files']}
    tasks = {}
    for task, state in states.items():
        entry = r['tasks'][task]; rows = state['rows']; k = int(task[0])
        assert sha(entry['feature_cache']['path']) == entry['feature_cache']['sha256']
        with np.load(entry['feature_cache']['path'], allow_pickle=False) as z:
            features = {n:z[n] for n in z.files}
        assert features['rates_hz'].shape == (1800*k, 3, k)
        assert features['available'].shape == features['signed_gap_hz'].shape == (1800*k, 3)
        assert features['delays_ms'].tolist() == [0., 100., 250.]
        expected_unique = np.array([row['choice'] >= 0 for row in rows])
        np.testing.assert_array_equal(features['available'][:, 0], expected_unique)
        assert np.isnan(features['rates_hz'][~features['available']]).all()
        assert np.isfinite(features['rates_hz'][features['available']]).all()
        np.testing.assert_allclose(features['signed_gap_hz'][expected_unique, 0],
                                   [row['gap_hz'] for row in rows if row['choice'] >= 0], rtol=1e-10, atol=1e-8)
        # Select from image metadata only, not neural or human outcomes.
        indices = []
        for label in range(k):
            source = min(row['source_id'] for row in rows if row['label'] == label)
            for noise in (.68, .92):
                for repeat in (0, 9):
                    indices.append(next(i for i,row in enumerate(rows)
                                        if (row['source_id'], row['noise_level'], row['repeat']) == (source, noise, repeat)))
        assert len(indices) == 4*k
        sample_batches = defaultdict(list)
        for i in indices:
            physical = rows[i]['physical_native_path']
            sample_batches[physical['ref'], physical['batch']].append(i)
        checked_samples = 0
        for (ref, batch), which in sample_batches.items():
            item = artifact_maps[ref][f'human_outputs/batches/batch_{batch:04d}/activity.npz']
            assert sha(item['local_path']) == item['sha256']
            with np.load(item['local_path'], allow_pickle=False) as z:
                rate = causal_rates(z['pool_counts']); clock = z['time_ms']
            for i in which:
                row = rows[i]
                if row['choice'] < 0:
                    assert not features['available'][i].any()
                    continue
                for d, delay in enumerate((0., 100., 250.)):
                    tick = int(round((50.+1000*row['L_s']+delay)/.1))
                    if tick >= len(clock):
                        assert not features['available'][i,d]
                        continue
                    actual = rate[row['slot'], :, tick]
                    np.testing.assert_allclose(actual, features['rates_hz'][i,d], rtol=1e-10, atol=1e-8)
                    gap = actual[row['choice']]-max(actual[c] for c in range(k) if c != row['choice'])
                    assert np.isclose(gap, features['signed_gap_hz'][i,d], rtol=1e-10, atol=1e-8)
                    checked_samples += 1
        source_rhos = [[] for _ in range(3)]; context_count = 0
        for result in entry['TRAIN_contexts']:
            fold = next(f for f in protocol['tasks'][task]['folds'][result['grouping']] if int(f['fold']) == result['fold'])
            field = 'source_id' if result['grouping'] == 'source' else 'subject_id'
            ids = set(fold['train_ids'])
            train = [h for h in people if h['task'] == task and h[field] in ids]
            assert training_signature(train) == result['train_signature'] == fold['train_signature']
            usable_humans = [h for h in train if str(h.get('source_context_valid', True)).lower() not in ('false', '0')]
            human_means = grid_summary(make_grid(usable_humans, k))['C']
            np.testing.assert_allclose(human_means, result['human_TRAIN_C'], rtol=1e-10, atol=1e-10)
            sources = {h['source_id'] for h in train}
            use = np.array([row['source_id'] in sources for row in rows]) & features['available'].all(1)
            human_image = defaultdict(list)
            for h in usable_humans:
                c = h['confidence_0_100']
                if h['valid_C'] and np.isfinite(c) and 0 <= c <= 100:
                    human_image[h['source_id'], h['noise_level']].append(c)
            native_image = defaultdict(list)
            for i in np.flatnonzero(use):
                native_image[rows[i]['source_id'], rows[i]['noise_level']].append(i)
            matched = sorted(set(human_image) & set(native_image))
            image_conditions = [(rows[native_image[key][0]]['noise_level'], rows[native_image[key][0]]['label']) for key in matched]
            yc = np.array([np.mean(human_image[key]) for key in matched])
            for d, metric in enumerate(result['delays']):
                means = []
                for noise, label in result['groups']:
                    take = use & np.array([(row['noise_level'], row['label']) == (noise, label) for row in rows])
                    assert take.any()
                    means.append(float(features['signed_gap_hz'][take,d].mean()))
                np.testing.assert_allclose(means, metric['signed_gap_by_class_noise'], rtol=1e-10, atol=1e-10)
                assert equal(rank_rho(means, human_means), metric['condition_C_spearman'])
                xc = np.array([features['signed_gap_hz'][native_image[key],d].mean() for key in matched])
                assert equal(rank_rho(xc, yc), metric['image_C_spearman'])
                xr, yr = xc.copy(), yc.copy()
                for group in set(image_conditions):
                    condition_mask = np.array([g == group for g in image_conditions])
                    xr[condition_mask] -= xc[condition_mask].mean(); yr[condition_mask] -= yc[condition_mask].mean()
                assert equal(rank_rho(xr, yr), metric['within_class_noise_image_C_spearman'])
                if result['grouping'] == 'source':
                    source_rhos[d].append(metric['image_C_spearman'])
            context_count += 1
        assert context_count == 10
        tasks[task] = dict(native_paths=len(rows), selected_metadata_only_paths=len(indices),
            independently_checked_causal_rate_samples=checked_samples, TRAIN_contexts_recomputed=context_count,
            original_choice_gap_all_paths_verified=True,
            mean_source_TRAIN_image_C_rho=[float(np.mean(v)) for v in source_rhos],
            source_TRAIN_folds_with_lower_image_C_rho_at_100ms=sum(a < b for a,b in zip(source_rhos[1],source_rhos[0])),
            source_TRAIN_folds_with_lower_image_C_rho_at_250ms=sum(a < b for a,b in zip(source_rhos[2],source_rhos[0])),
            native_identity=state['entry']['snn_case_identity'], locked_candidate=state['entry']['locked_candidate'])
    all_lower = all(t['source_TRAIN_folds_with_lower_image_C_rho_at_100ms'] == 5
                    and t['source_TRAIN_folds_with_lower_image_C_rho_at_250ms'] == 5 for t in tasks.values())
    value = dict(schema='independent_current_postdecision_information_review_v1', status='verified_descriptive_only',
        comparison=dict(path=str(report_path), sha256=sha(report_path)), tasks=tasks,
        existing_causal_rate_implementation_replayed=True, independent_human_GRID_means_verified=True,
        code_sha256=sha(__file__), new_fits=0, held_outcomes_evaluated=False, parameters_selected=False,
        no_new_neural_trials=True, acceptance_changed=False, human_fit_accepted=False, goal_complete=False,
        interpretation=('Both fixed-delay raw-gap scores have lower image-level TRAIN rank association in every source fold. ' if all_lower else 'Descriptive score relationships differ across delays. ')
            +'No delayed confidence calibration/validation was fitted; this is not a rejection of all post-decisional confidence mechanisms.')
    output.parent.mkdir(parents=True, exist_ok=True); write(output, value)
    return value


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); result=review(args.comparison,args.output)
    print(json.dumps(dict(status=result['status'], tasks=result['tasks'])))
