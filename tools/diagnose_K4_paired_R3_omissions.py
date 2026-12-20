"""Read-only source_0 TRAIN native omission audit; no human outcomes or fitting."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import hashlib, json, sys, time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from decision.readout import causal_rates
from behavioral.research.case_locked_readout import apply_policy

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))

def bound(spec):
    assert sha(spec['path']) == spec['sha256'], 'Input binding changed'
    return read(spec['path'])

def main():
    cpu, tick = time.process_time(), time.monotonic()
    source = ROOT.parent/'work/kaggle_parallel_vision/goal34-incumbent-repeat-compare-20261105t091334z/paired_R3_choice_review_01/comparison.json'
    output = ROOT.parent/'work/pooled_human_fit_20261105_v35/K4_omission_diagnosis_02'
    output.mkdir(exist_ok=False)
    audit = read(source)
    assert audit['status'] == 'verified' and not audit['held_human_outcomes_read']
    reg = bound(audit['registration'])
    parent = bound(audit['parent_measurement'])
    variance = bound(audit['variance_parent_measurement'])
    objective = bound(parent['registration'])
    protocol = bound(objective['protocol'])
    fold = protocol['tasks']['4class']['folds']['source'][0]
    ids = set(fold['train_ids'])
    assert len(ids) == 112 and fold['train_signature'] == audit['original_TRAIN_signature']
    classes = protocol['tasks']['4class']['classes']
    refbank = bound(audit['reference_R10_bank'])
    ref = next(j for j in refbank['jobs'] if j['task'] == '4class')
    endpoints = dict(audit['union_endpoints'], reference=dict(path=ref['endpoint_path'], sha256=ref['endpoint_sha256']))
    groups = {}
    for condition, spec in endpoints.items():
        assert sha(spec['path']) == spec['sha256']
        rows = [r for line in Path(spec['path']).open(encoding='utf-8')
                if (r := json.loads(line))['source_id'] in ids and r['repeat'] in (0, 1, 2)]
        assert len(rows) == 1680
        assert len({(r['index'], r['repeat']) for r in rows}) == len(rows)
        groups[condition] = rows
    omissions = {c: [r for r in rows if r['timeout']] for c, rows in groups.items()}
    focus = {r['index'] for rows in omissions.values() for r in rows}
    assert focus
    banks = [bound(audit['native_bank']), bound(parent['native_bank']),
             bound(variance['native_bank']), refbank]
    inventories = {}
    for bank in banks:
        root = (Path(bank['terminal_state']['path']).parent if 'terminal_state' in bank
                else Path(audit['reference_R10_bank']['path']).parent.parent)
        for path in (root/'artifact_inventory').glob('*.json'):
            inv = read(path)
            assert inv['backup_complete'] and inv['version_number'] == 1
            inventories[inv['ref']] = (path, inv)
    used = {}
    def artifact(row, name):
        physical = row['physical_native_path']
        path, inv = inventories[physical['ref']]
        canonical = f"human_outputs/batches/batch_{physical['batch']:04d}/{name}"
        item = next(x for x in inv['files'] if x['name'] == canonical)
        local = Path(item['local_path']).resolve()
        assert local.is_relative_to(Path(inv['local_directory']).resolve())
        assert item['backup_status'] in ('downloaded', 'verified')
        assert local.stat().st_size == item['downloaded_bytes'] and sha(local) == item['sha256']
        used[str(path)] = bind(path)
        used[str(local)] = dict(path=str(local), sha256=item['sha256'], canonical=canonical)
        return local
    policy = dict(rule='gated_sustained_same_winner', threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=0.)
    details, traces = [], {}
    clock_ref = None
    for condition, rows in groups.items():
        for row in rows:
            if row['index'] not in focus:
                continue
            p = row['physical_native_path']; slot = p['slot']
            meta = read(artifact(row, 'batch.json'))
            assert meta['items'][slot]['index'] == row['index']
            assert meta['items'][slot]['source_id'] in ids
            assert meta['items'][slot]['repeat'] == row['repeat']
            assert meta['native_seed'] == p['seed']
            assert meta['decision_readout_policy'] == policy
            with np.load(artifact(row, 'activity.npz'), allow_pickle=False) as raw:
                counts = raw['pool_counts'][slot:slot+1].copy()
                clock = raw['time_ms'].copy()
                evidence = raw['input_evidence'][slot].copy()
                gain = float(raw['gain_hz'])
            if clock_ref is None: clock_ref = clock
            assert np.array_equal(clock, clock_ref) and counts.shape == (1, 4, 30000)
            rates = causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50.)
            decoded = apply_policy(rates, clock, policy, window_ms=1000.)
            assert int(decoded['choice'][0]) == row['choice']
            assert bool(decoded['timeout'][0]) == row['timeout'] and bool(decoded['tie'][0]) == row['tie']
            order = np.sort(rates[0], axis=0)
            largest, runner = order[-1], order[-2]
            winner = np.argmax(rates[0], axis=0)
            eligible = (largest > 20) & (largest-runner > 0) & (clock >= 50)
            restart = np.ones(len(clock), dtype=bool)
            restart[1:] = (~eligible[:-1]) | (winner[1:] != winner[:-1])
            starts = np.maximum.accumulate(np.where((~eligible) | restart, np.arange(len(clock)), 0))
            elapsed = clock-clock[starts]
            longest = float(np.max(np.where(eligible, elapsed, 0)))
            input_rates = evidence*gain
            boundaries = np.asarray(meta['bin_boundaries_ms'])
            widths = np.diff(boundaries)
            mean = (input_rates*widths[:, None]).sum(axis=0)/1000.
            assert np.allclose(mean, row['input_mean_hz'], rtol=0, atol=1e-8)
            name = f"{condition}_i{row['index']}_r{row['repeat']}"
            traces[name+'_rates_1ms_hz'] = rates[0, :, ::10]
            traces[name+'_input_30bins_hz'] = input_rates
            a = float(meta['circuit_parameters'].get('sensory_event_scale', 1.))
            record = dict(condition=condition, endpoint=row, class_name=classes[row['label']],
                input_event_multiplier=a, mean_input_hz=mean.tolist(),
                mean_effective_event_drive=(mean*a).tolist(),
                input_max_bin_hz=float(input_rates.max()), zero_input_bins=int(np.sum(np.all(input_rates == 0, axis=1))),
                max_population_rate_hz=float(largest.max()),
                population_peak_rates_hz=rates[0].max(axis=1).tolist(),
                longest_above_threshold_same_winner_ms=longest,
                first_above_threshold_ms=float(clock[np.flatnonzero(eligible)[0]]) if eligible.any() else None,
                eligible_fraction=float(eligible.mean()),
                eligible_fraction_during_evidence=float(eligible[(clock >= 50) & (clock < 1050)].mean()),
                winner_switches_during_evidence=int(np.sum(winner[501:10500] != winner[500:10499])),
                weak_activity_omission=bool(row['timeout'] and largest.max() <= 20),
                insufficient_dwell_omission=bool(row['timeout'] and largest.max() > 20 and longest < 50),
                downsampled_trace_key=name)
            details.append(record)
    traces['time_ms_1ms'] = clock_ref[::10]
    traces['input_bin_boundaries_ms'] = boundaries
    trace_path = output/'native_trace_subsets.npz'
    np.savez_compressed(trace_path, **traces)
    omission_summary = {}
    for condition, rows in omissions.items():
        omission_summary[condition] = dict(paths=len(rows), fraction=len(rows)/1680,
            unique_indices=sorted({r['index'] for r in rows}),
            source_counts=dict(Counter(r['source_id'] for r in rows)),
            class_counts=dict(Counter(classes[r['label']] for r in rows)),
            noise_counts=dict(Counter(str(r['noise_level']) for r in rows)),
            repeat_counts=dict(Counter(str(r['repeat']) for r in rows)))
    pairs = []
    for idx in sorted(focus):
        local = [r for r in details if r['endpoint']['index'] == idx]
        pairs.append(dict(index=idx, source_id=local[0]['endpoint']['source_id'], noise_level=local[0]['endpoint']['noise_level'],
            conditions={c: [dict(repeat=r['endpoint']['repeat'], choice=r['endpoint']['choice'], timeout=r['endpoint']['timeout'],
                longest_same_winner_ms=r['longest_above_threshold_same_winner_ms'],
                peak_hz=r['max_population_rate_hz'], mean_input_hz=r['mean_input_hz']) for r in local if r['condition']==c]
                for c in groups}))
    result = dict(schema='K4_source0_TRAIN_paired_R3_omission_diagnosis_v1',
        status='verified_saved_native_diagnostic_no_fitting', recorded_at=datetime.now(timezone.utc).isoformat(),
        review=bind(source), original_protocol=objective['protocol'], original_TRAIN_signature=fold['train_signature'],
        actual_ownTRAIN_paths_per_condition=1680, fixed_policy=policy,
        omission_summary=omission_summary, focus_image_count=len(focus), inspected_actual_paths=len(details),
        paired_by_image=pairs, inspected_paths=details, input_bindings=list(used.values()),
        trace_subsets=bind(trace_path), new_native_paths=0, new_observer_fits=0,
        human_outcome_rows_read=0, held_human_outcomes_read=False, threshold_or_model_selected=False,
        human_fit_accepted=False, goal_complete=False,
        source_sha256=sha(__file__), actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    (output/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(dict(status=result['status'], omissions=omission_summary, inspected_actual_paths=len(details),
        report=str(output/'report.json'), actual_process_seconds=result['actual_process_seconds'])))

if __name__ == '__main__': main()
