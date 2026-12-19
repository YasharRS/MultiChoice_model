"""Independent read-only raw, identity, reader and endpoint audit of saved R10."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime
import argparse
import json
import math
import sys
import time

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def independent_decode(counts):
    """Direct integer causal qualification runs, without the campaign decoder."""
    rate = np.cumsum(counts, axis=-1, dtype=np.int32)
    rate[:, :, 1950:] -= rate[:, :, :-1950].copy()
    winner = rate.argmax(axis=1).astype(np.int16)
    largest = np.take_along_axis(rate, winner[:, None, :], axis=1)[:, 0]
    np.put_along_axis(rate, winner[:, None, :], -1, axis=1)
    runner = rate.max(axis=1)
    del rate
    valid = (largest > 468) & ((largest - runner) > 23)
    reset = ~valid
    reset[:, 0] = True
    reset[:, 1:] |= (~valid[:, :-1]) | (winner[:, 1:] != winner[:, :-1])
    ticks = np.arange(30000, dtype=np.int32)[None, :]
    start = np.maximum.accumulate(np.where(reset, ticks, 0), axis=1)
    start = np.maximum(start, 500)
    qualified = valid & ((ticks - start) >= 120)
    found = qualified.any(axis=1)
    at = qualified.argmax(axis=1)
    rows = np.arange(len(counts))
    choice = np.where(found, winner[rows, at], -1)
    latency = np.where(found, (at - 500) * .1, np.nan)
    pre = valid[:, :500].any(axis=1)
    C = np.full(len(counts), np.nan)
    for slot in np.flatnonzero(found):
        t = at[slot]
        fifty = counts[slot, :, max(0, t - 499):t + 1].sum(axis=1)
        order = np.argsort(fifty)
        if order[-1] == choice[slot] and fifty[order[-1]] > fifty[order[-2]]:
            gap = (fifty[order[-1]] - fifty[order[-2]]) / 24.
            C[slot] = 100 * expit(-1.794380846213048 + 1.000003750981468 * np.log1p(gap))
    return dict(choice=choice, neural_latency_ms=latency, timeout=~found,
                pre_stimulus_crossing=pre, confidence_fixed50=C)


def endpoint_metrics(a, ref, mask=None):
    mask = np.ones(len(a['choice']), bool) if mask is None else mask
    ids = a['image_indices_0'][mask]
    choice = a['choice'][mask]; latency = a['neural_latency_ms'][mask]
    confidence = a['confidence_fixed50'][mask]
    labels = ref['4class__labels'][ids]; noise = ref['4class__noise'][ids]
    C1 = ref['4class__confidence_C1_mask'][ids]
    human = ref['4class__human_accuracy'].reshape(-1) * 100
    humanDT = ref['4class__human_DT_s'].reshape(-1)
    humanC = ref['4class__human_confidence'].reshape(-1)
    acc = []; DT = []; C = []; choices = []; defined_counts = []
    for c in range(4):
        for level in (68, 74, 80, 86, 92):
            keep = (labels == c) & (noise == level)
            acc.append(np.mean(choice[keep] == c) * 100)
            response = keep & (choice >= 0)
            DT.append(np.mean(latency[response] / 1000 + .40484409904298024))
            ok = keep & C1 & np.isfinite(confidence)
            C.append(confidence[ok].mean()); defined_counts.append(ok.sum())
            choices.append([np.mean(choice[keep] == option) for option in (0, 1, 2, 3, -1)])
    acc = np.array(acc); DT = np.array(DT); C = np.array(C); choices = np.array(choices)
    hchoices = np.pad(ref['4class__human_choice'], ((0, 0), (0, 1)))
    middle = (choices + hchoices) / 2
    jsd = np.zeros(20)
    for p in (choices, hchoices):
        ratio = np.divide(p, middle, out=np.ones_like(p), where=p > 0)
        jsd += .5 * np.sum(p * np.log2(ratio), axis=1)
    return dict(accuracy_percent=100 * np.mean(choice == labels),
        class_recalls=[np.mean(choice[labels == c] == c) for c in range(4)],
        accuracy_MAE_pp=np.abs(acc - human).mean(), DT_MAE_ms=np.abs(DT - humanDT).mean() * 1000,
        confidence_MAE_points=np.abs(C - humanC).mean(), response_fraction=np.mean(choice >= 0),
        confidence_C1_coverage=np.sum(C1 & np.isfinite(confidence)) / C1.sum(),
        choice_JSD_bits=jsd.mean(), max_response_bias=np.max(np.abs(choices.mean(axis=0) - hchoices.mean(axis=0))),
        tie_fraction=np.mean(a['tie'][mask]), timeout_fraction=np.mean(a['timeout'][mask]),
        pre_stimulus_crossings=int(a['pre_stimulus_crossing'][mask].sum()),
        cell_accuracy_percent=acc, cell_DT_s=DT, cell_confidence=C,
        cell_confidence_defined_count=defined_counts, cell_choice=choices)


def audit(extracted, output):
    started = time.monotonic(); extracted = Path(extracted).resolve(); output = Path(output).resolve()
    roots = list(extracted.rglob('pre_run_lock_receipt.json'))
    if len(roots) != 1:
        raise ValueError('Expected exactly one authoritative R10 result root')
    run = roots[0].parent; payload = run / 'payload'
    p = read(payload / 'protocol.json')
    local = read(HERE / 'protocol.json')
    assert p == local
    psha = digest(payload / 'protocol.json')
    assert psha == digest(HERE / 'protocol.json')
    lock = read(run / 'pre_run_lock_receipt.json')
    assert lock['protocol'] == p and lock['identity']['protocol_sha256'] == psha
    for group, folder in [('source_members_sha256', 'native_source'), ('reference_sha256', 'reference'), ('code_sha256', 'code')]:
        for name, expected in p['locks'][group].items():
            assert digest(payload / folder / name) == expected, name
    assert digest(payload / 'native_source/run_registration.json') == p['locks']['source_registration_sha256']
    assert digest(payload / 'policy/acceptance_policy.json') == p['policy']['goal_sha256']
    bundle = read(payload / 'bundle_manifest.json')
    for name, expected in bundle['files'].items():
        assert digest(payload / name) == expected['sha256'], name
    manifest_paths = list((run / 'native_engine').rglob('dataset_manifest.json'))
    assert len(manifest_paths) == 1
    dataset = manifest_paths[0].parent; m = read(manifest_paths[0])
    assert m['status'] == 'complete_verified'
    assert m['image_indices'] == list(range(720)) and m['repeat_ids'] == list(range(10))
    assert m['parameters'] == p['native_parameters'] and m['mu0'] == p['mu0'] == 4.
    assert m['seed_base'] == p['seed_base'] == 40000000
    assert m['source_manifest_sha256'] == p['locks']['source_registration_sha256']
    assert m['engine_identity']['runtime_module_sha256'] == p['locks']['code_sha256']['native_session.py']
    assert m['source_commit'] == '2e50fdf21b609fc3668b2eb6e2a3c6c4a34c5171'
    assert m['config']['total_neurons'] == 4000 and m['pool_size'] == 480
    assert m['config']['dt_ms'] == .1 and m['config']['duration_ms'] == 3000.
    assert len(m['batches']) == 60 and len({(r['repeat'], r['batch']) for r in m['batches']}) == 60
    assert datetime.fromisoformat(lock['locked_before_native_at_utc']) <= datetime.fromisoformat(m['created_at_utc'])
    assert datetime.fromisoformat(p['locked_at_utc']) <= datetime.fromisoformat(lock['locked_before_native_at_utc'])
    pooled = run / 'r10_4class/pooled'; report = read(pooled / 'report.json'); summary = read(pooled / 'summary.json')
    a = load(pooled / report['arrays_file']); ref = load(payload / 'reference/aggregate_reference.npz')
    assert digest(pooled / report['arrays_file']) == report['arrays_sha256']
    assert report['readout'] == p['readout'] and report['fixed_DT_offset_s'] == p['fixed_DT_offset_s']
    assert report['frozen_confidence_window_ms'] == 50
    assert not report['confidence_mapping_refitted'] and not report['DT_offset_refitted'] and not report['readout_refitted']
    assert len(a['choice']) == 7200
    pairs = list(zip(a['repeat_ids'], a['image_indices_0']))
    assert len(set(pairs)) == 7200 and set(pairs) == {(r, i) for r in range(10) for i in range(720)}
    row_lookup = {tuple(map(int, pair)): j for j, pair in enumerate(pairs)}
    cap = load(payload / 'native_source/inputs/4class.npz')
    observations = np.rint(np.linspace(50., 550., 31) / .1).astype(np.int64)
    edges = observations + int(np.diff(observations).max())
    widths_seconds = np.diff(observations) * .1 / 1000
    model_bins = cap['unit_first_event_by_bin'].cumsum(axis=1, dtype=np.int64).astype(float)
    model_bins -= model_bins.max(axis=2, keepdims=True)
    model_bins = np.exp(model_bins); model_bins /= model_bins.sum(axis=2, keepdims=True)
    model_bins = float(cap['task_output_unit_gain']) * 4. * cap['unit_first_event_by_bin'].sum(axis=2)[:, :, None] * model_bins / widths_seconds[None, :, None]
    batches = []
    for b in range(6):
        ids = ([-1] * 40 + list(range(88))) if b == 0 else list(range(88 + (b - 1) * 128, min(720, 88 + b * 128)))
        phases = (['background'] * 20 + ['preferred'] * 20 + ['data'] * 88) if b == 0 else ['data'] * len(ids)
        phases += ['padding'] * (128 - len(ids)); ids += [-1] * (128 - len(ids))
        bins = model_bins[np.maximum(ids, 0)].copy(); bins[np.array(ids) < 0] = 0
        if b == 0:
            bins[20:40] = 40.
            for j in range(20):
                bins[20 + j, :, j % 4] = 240.
        schedule = np.zeros((30000, 128, 4))
        for t, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
            schedule[left:right] = bins[:, t]
        h = sha256(json.dumps(dict(dt_ms=.1, shape=list(schedule.shape)), sort_keys=True).encode())
        h.update(schedule.astype('<f8', copy=False).tobytes(order='C'))
        batches.append(dict(ids=np.array(ids), phase=np.array(phases), bins=bins, schedule_sha256=h.hexdigest()))
        del schedule
    raw_receipts = []; controls = []; count_bounds = []
    max_C_error = 0.; max_input_rate_platform_difference = 0.
    compile_receipt_paths = list((run / 'native_engine/_compile_receipts').rglob('compile_receipt.json'))
    assert len(compile_receipt_paths) == 1
    compile_path = compile_receipt_paths[0]; compile_receipt = read(compile_path)
    compile_hash = digest(compile_path)
    for receipt in m['batches']:
        r = int(receipt['repeat']); b = int(receipt['batch']); batch = batches[b]
        assert receipt['seed'] == 40000000 + r * 100003 + b * 101
        assert receipt['seed'] == receipt['compiled_executable_reported_seed']
        path = dataset / receipt['raw_file']; assert digest(path) == receipt['raw_sha256']
        raw = load(path); counts = raw['pool_counts']
        assert counts.shape == (128, 4, 30000) and counts.dtype == np.uint16
        assert counts.max() <= 480
        assert int(raw['seed']) == receipt['seed'] == int(raw['compiled_executable_reported_seed'])
        assert int(raw['repeat']) == r and float(raw['mu0']) == 4.
        assert json.loads(raw['parameters_json'].item()) == p['native_parameters']
        assert raw['compile_receipt_sha256'].item() == compile_hash
        assert raw['executable_sha256'].item() == compile_receipt['executable_sha256']
        # Linux/Windows exp can differ in subnormal option-rate digits. Match
        # the physical formula numerically, then hash the exact archived bins
        # after reconstructing their full causal schedule byte for byte.
        if 'saved_schedule_sha256' not in batch:
            saved_bins = raw['input_bin_rates_hz']
            schedule = np.zeros((30000, 128, 4))
            for t, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
                schedule[left:right] = saved_bins[:, t]
            h = sha256(json.dumps(dict(dt_ms=.1, shape=list(schedule.shape)), sort_keys=True).encode())
            h.update(schedule.astype('<f8', copy=False).tobytes(order='C'))
            batch['saved_schedule_sha256'] = h.hexdigest()
            batch['saved_bins'] = saved_bins.copy()
            del schedule
        np.testing.assert_array_equal(raw['input_bin_rates_hz'], batch['saved_bins'])
        assert raw['input_schedule_sha256'].item() == receipt['input_sha256'] == batch['saved_schedule_sha256']
        np.testing.assert_array_equal(raw['image_indices_0'], batch['ids'])
        np.testing.assert_array_equal(raw['phase'], batch['phase'])
        np.testing.assert_array_equal(raw['input_rate_tick_edges'], edges)
        np.testing.assert_allclose(raw['input_bin_rates_hz'], batch['bins'], rtol=2e-15, atol=3e-13)
        max_input_rate_platform_difference = max(max_input_rate_platform_difference,
            float(np.max(np.abs(raw['input_bin_rates_hz'] - batch['bins']))))
        np.testing.assert_allclose(raw['time_ms'], np.arange(30000) * .1, atol=1e-9, rtol=0)
        decoded = independent_decode(counts)
        keep = batch['phase'] == 'data'
        ix = np.array([row_lookup[r, int(i)] for i in batch['ids'][keep]])
        for key in ('choice', 'timeout', 'pre_stimulus_crossing'):
            np.testing.assert_array_equal(decoded[key][keep], a[key][ix])
        np.testing.assert_allclose(decoded['neural_latency_ms'][keep], a['neural_latency_ms'][ix], atol=1e-12, rtol=0, equal_nan=True)
        np.testing.assert_allclose(decoded['confidence_fixed50'][keep], a['confidence_fixed50'][ix], atol=1e-12, rtol=0, equal_nan=True)
        if np.isfinite(decoded['confidence_fixed50'][keep]).any():
            max_C_error = max(max_C_error, float(np.nanmax(np.abs(decoded['confidence_fixed50'][keep] - a['confidence_fixed50'][ix]))))
        if b == 0:
            bg = batch['phase'] == 'background'; pref = batch['phase'] == 'preferred'
            preferred_correct = decoded['choice'][pref] == np.arange(20) % 4
            recalls = [preferred_correct[np.arange(20) % 4 == c].mean() for c in range(4)]
            background_decisions = int(np.sum(decoded['choice'][bg] >= 0))
            preferred_unique = np.mean(decoded['choice'][pref] >= 0)
            passed = background_decisions <= 1 and preferred_unique >= .5 and preferred_correct.mean() > .25 and min(recalls) > 0
            controls.append(dict(repeat=r, background_decisions=background_decisions,
                preferred_accuracy_percent=preferred_correct.mean() * 100, preferred_unique_fraction=preferred_unique,
                preferred_class_recall=recalls, controls_pass=bool(passed)))
        raw_receipts.append(dict(repeat=r, batch=b, raw_sha256=receipt['raw_sha256'], seed=receipt['seed'], runtime_s=receipt['runtime_s']))
        count_bounds.append(int(counts.max()))
        print('AUDITED_R10_RAW', r, b, flush=True)
    metrics = endpoint_metrics(a, ref)
    for key in ('accuracy_MAE_pp', 'DT_MAE_ms', 'confidence_MAE_points', 'response_fraction', 'confidence_C1_coverage'):
        np.testing.assert_allclose(metrics[key], summary[key], atol=2e-12, rtol=0)
    for key in ('cell_accuracy_percent', 'cell_DT_s', 'cell_confidence', 'cell_confidence_defined_count', 'cell_choice'):
        np.testing.assert_allclose(metrics[key], a[key], atol=2e-12, rtol=0)
    ids = [row['repeat'] for row in report['per_repeat_metrics']]
    if any(type(r) is not int for r in ids) or sorted(ids) != m['repeat_ids']:
        raise ValueError('Repeat metrics must cover the actual repeats exactly once')
    per_repeat = []
    for r in range(10):
        rm = endpoint_metrics(a, ref, a['repeat_ids'] == r)
        report_row = next(x for x in report['per_repeat_metrics'] if x['repeat'] == r)
        for key in ('accuracy_MAE_pp', 'DT_MAE_ms', 'confidence_MAE_points', 'response_fraction', 'confidence_C1_coverage'):
            np.testing.assert_allclose(rm[key], report_row[key], atol=2e-12, rtol=0)
        control = next(x for x in controls if x['repeat'] == r)
        technical = bool(control['controls_pass'] and rm['response_fraction'] >= .95 and rm['confidence_C1_coverage'] >= .95 and rm['pre_stimulus_crossings'] == 0)
        technical = technical and bool(rm['accuracy_percent'] > 25 and min(rm['class_recalls']) > 0)
        assert technical == report_row['eligible']
        per_repeat.append(dict(repeat=r, technical_pass=technical, **rm))
    endpoints = np.array([[x['cell_accuracy_percent'], x['cell_DT_s'], x['cell_confidence']] for x in per_repeat])
    np.testing.assert_allclose(endpoints, a['per_repeat_cell_endpoints'], rtol=0, atol=2e-12)
    np.testing.assert_allclose(endpoints.std(axis=0, ddof=1) / np.sqrt(10), a['neural_repeat_SEM'], rtol=0, atol=2e-12)
    prior_path = ROOT / 'output/unit_local_joint_refit_20261121_01/4class/joint/evaluation_arrays.npz'
    prior = load(prior_path); prior_metrics = endpoint_metrics(prior, ref)
    guard_comparison = {k: dict(previous_R3=prior_metrics[k], fresh_R10=metrics[k], difference=metrics[k] - prior_metrics[k])
        for k in ('choice_JSD_bits', 'max_response_bias', 'tie_fraction', 'timeout_fraction')}
    numerical_pass = bool(metrics['accuracy_MAE_pp'] <= p['policy']['choice_MAE_pp_max'] and metrics['DT_MAE_ms'] <= p['policy']['DT_MAE_ms_max'])
    result = dict(status='passed_independent_identity_raw_reader_endpoint_audit', new_native_runs=0,
        protocol_sha256=psha, source_commit=p['source_commit'], readout=p['readout'], mu0=p['mu0'],
        native_parameters=p['native_parameters'], fixed_confidence_mapping=p['confidence_mapping'], fixed_DT_offset_s=p['fixed_DT_offset_s'],
        actual_repeats=10, actual_native_trials=7200, actual_native_batches=60, images=720,
        all_source_reference_code_policy_hashes_verified=True, prelock_before_native_verified=True,
        all60_raw_hashes_and_runtime_seeds_verified=True, independent_raw_decoder_verified_all7200_decisions=True,
        independent_raw_confidence_verified_all7200_paths=True, raw_confidence_max_difference=max_C_error,
        input_rates_max_platform_difference_hz=max_input_rate_platform_difference,
        input_schedule_hash_method='Exact full schedule reconstructed from archived float64 bins; mathematical causal Softmax independently verified within floating-point tolerance.',
        pooled_metrics_independently_recomputed=metrics, actual_repeat_uncertainty_verified=True,
        per_repeat=per_repeat, controls=controls, raw_receipts=raw_receipts,
        native_count_max=max(count_bounds), numerical_primary_bounds_pass=numerical_pass,
        all_repeat_technical_guards_pass=all(x['technical_pass'] for x in per_repeat),
        guard_comparison_to_training_R3=guard_comparison,
        guard_comparison_note='Fresh R10 and previous R3 have distinct neural seeds. Do not describe their neural repeats as paired.',
        confidence_secondary_bound_pass=metrics['confidence_MAE_points'] <= p['policy']['confidence_MAE_points_target'],
        task_acceptance_scope='Four-class task only; same filtered human cohort. Whole-project three-and-four-class acceptance not asserted.',
        elapsed_s=time.monotonic() - started, result_root=run,
        whole_project_fit_accepted=False)
    write(output / 'independent_raw_and_endpoint_audit.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--extracted', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=HERE / 'qa_final')
    args = parser.parse_args()
    try:
        result = audit(args.extracted, args.output)
        print(json.dumps({k: clean(result[k]) for k in ('status', 'actual_repeats', 'actual_native_trials', 'numerical_primary_bounds_pass', 'all_repeat_technical_guards_pass', 'pooled_metrics_independently_recomputed', 'guard_comparison_to_training_R3', 'elapsed_s')}, indent=2), flush=True)
    except Exception as exc:
        write(args.output / 'audit_failure.json', dict(status='failed', error_type=type(exc).__name__, message=str(exc)))
        raise
