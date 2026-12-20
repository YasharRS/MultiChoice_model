"""Prelocked, fresh four-class full-corpus R10 confirmation; never fits a reader.

The native session saves all sixty original batches. Fixed decoding is performed
one actual repeat at a time to bound host memory; lightweight decoded paths are
then pooled with the original metric helpers. A repeat view is never counted as
an additional neural run.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import traceback

import numpy as np

SOURCE_COMMIT = '2e50fdf21b609fc3668b2eb6e2a3c6c4a34c5171'
READOUT = dict(family='causal_same_winner', window_ms=195., threshold_hz=5., gap_hz=.25, dwell_ms=12.)
SIGMOID = dict(kind='sigmoid', intercept=-1.794380846213048, slope=1.000003750981468)
DT_OFFSET = .40484409904298024
REPEATS = list(range(10))
IMAGES = list(range(720))
SEED_BASE = 40000000
REFERENCE_FILES = ('aggregate_reference.npz', 'evaluation_parameters.json',
                   'frozen_confidence_maps.json', 'readout_protocol.json', 'frozen_invariants.json')
CODE_FILES = ('r10_driver.py', 'native_session.py', 'campaign_analysis.py', 'readout.py',
              'local_readout.py', 'evaluation_helpers.py', 'joint_helpers.py')
PRIMARY_BOUNDS = dict(choice_MAE_pp_max=6.138055280236431, DT_MAE_ms_max=104.53799040460847)
POLICY_SHA256 = '79e3b7c73a6ac1b2bc2e6cd76dffa107dc7f5081effa44927a8328d17562fab9'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def _locked_files(folder, pins, required):
    folder = Path(folder).resolve()
    if not set(required).issubset(pins):
        raise ValueError('Missing mandatory locked files: ' + str(sorted(set(required) - set(pins))))
    for name, expected in pins.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or digest(path) != expected:
            raise ValueError('Locked file hash mismatch: ' + name)


def validate_circuit(p, spec):
    if p['native_parameters'] != spec['baseline_parameters'] or p['mu0'] != spec['baseline_mu0']:
        raise ValueError('Circuit parameters or mu0 differ from the frozen selected four-class model')


def validate_protocol(source, reference, protocol_path, code_dir=None):
    """Validate every frozen scientific dependency before constructing Brian."""
    source = Path(source); reference = Path(reference)
    p = read(protocol_path)
    expected = dict(schema='prelocked_fourclass_R10_v1', task='4class', source_commit=SOURCE_COMMIT,
                    images=720, image_indices=IMAGES, repeat_ids=REPEATS, seed_base=SEED_BASE,
                    readout=READOUT, fixed_DT_offset_s=DT_OFFSET, confidence_window_ms=50)
    if any(p.get(k) != v for k, v in expected.items()):
        raise ValueError('The prelocked full720/R10/readout/timing/seed protocol changed')
    locked = datetime.fromisoformat(p['locked_at_utc'].replace('Z', '+00:00'))
    if locked.tzinfo is None or locked > datetime.now(timezone.utc):
        raise ValueError('A pre-run UTC locking timestamp is required')
    lock = p['locks']
    if digest(source / 'run_registration.json') != lock['source_registration_sha256']:
        raise ValueError('Native source registration hash differs')
    reg = read(source / 'run_registration.json')
    if reg['source_commit'] != SOURCE_COMMIT or reg['source_members_sha256'] != lock['source_members_sha256']:
        raise ValueError('Native source identity differs')
    _locked_files(source, lock['source_members_sha256'], [])
    _locked_files(reference, lock['reference_sha256'], REFERENCE_FILES)
    _locked_files(Path(code_dir or Path(__file__).parent), lock['code_sha256'], CODE_FILES)
    spec = read(reference / 'evaluation_parameters.json')['4class']
    mapping = read(reference / 'frozen_confidence_maps.json')['4class']
    validate_circuit(p, spec)
    if mapping != p['confidence_mapping'] or any(mapping.get(k) != v for k, v in SIGMOID.items()):
        raise ValueError('The fixed confidence sigmoid changed')
    if spec['fixed_DT_offset_s'] != DT_OFFSET:
        raise ValueError('The fixed empirical DT offset changed')
    for k, v in PRIMARY_BOUNDS.items():
        if not math.isclose(p['policy'][k], v, rel_tol=0., abs_tol=2e-14):
            raise ValueError('Acceptance margin differs: ' + k)
    if p['policy'].get('policy_id') != 'filtered_native_Wang_fit_stop_20261121_v3_2_ttest_diagnostic':
        raise ValueError('Wrong approved acceptance policy')
    if p['policy'].get('goal_sha256') != POLICY_SHA256:
        raise ValueError('Approved acceptance policy hash differs')
    policy_path = Path(protocol_path).parent / 'policy' / 'acceptance_policy.json'
    if not policy_path.is_file() or digest(policy_path) != POLICY_SHA256:
        raise ValueError('Approved acceptance policy snapshot is absent or changed')
    with np.load(reference / 'aggregate_reference.npz', allow_pickle=False) as z:
        labels = z['4class__labels']; noise = z['4class__noise']
        if len(labels) != 720 or sum(z['4class__confidence_C1_mask']) != 558:
            raise ValueError('Canonical all720 image/C1 support differs')
        if any(np.sum((labels == c) & (noise == n)) != 36 for c in range(4) for n in (68, 74, 80, 86, 92)):
            raise ValueError('Expected twenty class by noise cells of36 images')
    return p


def validate_dataset(dataset, protocol):
    """Validate fresh repeat coverage, executable RNG receipts and fixed model."""
    from native_session import batches_for, native_seed
    m = read(Path(dataset) / 'dataset_manifest.json')
    if (m['status'] != 'complete_verified' or m['task'] != '4class' or m['repeat_ids'] != REPEATS
            or m['image_indices'] != IMAGES or m['seed_base'] != SEED_BASE
            or m['parameters'] != protocol['native_parameters'] or m['mu0'] != protocol['mu0']
            or m['source_commit'] != SOURCE_COMMIT or m['pool_size'] != 480
            or m['source_manifest_sha256'] != protocol['locks']['source_registration_sha256']):
        raise ValueError('Native confirmation identity, complete coverage or fixed parameters differ')
    cfg = m['config']
    if any(cfg[k] != v for k, v in dict(total_neurons=4000, dt_ms=.1, duration_ms=3000., stim_on_ms=50., stim_off_ms=566.7).items()):
        raise ValueError('The full4000 neuron physical model/clock/gate differs')
    if m.get('engine_identity', {}).get('runtime_module_sha256') != protocol['locks']['code_sha256']['native_session.py']:
        raise ValueError('Native engine module differs from the prelocked code')
    batches = batches_for(IMAGES)
    expected = {(r, b) for r in REPEATS for b in range(len(batches))}
    actual = [(x['repeat'], x['batch']) for x in m['batches']]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('Missing or duplicate actual native batches; R10 cannot be fabricated from R3')
    for receipt in m['batches']:
        seed = native_seed(SEED_BASE, receipt['repeat'], receipt['batch'])
        if receipt['seed'] != seed or receipt['compiled_executable_reported_seed'] != seed:
            raise ValueError('Wrong actual executable RNG seed')
        path = Path(dataset) / receipt['raw_file']
        if not path.resolve().is_relative_to(Path(dataset).resolve()) or digest(path) != receipt['raw_sha256']:
            raise ValueError('Original raw native count hash differs')
    return m


def _repeat_view(dataset, manifest, repeat, folder):
    folder.mkdir(parents=True, exist_ok=True)
    selected = [x for x in manifest['batches'] if x['repeat'] == repeat]
    view = copy.deepcopy(manifest)
    view.update(schema='native_actual_repeat_analysis_view_v1', repeat_ids=[repeat],
                actual_repeats_per_image=1, actual_native_executable_runs=len(selected), batches=selected,
                analysis_view_only=True, additional_native_runs=0,
                parent_dataset_manifest_sha256=digest(Path(dataset) / 'dataset_manifest.json'),
                label='Analysis view of actual repeat' + str(repeat) + '; not an additional neural run')
    write(folder / 'dataset_manifest.json', view)
    links = []
    for row in selected:
        path = folder / row['raw_file']; src = Path(dataset) / row['raw_file']
        if path.exists():
            if digest(path) != row['raw_sha256']:
                raise ValueError('A repeat analysis view contains a changed raw batch')
        else:
            try:
                path.hardlink_to(src)
            except OSError:
                shutil.copy2(src, path)
        links.append(path)
    return links


def evaluate_streaming(dataset, reference, output, protocol, evaluate_function=None):
    """Use unchanged fixed decoder on actual R1 views and correctly pool paths."""
    import campaign_analysis as a
    evaluation = evaluate_function or a.evaluate_fixed
    dataset = Path(dataset); output = Path(output); output.mkdir(parents=True, exist_ok=True)
    m = read(dataset / 'dataset_manifest.json')
    per_path = []; controls = []; raw_pins = []
    for repeat in REPEATS:
        view = output / 'repeat_views' / ('r' + str(repeat).zfill(2))
        links = _repeat_view(dataset, m, repeat, view)
        try:
            folder = output / 'per_repeat' / ('r' + str(repeat).zfill(2))
            result = evaluation(view, reference, folder, protocol['readout'])
            report = read(folder / 'report.json')
            with np.load(folder / report['arrays_file'], allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            if (result['actual_repeats'] != 1 or result['images'] != 720 or result['native_trials'] != 720
                    or report['actual_repeat_ids'] != [repeat] or result['readout'] != READOUT
                    or sorted(arrays['image_indices_0'].tolist()) != IMAGES
                    or np.unique(arrays['repeat_ids']).tolist() != [repeat]):
                raise ValueError('Single actual-repeat fixed decode coverage differs')
            per_path.append(arrays)
            controls.extend(report['selected']['per_repeat_controls'])
            raw_pins.extend(report['raw_sources'])
            print('R10_FIXED_REPEAT_DECODED ' + json.dumps(plain(dict(repeat=repeat, eligible=result['eligible'],
                accuracy_MAE_pp=result['accuracy_MAE_pp'], DT_MAE_ms=result['DT_MAE_ms'],
                confidence_MAE_points=result['confidence_MAE_points']))), flush=True)
        finally:
            # These links/copies belong only to this explicit view. Originals
            # remain immutable in the native dataset and are archived once.
            for link in links:
                link.unlink()
    ref, spec, mapping = a._reference(reference, '4class')
    meta_keys = ('image_indices_0', 'repeat_ids', 'actual_seeds')
    keys = ('choice', 'neural_latency_ms', 'crossing_time_ms', 'timeout', 'tie', 'pre_stimulus_crossing',
            'confidence_rate_gap_hz', 'dwell_window_start_ms', 'confidence_fixed50', 'confidence_valid_C1')
    pooled = {key: np.concatenate([x[key] for x in per_path]) for key in keys + meta_keys}
    ids = pooled['image_indices_0']; labels = ref['labels'][ids]; noise = ref['noise'][ids]
    decoded = {k: pooled[k][None, :] for k in ('choice', 'neural_latency_ms', 'timeout', 'tie', 'pre_stimulus_crossing')}
    score = a.metrics(decoded, ids, ref, spec)
    cells = [(labels == c) & (noise == n) for c in range(4) for n in a.LEVELS]
    cc, cn, cmae, coverage, validC = a.confidence_cells(pooled['confidence_fixed50'][None, :],
        ref['confidence_C1_mask'][ids], cells, ref['human_confidence'])
    margins = np.array([spec['margins'][x] for x in ('accuracy_pp', 'DT_ms', 'C_points')])
    cost, norm = a.joint_cost(score['accuracy_MAE_pp'], score['DT_MAE_ms'], cmae, margins)
    ce = np.abs(score['cell_accuracy_percent'][0] - ref['human_accuracy'] * 100)
    de = np.abs(score['cell_DT_s'][0] - ref['human_DT_s']) * 1000
    cfe = np.abs(cc[0] - ref['human_confidence'])
    eligible = bool(all(c['eligible'] for c in controls) and all(x is not None for x in (cost[0],))
                    and np.isfinite(cost[0]) and score['response_fraction'][0] >= .95
                    and score['pre_stimulus_crossings'][0] == 0 and coverage[0] >= .95)
    selected = dict(index=0, **READOUT, eligible=eligible, J_joint=cost[0],
        normalized_choice_DT_confidence=norm[0], normalized_sum=norm[0].sum(),
        worst_normalized_cell=np.max(np.r_[ce / margins[0], de / margins[1], cfe / margins[2]]),
        accuracy_MAE_pp=score['accuracy_MAE_pp'][0], DT_MAE_ms=score['DT_MAE_ms'][0],
        confidence_MAE_points=cmae[0], response_fraction=score['response_fraction'][0],
        confidence_C1_coverage=coverage[0], C1_defined_paths=int(validC.sum()),
        C1_paths=int(ref['confidence_C1_mask'][ids].sum()),
        pre_stimulus_crossings=int(score['pre_stimulus_crossings'][0]),
        tie_fraction=score['tie_fraction'][0], timeout_fraction=score['timeout_fraction'][0],
        max_choice_cell_error_pp=ce.max(), max_DT_cell_error_ms=de.max(),
        max_confidence_cell_error_points=cfe.max(), per_repeat_controls=controls)
    payload = {k: pooled[k] for k in keys}
    payload.update({k: score[k][0] for k in ('cell_accuracy_percent', 'cell_DT_s', 'cell_choice')})
    payload.update(cell_confidence=cc[0], cell_confidence_defined_count=cn[0])
    bank = dict(ref=ref, spec=spec, mapping=mapping, task='4class', manifest=m, raw_pins=raw_pins,
                ids=ids, repeats=pooled['repeat_ids'], seeds=pooled['actual_seeds'],
                phases=np.full(len(ids), 'data'))
    identity = a._identity(dataset, reference, 'prelocked_fixed_R10_streaming', READOUT)
    result = a._save(bank, SimpleNamespace(margins=margins), plain(selected), payload, output / 'pooled', identity)
    report_path = output / 'pooled' / 'report.json'
    report = read(report_path)
    report.update(selection='No selection: one prelocked reader applied to all ten new actual repeats.',
        analysis_memory_mode='Actual repeat fixed decode, then pooling decoded paths; no R10 raw-count concatenation.',
        readout_refitted=False, DT_offset_refitted=False)
    write(report_path, report)
    return result


def _in_range(value, upper):
    return type(value) in (int, float) and 0 <= value <= upper and value < math.inf


def _repeat_passes(row):
    recalls = row.get('class_recalls')
    return (row.get('eligible') is True
            and _in_range(row.get('accuracy_percent'), 100) and row['accuracy_percent'] > 25
            and isinstance(recalls, list) and len(recalls) == 4
            and all(_in_range(v, 1) and v > 0 for v in recalls)
            and _in_range(row.get('accuracy_MAE_pp'), 100)
            and _in_range(row.get('DT_MAE_ms'), float('inf')))


def task_acceptance(manifest, evaluation, report, protocol):
    """Task-specific acceptance only; confidence mean is reported secondarily."""
    complete = (manifest.get('status') == 'complete_verified' and manifest.get('repeat_ids') == REPEATS
                and manifest.get('image_indices') == IMAGES and evaluation.get('actual_repeats') == 10
                and evaluation.get('native_trials') == 7200 and evaluation.get('images') == 720)
    rows = report.get('per_repeat_metrics')
    complete = (complete and all(type(r) is int for r in manifest['repeat_ids'])
                and report.get('actual_repeat_ids', manifest['repeat_ids']) == manifest['repeat_ids']
                and isinstance(rows, list)
                and all(isinstance(row, dict) and type(row.get('repeat')) is int for row in rows)
                and sorted(row['repeat'] for row in rows) == manifest['repeat_ids'])
    controls = complete and report.get('all_repeat_controls_pass') is True and all(_repeat_passes(r) for r in rows)
    uncertainty = report.get('neural_repeat_uncertainty_estimated') is True
    means = all(_in_range(evaluation.get(k), protocol['policy'][bound])
                for k, bound in [('accuracy_MAE_pp', 'choice_MAE_pp_max'), ('DT_MAE_ms', 'DT_MAE_ms_max')])
    passed = complete and controls and uncertainty and evaluation.get('eligible') is True and means
    return dict(task='4class', task_R10_primary_acceptance_passed=passed,
        R10_complete=complete, all_repeat_technical_guards_pass=controls, actual_repeat_uncertainty_reported=uncertainty,
        primary_mean_error_bounds_pass=means, confidence_secondary_target_met=_in_range(
            evaluation.get('confidence_MAE_points'), protocol['policy']['confidence_MAE_points_target']),
        t_test_nonsignificance_required=False, one_sided95_upper_bound_requirement='Optional stronger support; not a required gate.',
        acceptance_status='Task-level numerical result; pending independent local provenance audit before final registration.',
        independent_local_audit_complete=False, overall_project_fit_accepted=False, final_fit_accepted=False,
        overall_scope='Four-class assessment only. Joint overall acceptance requires independent three-class acceptance and formal provenance review.')


def run(source, reference, output, protocol_path, session_factory=None, evaluate_function=None, code_dir=None):
    source = Path(source).resolve(); reference = Path(reference).resolve(); output = Path(output).resolve()
    protocol = validate_protocol(source, reference, protocol_path, code_dir)
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(protocol_sha256=digest(protocol_path), code_sha256=protocol['locks']['code_sha256'],
                    source_registration_sha256=protocol['locks']['source_registration_sha256'], readout=READOUT)
    lock_path = output / 'pre_run_lock_receipt.json'
    if lock_path.exists():
        receipt = read(lock_path)
        if receipt['identity'] != identity:
            raise ValueError('Cannot resume a different prelocked confirmation in this output directory')
    else:
        receipt = dict(schema='fourclass_R10_pre_run_lock_receipt_v1', locked_before_native_at_utc=stamp(),
                       identity=identity, protocol=protocol, optimization_enabled=False,
                       confidence_mapping_refitted=False, DT_offset_refitted=False, readout_refitted=False)
        write(lock_path, receipt)
    if session_factory is None:
        from native_session import NativeSession
        session_factory = NativeSession
    print('R10_PRELOCK_VALIDATED ' + json.dumps(dict(protocol_sha256=identity['protocol_sha256'],
        images=720, repeats=10, seed_base=SEED_BASE, readout=READOUT)), flush=True)
    session = session_factory(source, output / 'native_engine', '4class')
    dataset = Path(session.run_dataset('prelocked_fourclass_R10', protocol['native_parameters'], protocol['mu0'],
        IMAGES, REPEATS, SEED_BASE, 'all720_fresh_final_R10'))
    manifest = validate_dataset(dataset, protocol)
    evaluation = evaluate_streaming(dataset, reference, output / 'r10_4class', protocol, evaluate_function)
    report = read(output / 'r10_4class' / 'pooled' / 'report.json')
    acceptance = task_acceptance(manifest, evaluation, report, protocol)
    summary = dict(schema='prelocked_fourclass_R10_confirmation_v1', status='complete', completed_at_utc=stamp(),
        identity=identity, dataset=str(dataset), dataset_manifest_sha256=digest(dataset / 'dataset_manifest.json'),
        evaluation=evaluation, acceptance=acceptance, actual_repeat_ids=REPEATS, actual_native_trials=7200,
        actual_native_batches=len(manifest['batches']), native_total_neurons=4000,
        readout=READOUT, native_parameters=protocol['native_parameters'], mu0=protocol['mu0'],
        confidence_mapping=protocol['confidence_mapping'], fixed_DT_offset_s=DT_OFFSET,
        confidence_window_ms=50, confidence_mapping_refitted=False, DT_offset_refitted=False,
        readout_refitted=False, native_parameters_refitted=False, final_fit_accepted=False)
    write(output / 'summary.json', summary)
    print('R10_CONFIRMATION_COMPLETE ' + json.dumps(plain(acceptance)), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'reference', 'protocol'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--output', '--root', dest='output', type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.source, args.reference, args.output, args.protocol)
    except Exception as exc:
        write(args.output / 'failure.json', dict(status='technical_failure_not_behavioral_rejection',
            observed_at_utc=stamp(), exception_type=type(exc).__name__, message=str(exc),
            traceback=traceback.format_exc(), task_R10_primary_acceptance_passed=False, final_fit_accepted=False))
        raise


if __name__ == '__main__':
    main()
