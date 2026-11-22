"""Verify the portable four-class R10 snapshot without simulating or fitting."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import math
import zipfile
import numpy as np


HERE = Path(__file__).resolve().parent
LEVELS = (68, 74, 80, 86, 92)
READER = dict(family='causal_same_winner', window_ms=195., threshold_hz=5., gap_hz=.25, dwell_ms=12.)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def hash_file(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def score(a, ref, selected):
    ids = a['image_indices_0'][selected]
    labels = ref['4class__labels'][ids]; noise = ref['4class__noise'][ids]
    choices = a['choice'][selected]; latency = a['neural_latency_ms'][selected]
    confidence = a['confidence_fixed50'][selected]
    C1 = ref['4class__confidence_C1_mask'][ids]
    acc = []; dt = []; conf = []; counts = []; option = []
    for c in range(4):
        for level in LEVELS:
            keep = (labels == c) & (noise == level)
            assert keep.any()
            acc.append(100 * np.mean(choices[keep] == c))
            valid = keep & (choices >= 0)
            assert valid.any()
            dt.append(np.mean(latency[valid] / 1000 + .40484409904298024))
            defined = keep & C1 & np.isfinite(confidence)
            assert defined.any()
            conf.append(confidence[defined].mean()); counts.append(int(defined.sum()))
            option.append([np.mean(choices[keep] == k) for k in (0, 1, 2, 3, -1)])
    acc = np.asarray(acc); dt = np.asarray(dt); conf = np.asarray(conf)
    return dict(accuracy_MAE_pp=np.mean(np.abs(acc - ref['4class__human_accuracy'].reshape(-1) * 100)),
        DT_MAE_ms=np.mean(np.abs(dt - ref['4class__human_DT_s'].reshape(-1))) * 1000,
        confidence_MAE_points=np.mean(np.abs(conf - ref['4class__human_confidence'].reshape(-1))),
        response_fraction=np.mean(choices >= 0), confidence_C1_coverage=np.sum(C1 & np.isfinite(confidence)) / C1.sum(),
        pre_stimulus_crossings=int(a['pre_stimulus_crossing'][selected].sum()),
        cell_accuracy_percent=acc, cell_DT_s=dt, cell_confidence=conf,
        cell_confidence_defined_count=np.array(counts), cell_choice=np.array(option))


def verify(root=HERE, raw_archive=None):
    root = Path(root).resolve(); manifest = read(root / 'archive_manifest.json')
    for name, pin in manifest['files'].items():
        path = (root / name).resolve()
        assert path.is_relative_to(root) and path.is_file(), name
        assert path.stat().st_size == pin['bytes'] and hash_file(path) == pin['sha256'], name
    actual_files = {p.relative_to(root).as_posix() for p in root.rglob('*')
                    if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    assert actual_files == set(manifest['files']) | {'archive_manifest.json'}, 'Unregistered file in snapshot'
    report = read(root / 'report.json'); protocol = read(root / 'frozen/protocol.json')
    native = read(root / 'native_proof/dataset_manifest.json')
    pooled = read(root / 'results/report.json'); summary = read(root / 'results/summary.json')
    a = arrays(root / 'results/evaluation_arrays.npz')
    ref = arrays(root / 'frozen/reference/aggregate_reference.npz')
    assert report['descriptive_fourclass_final_fit_accepted'] and not report['overall_project_fit_accepted']
    assert report['acceptance_label'] == 'descriptive_acceptable_fit_same_cohort'
    assert report['actual_repeats'] == 10 and report['actual_native_trials'] == 7200 and report['images'] == 720
    assert protocol['readout'] == report['readout'] == pooled['readout'] == READER
    assert protocol['fixed_DT_offset_s'] == report['fixed_DT_offset_s'] == pooled['fixed_DT_offset_s'] == .40484409904298024
    maps = read(root / 'frozen/reference/frozen_confidence_maps.json')['4class']
    assert maps == protocol['confidence_mapping'] == report['fixed_confidence_mapping']
    assert maps == dict(kind='sigmoid', intercept=-1.794380846213048, slope=1.000003750981468)
    assert report['fixed_confidence_window_ms'] == pooled['frozen_confidence_window_ms'] == 50
    assert native['parameters'] == protocol['native_parameters'] == report['native_parameters']
    assert native['mu0'] == protocol['mu0'] == report['mu0'] == 4.
    assert native['status'] == 'complete_verified' and native['repeat_ids'] == list(range(10))
    assert native['image_indices'] == list(range(720)) and native['config']['total_neurons'] == 4000
    assert native['pool_size'] == 480 and native['seed_base'] == 40000000
    assert native['source_commit'] == protocol['source_commit'] == '2e50fdf21b609fc3668b2eb6e2a3c6c4a34c5171'
    assert len(native['batches']) == 60
    assert {(x['repeat'], x['batch']) for x in native['batches']} == {(r, b) for r in range(10) for b in range(6)}
    for receipt in native['batches']:
        assert receipt['seed'] == receipt['compiled_executable_reported_seed'] == 40000000 + receipt['repeat'] * 100003 + receipt['batch'] * 101
    assert len(a['choice']) == 7200
    assert set(zip(a['repeat_ids'], a['image_indices_0'])) == {(r, i) for r in range(10) for i in range(720)}
    for r in range(10):
        assert int(np.sum(a['repeat_ids'] == r)) == 720
    for group, folder in [('source_members_sha256', 'frozen/native_source'), ('reference_sha256', 'frozen/reference'), ('code_sha256', 'runtime')]:
        for name, expected in protocol['locks'][group].items():
            assert hash_file(root / folder / name) == expected, name
    assert hash_file(root / 'frozen/native_source/run_registration.json') == protocol['locks']['source_registration_sha256']
    assert hash_file(root / 'frozen/acceptance_policy.json') == protocol['policy']['goal_sha256']
    assert hash_file(root / 'frozen/protocol.json') == report['protocol_sha256']
    assert hash_file(root / 'results/evaluation_arrays.npz') == pooled['arrays_sha256']
    assert all('subject' not in k.lower() and 'participant' not in k.lower() for k in ref)
    assert not (root / 'review/uncertainty_bootstrap_arrays.npz').exists()
    uncertainty = read(root / 'review/uncertainty_policy_review.json')
    assert 'subject_ids' not in uncertainty['human_aggregate_independent_CSV_authentication']
    metrics = score(a, ref, np.ones(7200, bool))
    for key in ('accuracy_MAE_pp', 'DT_MAE_ms', 'confidence_MAE_points', 'response_fraction', 'confidence_C1_coverage'):
        np.testing.assert_allclose(metrics[key], summary[key], atol=2e-12, rtol=0)
    for key in ('cell_accuracy_percent', 'cell_DT_s', 'cell_confidence', 'cell_confidence_defined_count', 'cell_choice'):
        np.testing.assert_allclose(metrics[key], a[key], atol=2e-12, rtol=0)
    audit = read(root / 'review/independent_raw_and_endpoint_audit.json')
    assert audit['all60_raw_hashes_and_runtime_seeds_verified'] and audit['independent_raw_decoder_verified_all7200_decisions']
    assert audit['all_repeat_technical_guards_pass'] and audit['actual_repeat_uncertainty_verified']
    repeat_cells = []
    for r in range(10):
        per = score(a, ref, a['repeat_ids'] == r)
        expected = next(x for x in pooled['per_repeat_metrics'] if x['repeat'] == r)
        for key in ('accuracy_MAE_pp', 'DT_MAE_ms', 'confidence_MAE_points', 'response_fraction', 'confidence_C1_coverage'):
            np.testing.assert_allclose(per[key], expected[key], atol=2e-12, rtol=0)
        assert expected['eligible'] and per['response_fraction'] >= .95 and per['confidence_C1_coverage'] >= .95
        assert per['pre_stimulus_crossings'] == 0
        control = next(x for x in audit['controls'] if x['repeat'] == r)
        assert control['controls_pass'] and control['background_decisions'] <= 1
        assert control['preferred_accuracy_percent'] == 100
        repeat_cells.append([per['cell_accuracy_percent'], per['cell_DT_s'], per['cell_confidence']])
    repeat_cells = np.array(repeat_cells)
    np.testing.assert_allclose(repeat_cells, a['per_repeat_cell_endpoints'], atol=2e-12, rtol=0)
    np.testing.assert_allclose(repeat_cells.std(axis=0, ddof=1) / np.sqrt(10), a['neural_repeat_SEM'], atol=2e-12, rtol=0)
    assert metrics['accuracy_MAE_pp'] <= protocol['policy']['choice_MAE_pp_max']
    assert metrics['DT_MAE_ms'] <= protocol['policy']['DT_MAE_ms_max']
    assert report['policy_task_assessment']['descriptive_fit_acceptable']
    assert not uncertainty['whole_project_acceptance_established_by_this_review']
    raw_checked = 0
    archive = read(root / 'native_proof/raw_archive.json')
    if raw_archive is not None:
        raw_archive = Path(raw_archive)
        assert hash_file(raw_archive) == archive['sha256'] and raw_archive.stat().st_size == archive['bytes']
        with zipfile.ZipFile(raw_archive) as z:
            suffix = 'native_engine/all720_fresh_final_R10/prelocked_fourclass_R10/'
            names = z.namelist()
            for row in native['batches']:
                matched = [name for name in names if name.endswith(suffix + row['raw_file'])]
                assert len(matched) == 1
                h = sha256()
                with z.open(matched[0]) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        h.update(block)
                assert h.hexdigest() == row['raw_sha256']
                raw_checked += 1
    return dict(status='passed_portable_snapshot_verification', files_verified=len(manifest['files']),
        images=720, actual_repeats=10, actual_native_trials=7200, native_batches=60,
        accuracy_MAE_pp=float(metrics['accuracy_MAE_pp']), DT_MAE_ms=float(metrics['DT_MAE_ms']),
        confidence_MAE_points=float(metrics['confidence_MAE_points']), task_descriptive_acceptance=True,
        overall_project_fit_accepted=False, no_neural_simulation=True, no_fitting=True,
        source_hashes_and_aggregate_endpoints_reverified=True, actual_repeat_SEM_recomputed=True,
        external_raw_archive_supplied=raw_archive is not None, raw_native_batches_reverified=raw_checked,
        human_bootstrap_note='Published aggregate uncertainty review authenticated; participant-level data are private and are not rebootstraped by this verifier.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE)
    parser.add_argument('--raw-archive', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.raw_archive), indent=2, allow_nan=False))
