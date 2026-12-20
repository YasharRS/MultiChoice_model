"""Confirmation safeguards and replay tests. Never starts a neural simulation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import os

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
ROOT = Path(os.environ.get("MADM_ROOT", REPOSITORY)).resolve()
PUBLIC = REPOSITORY / "publication" / "r10"
PAYLOAD = ROOT / "work" / HERE.name / "payload"
private = pytest.mark.skipif(
    "MADM_ROOT" not in os.environ,
    reason="Requires MADM_ROOT with the original run payload and replay fixtures",
)
sys.path.insert(0, str(PUBLIC / "runtime"))
sys.path.insert(0, str(REPOSITORY / "work/unit_local_joint_refit_20261121_01/code"))
sys.path.insert(0, str(HERE))
import r10_driver as driver
import campaign_analysis as analysis


def protocol():
    return driver.read(PUBLIC / '4class' / 'protocol.json')


@private
def test_actual_packaged_protocol_locks_exact_reader_and_model():
    p = driver.validate_protocol(PAYLOAD / 'native_source', PAYLOAD / 'reference',
                                 PAYLOAD / 'protocol.json', PAYLOAD / 'code')
    assert p['readout'] == driver.READOUT
    assert p['mu0'] == 4 and p['native_parameters']['w_plus'] == 1.63869958082214
    assert p['repeat_ids'] == list(range(10)) and p['seed_base'] == 40000000


@pytest.mark.parametrize('field,value', [('readout', dict(driver.READOUT, threshold_hz=4.)),
    ('repeat_ids', [0, 1, 2]), ('image_indices', list(range(719))), ('seed_base', 2037112173)])
def test_preflight_rejects_reader_R3_subset_or_old_seed(tmp_path, field, value):
    p = protocol(); p[field] = value
    path = tmp_path / 'mutated.json'; driver.write(path, p)
    with pytest.raises(ValueError, match='prelocked'):
        driver.validate_protocol(PAYLOAD / 'native_source', PAYLOAD / 'reference', path, PAYLOAD / 'code')


def test_preflight_rejects_changed_native_parameters(tmp_path):
    p = protocol(); p['native_parameters']['w_plus'] += .01
    path = tmp_path / 'mutated.json'; driver.write(path, p)
    spec = driver.read(PUBLIC / 'reference' / 'evaluation_parameters.json')['4class']
    driver.validate_circuit(protocol(), spec)
    with pytest.raises(ValueError, match='Circuit parameters'):
        driver.validate_circuit(driver.read(path), spec)
    if 'MADM_ROOT' in os.environ:
        with pytest.raises(ValueError, match='Circuit parameters'):
            driver.validate_protocol(PAYLOAD / 'native_source', PAYLOAD / 'reference', path, PAYLOAD / 'code')


@pytest.fixture
def valid_case():
    p = protocol()
    manifest = dict(status='complete_verified', repeat_ids=list(range(10)), image_indices=list(range(720)))
    evaluation = dict(eligible=True, actual_repeats=10, native_trials=7200, images=720,
        accuracy_MAE_pp=3.6, DT_MAE_ms=33.5, confidence_MAE_points=20.)
    report = dict(all_repeat_controls_pass=True, neural_repeat_uncertainty_estimated=True,
                  per_repeat_metrics=[dict(repeat=r, eligible=True, accuracy_percent=80.,
                      class_recalls=[.8]*4, accuracy_MAE_pp=4., DT_MAE_ms=35.) for r in range(10)])
    return manifest, evaluation, report, p


def test_only_actual_R10_and_all_repeat_guards_can_numerically_pass(valid_case):
    manifest, evaluation, report, p = valid_case
    passed = driver.task_acceptance(manifest, evaluation, report, p)
    assert passed['task_R10_primary_acceptance_passed']
    assert not passed['confidence_secondary_target_met']
    assert not passed['final_fit_accepted'] and not passed['overall_project_fit_accepted']
    assert not passed['independent_local_audit_complete']
    assert not driver.task_acceptance(dict(manifest, repeat_ids=[0, 1, 2]), evaluation, report, p)['task_R10_primary_acceptance_passed']
    report['per_repeat_metrics'][3]['eligible'] = False
    assert not driver.task_acceptance(manifest, evaluation, report, p)['task_R10_primary_acceptance_passed']
    report['per_repeat_metrics'][3]['eligible'] = True
    evaluation['accuracy_MAE_pp'] = 7.
    assert not driver.task_acceptance(manifest, evaluation, report, p)['task_R10_primary_acceptance_passed']


def test_real_data_guards_independent_of_preferred_controls():
    labels = np.tile(np.arange(4), 4)
    chance = (labels + 1) % 4
    chance[:4] = labels[:4]
    missing = labels.copy()
    missing[labels == 3] = -1
    acc, recall, passed = analysis._fourclass_performance(np.stack([labels, chance, missing]), labels)
    np.testing.assert_array_equal(acc, [100, 25, 75])
    assert recall[1].min() > 0 and recall[2].min() == 0
    np.testing.assert_array_equal(passed, [True, False, False])


@pytest.mark.parametrize('key,value', [
    ('repeat', 0), ('repeat', 10), ('repeat', None), ('repeat', 9.0),
    ('accuracy_percent', 25), ('accuracy_percent', 24.99),
    ('class_recalls', [1., 1., 1., 0.]), ('class_recalls', [1.]*3),
    ('accuracy_MAE_pp', -1), ('DT_MAE_ms', -1)])
def test_one_bad_repeat_rejects_whole_run(valid_case, key, value):
    valid_case[2]['per_repeat_metrics'][-1][key] = value
    assert not driver.task_acceptance(*valid_case)['task_R10_primary_acceptance_passed']


@pytest.mark.parametrize('key', ['accuracy_MAE_pp', 'DT_MAE_ms'])
@pytest.mark.parametrize('value', [-1, np.nan, np.inf, None, False, '0'])
def test_invalid_primary_error(valid_case, key, value):
    valid_case[1][key] = value
    assert not driver.task_acceptance(*valid_case)['task_R10_primary_acceptance_passed']


def test_duplicate_rows_or_inconsistent_report_ids_fail(valid_case):
    report = valid_case[2]
    report['actual_repeat_ids'] = [0] * 10
    assert not driver.task_acceptance(*valid_case)['task_R10_primary_acceptance_passed']
    report['actual_repeat_ids'] = list(range(10))
    report['per_repeat_metrics'] = [report['per_repeat_metrics'][0]] * 10
    assert not driver.task_acceptance(*valid_case)['task_R10_primary_acceptance_passed']


def test_exact_bounds_and_unordered_rows_pass_without_secondary_target(valid_case):
    _, evaluation, report, p = valid_case
    report['per_repeat_metrics'].reverse()
    evaluation.update(accuracy_MAE_pp=p['policy']['choice_MAE_pp_max'],
                      DT_MAE_ms=p['policy']['DT_MAE_ms_max'], confidence_MAE_points=-1)
    result = driver.task_acceptance(*valid_case)
    assert result['task_R10_primary_acceptance_passed'] and not result['confidence_secondary_target_met']


def test_fresh_seed_namespace_has_sixty_distinct_actual_seeds():
    from native_session import batches_for, native_seed
    batches = batches_for(driver.IMAGES)
    assert len(batches) == 6
    seeds = [native_seed(driver.SEED_BASE, r, b) for r in driver.REPEATS for b in range(6)]
    assert len(seeds) == len(set(seeds)) == 60
    assert min(seeds) == 40000000 and max(seeds) < 2**32
    old_seeds = {native_seed(base, r, b) for base in (2037112173, 2038112173) for r in range(3) for b in range(6)}
    assert not set(seeds) & old_seeds


@private
def test_streaming_replays_existing_actual_R3_without_changing_pooled_metrics(tmp_path, monkeypatch):
    """Existing measured R3 is a replay fixture, never a new R10 confirmation."""
    rawroot = ROOT / 'output/unit_wang_bo3_r3_20261121_01/yasharrs_api_v1/extracted/r3_4class/native'
    paths = list(rawroot.rglob('dataset_manifest.json'))
    assert len(paths) == 1
    dataset = paths[0].parent
    monkeypatch.setattr(driver, 'REPEATS', [0, 1, 2])
    p = protocol()
    result = driver.evaluate_streaming(dataset, PAYLOAD / 'reference', tmp_path / 'engineering_R3_replay', p)
    baseline = driver.read(ROOT / 'output/unit_local_joint_refit_20261121_01/4class/joint/summary.json')
    for key in ('accuracy_MAE_pp', 'DT_MAE_ms', 'confidence_MAE_points', 'J_joint', 'worst_normalized_cell',
                'response_fraction', 'confidence_C1_coverage'):
        np.testing.assert_allclose(result[key], baseline[key], atol=2e-12, rtol=0)
    a = np.load(tmp_path / 'engineering_R3_replay/pooled/evaluation_arrays.npz', allow_pickle=False)
    reference = np.load(ROOT / 'output/unit_local_joint_refit_20261121_01/4class/joint/evaluation_arrays.npz', allow_pickle=False)
    for key in ('choice', 'neural_latency_ms', 'confidence_fixed50', 'cell_DT_s', 'cell_confidence', 'neural_repeat_SEM'):
        np.testing.assert_allclose(a[key], reference[key], atol=2e-12, rtol=0, equal_nan=True)
    assert result['actual_repeats'] == 3 and not result['final_fit_accepted']
    assert not list((tmp_path / 'engineering_R3_replay/repeat_views').rglob('*.npz'))
    assert len(list(dataset.glob('*.npz'))) == 18


def test_module_has_no_fitting_or_remote_submission_call():
    text = (HERE / 'r10_driver.py').read_text(encoding='utf-8')
    assert 'fit_readout(' not in text and 'run_bo3(' not in text
    assert 'kaggle' not in text.lower()
