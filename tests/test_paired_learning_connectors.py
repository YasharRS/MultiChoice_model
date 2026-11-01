"""Four-case identity, TRAIN isolation and independent numeric replay."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest

from bridge.data import sha256
from bridge.paired_learning_data import load_case
from tools import fit_paired_learning_connectors as producer
from tools import review_paired_learning_connectors as reviewer

CASES = ('original', 'physical_initial', 'sg', 'class_stdp')


def save(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def fixture(tmp_path):
    classes = ['cow', 'dog', 'horse']
    rows = [dict(split='train_augmented', row_index=i*6+j,
                 source_id=f'{name}/source{source}', label=label, noise_level=noise)
            for i, (label, name, source) in enumerate(
                (label, name, source) for label, name in enumerate(classes) for source in range(10))
            for j, noise in enumerate((0., .68, .74, .8, .86, .92))]
    # TEST has a deliberately contradictory label and a very large signal.
    test = dict(split='test_clean', row_index=0, source_id='cow/test', label=2, noise_level=0.)
    raw = rows + [test]
    regional = np.zeros((len(raw), 30, 400, 3, 3), np.uint8)
    for i, row in enumerate(raw):
        regional[i, 0, row['label'], 0, 0] = 12 if row['noise_level'] == 0 else 4
        regional[i, 3, 10+i//6, 1, 1] = 1
    arrays = {}
    for number, case in enumerate(CASES):
        value = regional.copy()
        value[:, 8, 99+number, 2, 2] = number
        arrays[case+'__regional_sum'] = value
        arrays[case+'__global_sum'] = value.sum((-2, -1)).astype(np.uint16)
    array = tmp_path/'events.npz'
    np.savez_compressed(array, **arrays)
    records = save(tmp_path/'chunk.json', raw)
    samples = save(tmp_path/'samples.json', rows)
    test_samples = save(tmp_path/'test.json', [test])
    binding = save(tmp_path/'binding.json', {})
    identities = {case: dict(profile='gray_background',
        model_settings=dict(conv1_t=5., conv2_t=5., conv3_t=10.),
        checkpoint_sha256=str(i+1)*64, parameter_sha256=str(i+5)*64,
        channel_threshold_sha256=None if case == 'original' else 'a'*64,
        learning_arm=case if case in ('sg', 'class_stdp') else None)
        for i, case in enumerate(CASES)}
    p = dict(schema='verified_paired_learning_SNN_cases_v1', status='verified',
        task='3class', classes=classes, version=1, ref='owner/paired', cases=identities,
        chunks=[dict(array_path=str(array), sha256=sha256(array),
            rows_path=str(records), rows_sha256=sha256(records))],
        splits=dict(train_augmented=dict(n=len(rows), samples_path=str(samples), samples_sha256=sha256(samples)),
            test_clean=dict(n=1, samples_path=str(test_samples), samples_sha256=sha256(test_samples))),
        jobs_manifest=str(binding), jobs_manifest_sha256=sha256(binding),
        inventory=str(binding), inventory_sha256=sha256(binding),
        input_audit=str(binding), input_audit_sha256=sha256(binding),
        snn_training=False, classifier_fitting=False, human_fit_accepted=False, human_data_used=False,
        all_original_TEST_pixels_and_features_match=True, every_case_saw_identical_pixels=True,
        source_split_disjoint=True, both_GPU_activity_measured=True)
    return save(tmp_path/'proof.json', p)


def test_four_cases_preserve_distinct_spatial_and_temporal_events(tmp_path):
    proof = fixture(tmp_path)
    for i, case in enumerate(CASES):
        data = load_case(proof, case, 'train_augmented', 'regional_sum')
        times = data['matrices']['times'].toarray().reshape(-1, 30, 400, 3, 3)
        assert times[0, 8, 99+i, 2, 2] == i
        assert data['provenance']['case'] == case
        assert data['provenance']['parameter_sha256'] == str(i+5)*64
        presence = load_case(proof, case, 'train_augmented', 'global_presence')
        assert presence['matrices']['times'].max() == 1
        global_data = load_case(proof, case, 'train_augmented', 'global_sum')
        np.testing.assert_array_equal(times.sum((-2, -1)).reshape(-1, 400),
                                      global_data['matrices']['times'].toarray())


@pytest.mark.parametrize('field,value', [
    ('schema', 'verified_frozen_SNN_cases_v1'), ('version', True),
    ('human_data_used', True), ('source_split_disjoint', False),
    ('both_GPU_activity_measured', False), ('all_original_TEST_pixels_and_features_match', False)])
def test_a_legacy_or_incomplete_cache_cannot_be_relabelled_as_learning(tmp_path, field, value):
    proof = fixture(tmp_path)
    p = json.loads(proof.read_text()); p[field] = value; save(proof, p)
    with pytest.raises(ValueError):
        load_case(proof, 'sg', 'train_augmented', 'global_sum')


def test_math_and_fold_selection_remain_identical_to_the_frozen_parent():
    root = Path(__file__).resolve().parents[1]
    for old, new, names in [
        ('tools/fit_frozen_case_connectors.py', 'tools/fit_paired_learning_connectors.py',
         ('group_folds', 'score_prefixes', 'choose', 'grid', 'fit_context', 'aggregate')),
        ('tools/review_frozen_case_streamed.py', 'tools/review_paired_learning_connectors.py',
         ('select', 'metrics', 'assert_metrics', 'projection', 'phi', 'replay_context', 'averaged'))]:
        def functions(path):
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in ast.parse((root/path).read_text()).body if isinstance(node, ast.FunctionDef)}
        a, b = functions(old), functions(new)
        for name in names:
            assert a[name] == b[name], name


def test_nested_train_fit_replays_and_test_label_changes_cannot_change_weights(tmp_path):
    from threadpoolctl import threadpool_limits
    proof = fixture(tmp_path)
    with threadpool_limits(limits=1):
        first = producer.run(proof, 'class_stdp', tmp_path/'first', seconds=120)
        checked = reviewer.review(tmp_path/'first', tmp_path/'review')
    assert first['status'] == 'complete' and checked['status'] == 'verified'
    assert checked['contexts_replayed'] == 41 and checked['normal_equation_fits_checked'] == 369
    assert checked['case'] == 'class_stdp' and not checked['human_fit_accepted']
    assert checked['case_identity'] == json.loads(proof.read_text())['cases']['class_stdp']
    p = json.loads(proof.read_text()); chunk = p['chunks'][0]
    records = Path(chunk['rows_path']); rows = json.loads(records.read_text())
    rows[-1]['label'] = 0; save(records, rows); chunk['rows_sha256'] = sha256(records)
    with np.load(chunk['array_path'], allow_pickle=False) as a:
        arrays = {k:a[k].copy() for k in a.files}
    for a in arrays.values():
        a[-1] = 0
    np.savez_compressed(chunk['array_path'], **arrays); chunk['sha256'] = sha256(chunk['array_path'])
    test_samples = Path(p['splits']['test_clean']['samples_path'])
    save(test_samples, [rows[-1]]); p['splits']['test_clean']['samples_sha256'] = sha256(test_samples)
    save(proof, p)
    with threadpool_limits(limits=1):
        second = producer.run(proof, 'class_stdp', tmp_path/'second', seconds=120)
    assert second['status'] == 'complete'
    with np.load(tmp_path/'first/model.npz') as a, np.load(tmp_path/'second/model.npz') as b:
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name])
    assert first['nested_metrics'] == second['nested_metrics']


def test_complete_four_case_nomination_prioritizes_weakest_class_without_changing_math():
    from tools.compare_paired_learning_connectors import nominate
    cases={c:dict(status='verified',metrics=dict(noisy_balanced_accuracy=.6,noisy_recall=[.6,.6,.6])) for c in CASES}
    assert nominate(cases)=='original'
    cases['sg']['metrics']=dict(noisy_balanced_accuracy=.595,noisy_recall=[.61,.58,.595])
    assert nominate(cases)=='original'
    cases['class_stdp']['metrics']=dict(noisy_balanced_accuracy=.605,noisy_recall=[.605]*3)
    assert nominate(cases)=='class_stdp'
    cases.pop('physical_initial')
    with pytest.raises(ValueError,match='All four'):
        nominate(cases)


def test_expired_independent_review_stops_before_reading_or_creating_outputs(tmp_path):
    import time
    with pytest.raises(TimeoutError,match='budget ended'):
        reviewer.review(tmp_path/'missing',tmp_path/'out',deadline=time.monotonic()-1)
    assert not (tmp_path/'out').exists()
