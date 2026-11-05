from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from behavioral.research import class_column_transfer as transfer
from bridge import class_column_capsule as module
from decision.config import WangConfig


def setup(tmp_path, monkeypatch, point_values=None, raw=None):
    root = tmp_path / 'class_column_evidence'
    root.mkdir()
    if raw is None:
        raw = np.random.default_rng(19).uniform(0., .1, (540, 30, 3))
        raw[0] = 0.
    raw.setflags(write=False)
    identity = dict(checkpoint_sha256=module.CHECKPOINT_SHA256,
                    model_settings=dict(conv1_t=5., conv2_t=5., conv3_t=10.))
    samples = [dict(source_id=f'{module.CLASSES[i//180]}/source{i//5}',
                    label=i//180, noise_level=(.68, .74, .8, .86, .92)[i % 5])
               for i in range(540)]
    base = SimpleNamespace(task='3class', classes=module.CLASSES,
        manifest=dict(identity=identity), samples={'test_noisy': samples},
        cases={'source_0': dict(mapping_sha256=module.HEAD_SHA256,
                                positive_scale95=module.POSITIVE_SCALE95),
               'causal-kernel': dict(mapping_sha256='visual-reference', positive_scale95=1.4)},
        arrays={'source_0': {'test_noisy': raw}, 'causal-kernel': {'test_noisy': raw}},
        human_contexts={'source_0': dict(ownTRAIN_signature_sha256=module.TRAIN_SIGNATURE)})
    base.evidence = lambda name, item: base.arrays[name]['test_noisy'][item['index']].copy()
    base.gain_hz = lambda name, gain: 40.*gain/base.cases[name]['positive_scale95']
    monkeypatch.setattr(module, 'load_parent', lambda *args: base)
    point_values = point_values or dict(center=dict(u_cow=0., u_dog=0.),
        dog_more=dict(u_cow=0., u_dog=math.log(1.05)))
    manifest = dict(schema=module.SCHEMA, task='3class', classes=list(module.CLASSES),
        identity=identity,
        parent=dict(directory='human_evidence', manifest_sha256=module.PARENT_MANIFEST_SHA256,
                    case='source_0', mapping_sha256=module.HEAD_SHA256,
                    contrast=.25, positive_scale95=module.POSITIVE_SCALE95,
                    circuit=module.parent_circuit()),
        points={n: dict(parameters=v) for n, v in point_values.items()}, context='source_0',
        TRAIN_signature=module.TRAIN_SIGNATURE, training_scope=module.TRAINING_SCOPE,
        human_supervision_used=True, raw_human_records_included=False,
        human_response_targets_included=False, SNN_training=False,
        per_image_normalization=False, probabilities_are_sensory_input=False)

    def load(value=None, task='3class', checkpoint=module.CHECKPOINT_SHA256):
        value = deepcopy(manifest if value is None else value)
        for n in value['points']:
            value['points'][n]['mapping_sha256'] = module.point_mapping_identity(value, n)
        value['mapping_sha256'] = module.mapping_identity(value)
        (root / 'manifest.json').write_text(json.dumps(value), encoding='utf-8')
        return module.ClassColumnEvidenceCapsule(root, module.sha256(root / 'manifest.json'),
                                                task, checkpoint)

    capsule = load()
    cfg = WangConfig(3, batch_size=20, stim_on_ms=50, stim_off_ms=1050)
    return capsule, manifest, load, cfg, base


def image_batch(cap, point='center', index=5):
    case = cap.point_cases[point]
    item = dict(index=index, split='test_noisy', **cap.samples['test_noisy'][index])
    setting = dict(id='point-' + point, evidence_case=case,
        mapping_sha256=cap.cases[case]['mapping_sha256'], gain=16., contrast=1.,
        window_ms=1000., circuit=module.parent_circuit())
    return dict(setting=setting, items=[item] + [None]*19)


def test_diagonal_geometry_zero_causality_and_no_image_normalizer():
    e = np.random.default_rng(4).uniform(.01, 2., (4, 30, 3))
    settings = dict(u_cow=math.log(1.05), u_dog=-math.log(1.02))
    out = transfer.transform(e, settings)
    gains = transfer.multipliers(settings)
    assert np.prod(gains) == pytest.approx(1., abs=2e-16)
    np.testing.assert_allclose(out / e, np.broadcast_to(gains, out.shape), rtol=1e-15)
    assert not np.allclose(out.sum(2), e.sum(2))
    np.testing.assert_array_equal(transfer.transform(e*0, settings), e*0)
    future = e.copy(); future[:, 17:] *= 3
    np.testing.assert_array_equal(transfer.transform(future, settings)[:, :17], out[:, :17])
    np.testing.assert_array_equal(transfer.transform(e, dict(u_cow=0., u_dog=0.)), e)
    assert transfer.regularization(dict(u_cow=0., u_dog=0.)) == 0.
    half = transfer.LOG_BOUND / 2
    assert transfer.regularization(dict(u_cow=half, u_dog=half)) == pytest.approx(.005)


@pytest.mark.parametrize('settings', [dict(u_cow=True, u_dog=0.),
    dict(u_cow=float('nan'), u_dog=0.), dict(u_cow=float('inf'), u_dog=0.),
    dict(u_cow=.08, u_dog=.08), dict(u_cow=.1, u_dog=0.),
    dict(u_cow=0., u_dog=0., image=1)])
def test_invalid_or_image_specific_parameters_rejected(settings):
    with pytest.raises(ValueError):
        transfer.parameters(settings)


@pytest.mark.parametrize('e', [np.zeros((2, 30, 3), np.float32),
    np.zeros((2, 3, 30)), np.full((2, 30, 3), -1.),
    np.full((2, 30, 3), np.nan), np.empty((0, 30, 3))])
def test_invalid_evidence_rejected(e):
    with pytest.raises(ValueError):
        transfer.transform(e, dict(u_cow=0., u_dog=0.))


def test_aggregate_cases_bind_independent_points_and_parent_scale(tmp_path, monkeypatch):
    cap, manifest, _, _, base = setup(tmp_path, monkeypatch)
    assert set(cap.point_cases) == {'center', 'dog_more'}
    assert len(set(cap.cases[n]['mapping_sha256'] for n in cap.case_points)) == 2
    parent = .25*base.arrays['source_0']['test_noisy'] + .75*base.arrays['source_0']['test_noisy'].mean(2, keepdims=True)
    np.testing.assert_array_equal(cap.parent_evidence, parent)
    np.testing.assert_array_equal(cap.arrays[cap.point_cases['center']]['test_noisy'], parent)
    assert not cap.parent_evidence.flags.writeable
    assert cap.gain_hz(cap.point_cases['dog_more'], 16.) == 640./module.POSITIVE_SCALE95
    other = deepcopy(cap.manifest)
    old_center = module.point_mapping_identity(other, 'center')
    other['points']['dog_more']['parameters']['u_dog'] *= .5
    assert module.point_mapping_identity(other, 'center') == old_center
    assert module.mapping_identity(other) != module.mapping_identity(cap.manifest)
    other['TRAIN_signature'] = 'a'*64
    assert module.point_mapping_identity(other, 'center') != old_center


@pytest.mark.parametrize('field,value', [('raw_human_records_included', True),
    ('human_response_targets_included', True), ('human_supervision_used', False),
    ('training_scope', 'visual_TRAIN_only'), ('SNN_training', True),
    ('per_image_normalization', True), ('probabilities_are_sensory_input', True),
    ('TRAIN_signature', '0'*64), ('context', 'source_1'), ('human_rows', [1])])
def test_scope_and_private_payload_denied_even_after_rehash(tmp_path, monkeypatch, field, value):
    _, manifest, load, _, _ = setup(tmp_path, monkeypatch)
    manifest[field] = value
    with pytest.raises(ValueError):
        load(manifest)


@pytest.mark.parametrize('kind', ['parent_head', 'parent_scale', 'contrast', 'intrinsic',
                                  'four_class', 'checkpoint', 'duplicate_points'])
def test_wrong_scientific_identity_denied(tmp_path, monkeypatch, kind):
    _, manifest, load, _, _ = setup(tmp_path, monkeypatch)
    if kind == 'parent_head': manifest['parent']['mapping_sha256'] = '0'*64
    if kind == 'parent_scale': manifest['parent']['positive_scale95'] = 1.
    if kind == 'contrast': manifest['parent']['contrast'] = .5
    if kind == 'intrinsic': manifest['parent']['circuit']['background_scale'] = 1.
    if kind == 'four_class': manifest['task'] = '4class'
    if kind == 'duplicate_points': manifest['points']['dog_more']['parameters'] = dict(u_cow=0., u_dog=0.)
    with pytest.raises(ValueError):
        load(manifest, checkpoint='x'*64 if kind == 'checkpoint' else module.CHECKPOINT_SHA256)


def test_runtime_case_mutation_alignment_and_return_copy(tmp_path, monkeypatch):
    cap, _, _, cfg, _ = setup(tmp_path, monkeypatch)
    batch = image_batch(cap, 'dog_more')
    case = batch['setting']['evidence_case']; item = batch['items'][0]
    result = cap.evidence(case, item); result[:] = 99
    assert not np.any(cap.evidence(case, item) == 99)
    with pytest.raises(ValueError): cap.evidence(case, dict(item, label=2))
    with pytest.raises(ValueError): cap.evidence(case, dict(item, noise_level=.92))
    with pytest.raises(ValueError): cap.evidence(case, dict(item, source_id='other'))
    cap.point_parameters['dog_more']['u_dog'] = 0.
    with pytest.raises(ValueError): module.batch_input(cap, batch, cfg)


@pytest.mark.parametrize('mutation', ['scope', 'scale', 'visual_scale', 'parent_head', 'class_order'])
def test_runtime_metadata_cannot_change_identity(tmp_path, monkeypatch, mutation):
    cap, _, _, cfg, base = setup(tmp_path, monkeypatch)
    batch = image_batch(cap)
    case = batch['setting']['evidence_case']
    if mutation == 'scope': cap.cases[case]['human_supervision_used'] = False
    if mutation == 'scale': cap.cases[case]['positive_scale95'] = 1.
    if mutation == 'visual_scale': cap.cases['causal-kernel']['positive_scale95'] = 1.
    if mutation == 'parent_head': base.cases['source_0']['mapping_sha256'] = 'x'*64
    if mutation == 'class_order': cap.classes = ('dog', 'cow', 'horse')
    with pytest.raises(ValueError):
        module.batch_input(cap, batch, cfg)


def test_neutral_schedule_matches_preserved_parent_and_contrast_once(tmp_path, monkeypatch):
    cap, _, _, cfg, base = setup(tmp_path, monkeypatch)
    batch = image_batch(cap)
    from bridge.wang_bo_capsule_v2 import MeanPreservingEvidence
    from behavioral.research.connector_gpu import batch_input as original
    from bridge.synaptic_image_capsule import split_circuit
    _, retained = split_circuit(module.parent_circuit())
    old_batch = deepcopy(batch)
    old_batch['setting'].update(evidence_case='source_0', mapping_sha256=module.HEAD_SHA256,
                                circuit=retained.to_dict())
    expected = original(MeanPreservingEvidence(base, .25), old_batch, cfg)
    e, gain, valid, physical, schedule, audit = module.batch_input(cap, batch, cfg)
    np.testing.assert_array_equal(e, expected[0])
    np.testing.assert_array_equal(schedule, expected[4])
    assert gain == expected[1] and valid == expected[2] and physical.to_dict() == module.parent_circuit()
    assert audit['parent_contrast_applied_once'] and audit['class_column_transfer_applied']
    assert not np.any(schedule[:500]) and not np.any(schedule[10500:])
    assert not np.any(schedule[:, 1:])
    changed = deepcopy(batch); changed['setting']['contrast'] = .25
    with pytest.raises(ValueError): module.batch_input(cap, changed, cfg)


def test_nominal_controls_bypass_column_transfer(tmp_path, monkeypatch):
    cap, _, _, cfg, _ = setup(tmp_path, monkeypatch)
    batch = image_batch(cap, 'dog_more')
    batch['items'][0] = dict(control='equal', source_id='control')
    _, _, valid, _, schedule, audit = module.batch_input(cap, batch, cfg)
    assert valid == [0] and not audit['class_column_transfer_applied']
    assert audit['nominal_controls_are_direct_class_rates_bypassing_transfer']
    np.testing.assert_allclose(schedule[500:10500, 0], 40.)
    assert audit['parameters'] is None and audit['human_supervision_used']


def test_native_domain_and_changed_intrinsics_fail_without_clipping(tmp_path, monkeypatch):
    raw = np.full((540, 30, 3), 30., dtype=np.float64)
    cap, _, _, cfg, _ = setup(tmp_path, monkeypatch, raw=raw)
    batch = image_batch(cap, 'dog_more')
    with pytest.raises(ValueError, match='domain|physical|probability|Bernoulli'):
        module.batch_input(cap, batch, cfg)
    changed = deepcopy(batch); changed['setting']['circuit']['tau_nmda_ms'] = 110.
    with pytest.raises(ValueError, match='intrinsic'):
        module.batch_input(cap, changed, cfg)


def test_manifest_does_not_accept_a_target_file(tmp_path, monkeypatch):
    _, _, load, _, _ = setup(tmp_path, monkeypatch)
    (tmp_path / 'class_column_evidence' / 'human_targets.json').write_text('[]')
    with pytest.raises(ValueError, match='manifest-only'):
        load()


def test_cached_parent_center_replays_saved_native_evidence_when_available():
    """Frozen model/stimulus inputs only: no human outcomes or new simulation."""
    work = Path(__file__).resolve().parents[2] / 'work'
    portable = work / ('kaggle_parallel_vision/20261031t201300z-incumbent-wang-'
                       '20261103t103824z/portable/human_evidence')
    inventory = work / ('kaggle_parallel_vision/goal33-Ax-native-20261104t233000z/'
                        'artifact_inventory/wang-g33ax-3c-t11.json')
    if not portable.is_dir() or not inventory.is_file():
        pytest.skip('Optional exact frozen parent/archive is not present')
    parent = module.load_parent(portable, module.PARENT_MANIFEST_SHA256,
                                '3class', module.CHECKPOINT_SHA256)
    inv = json.loads(inventory.read_text(encoding='utf-8'))
    assert inv['session_status'] == 'COMPLETE' and inv['backup_complete']
    bound = {}
    for item in inv['files']:
        if item['name'] in ('human_outputs/batches/batch_0005/activity.npz',
                            'human_outputs/batches/batch_0005/batch.json'):
            path = Path(item['local_path'])
            assert item['backup_status'] in ('downloaded', 'verified')
            assert path.stat().st_size == item['downloaded_bytes']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
            bound[item['name']] = path
    assert len(bound) == 2
    batch = json.loads(bound['human_outputs/batches/batch_0005/batch.json'].read_text())
    raw = parent.arrays['source_0']['test_noisy']
    e = .25*raw + .75*raw.mean(2, keepdims=True)
    center = transfer.transform(e, dict(u_cow=0., u_dog=0.))
    expected = np.zeros((20, 30, 3), dtype=np.float64)
    for slot, item in enumerate(batch['items']):
        if item is None:
            continue
        assert all(item[k] == parent.samples['test_noisy'][item['index']][k]
                   for k in ('source_id', 'label', 'noise_level'))
        expected[slot] = center[item['index']]
    with np.load(bound['human_outputs/batches/batch_0005/activity.npz'], allow_pickle=False) as saved:
        np.testing.assert_array_equal(expected, saved['input_evidence'])
        assert float(saved['gain_hz']) == 640./module.POSITIVE_SCALE95
    assert batch['setting']['circuit'] == module.parent_circuit()
