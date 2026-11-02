import numpy as np
import pytest
from bridge.input_compression_capsule import checked_spec, transform
from copy import deepcopy


def test_zero_totals_causality_and_class_permutation():
    e = np.random.default_rng(0).uniform(0, 20, (30, 4)); e[4] = 0
    spec = dict(contrast_fraction=.0625, gain_fraction=.5)
    y = transform(e, spec)
    assert np.array_equal(y[4], np.zeros(4))
    assert np.allclose(y.sum(1), .5 * e.sum(1))
    changed = e.copy(); changed[15:] *= 20
    assert np.array_equal(transform(changed, spec)[:15], y[:15])
    order = [3, 0, 2, 1]
    assert np.allclose(transform(e[:, order], spec), y[:, order])


def test_full_and_prefix_class_ranks_are_preserved_not_new_information():
    e = np.random.default_rng(1).exponential(2., (30, 3))
    for c in (.0625, .25, .5):
        y = transform(e, dict(contrast_fraction=c, gain_fraction=.5))
        assert np.array_equal(e.cumsum(0).argmax(1), y.cumsum(0).argmax(1))
        assert np.allclose(y[:, 0] - y[:, 1], .5 * c * (e[:, 0] - e[:, 1]))
    assert np.array_equal(transform(e, dict(contrast_fraction=1., gain_fraction=1.)), e)


@pytest.mark.parametrize('spec', [dict(contrast_fraction=0, gain_fraction=1),
    dict(contrast_fraction=1.1, gain_fraction=1), dict(contrast_fraction=.25, gain_fraction=float('nan')),
    dict(contrast_fraction=.25, gain_fraction=1, label=1)])
def test_invalid_or_outcome_dependent_parameters_rejected(spec):
    with pytest.raises(ValueError):
        checked_spec(spec)


@pytest.mark.parametrize('k', [3, 4])
def test_native_slots_and_candidate_identity_are_outcome_independent(k):
    from tests.test_shared_variability_native import inputs
    from behavioral.research.input_compression_plan import make_plan, reconstruct_plan, SETTINGS, BACKEND, NATIVE_SEED
    from behavioral.research.current_noisy_r10 import make_plan as reference_plan
    cap, candidate, _ = inputs(k)
    plan = make_plan(cap, f'{k}class', candidate, SETTINGS[f'{k}class'])
    original = reference_plan(cap, f'{k}class', candidate, shard_index=0, shard_count=1)
    paired = {i['index']: s for b in original['batches'][2:] for s, i in enumerate(b['items'])
              if i is not None and i['repeat'] == 0}
    actual = {}
    for b in plan['batches'][3:]:
        for s, i in enumerate(b['items']):
            if i is not None:
                assert s == paired[i['index']] == i['expected_slot'] and i['repeat'] == 0
                key = b['setting']['id'], i['index']
                assert key not in actual
                actual[key] = True
    assert len(actual) == 3 * 180 * k
    assert original['batches'][2]['items'] == plan['batches'][2]['items']
    job = dict(tasks=[f'{k}class'], native_execution=BACKEND, native_seed=NATIVE_SEED, native_plan=plan,
               required_GPU_workers=2, recurrent_fitting=False, snn_training=False, human_data_uploaded=False)
    assert reconstruct_plan(job, cap) == plan
    for row in cap.samples['test_noisy']:
        row['label'] = (row['label'] + 1) % k; row['human_choice'] = 0
    changed = make_plan(cap, f'{k}class', candidate, SETTINGS[f'{k}class'])
    assert plan['candidates'] == changed['candidates']
    slots = lambda p: [[None if i is None else (i['source_id'], i.get('index'), i['repeat'], i.get('expected_slot'))
                       for i in b['items']] for b in p['batches']]
    assert slots(plan) == slots(changed)


def test_physical_schedule_control_bypass_and_unchanged_anchor():
    from tests.test_shared_variability_capsule import inputs
    from behavioral.research.connector_gpu import batch_input as old_input
    from bridge.input_compression_capsule import batch_input
    cap, batch, cfg = inputs('unchanged')
    batch['setting'].pop('sensory_variability')
    batch['setting']['input_compression'] = dict(contrast_fraction=1., gain_fraction=1.)
    old, actual = old_input(cap, batch, cfg), batch_input(cap, batch, cfg)
    for i in (0, 4):
        assert np.array_equal(old[i], actual[i])
    assert old[1:4] == actual[1:4]
    batch['setting']['input_compression'] = dict(contrast_fraction=.0625, gain_fraction=.5)
    changed = batch_input(cap, batch, cfg)
    assert not np.any(changed[4][:500]) and not np.any(changed[4][10500:])
    assert not np.any(changed[0][-2:]) and not np.any(changed[0][:, 5])
    assert np.allclose(changed[0].sum(2), .5 * old[0].sum(2))
    control = deepcopy(batch); control['items'] = [dict(control='equal') for _ in range(20)]
    e, gain, _, _, _, audit = batch_input(cap, control, cfg)
    assert np.array_equal(e * gain, np.full((20, 30, 3), 40.))
    assert all(not a['input_compression_applied'] for a in audit['trials'])
