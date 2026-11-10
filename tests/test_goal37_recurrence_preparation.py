"""Independent input/provenance controls; synthetic arrays and files only."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from behavioral.pilot.common import fingerprint
from behavioral.research import recurrence_interaction_domain as domain
from behavioral.research.recurrence_interaction_ax import identity_hash
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from tools import review_goal37_recurrence_preparation as review


def fake_capsule(k):
    case = 'source_0' if k == 3 else 'causal-kernel'
    evidence = np.arange(2*30*k, dtype=np.float64).reshape(2, 30, k)/1000
    samples = [dict(source_id=str(i)+'/original.jpg', label=i, noise_level=.68) for i in range(2)]
    return SimpleNamespace(cases={case: dict(positive_scale95=1.1304641207245285)},
        arrays={case: dict(test_noisy=evidence)}, samples=dict(test_noisy=samples)), case


def image_batch(k):
    capsule, name = fake_capsule(k); task = f'{k}class'
    items = [None]*20
    for slot, index in ((0, 0), (5, 1)):
        items[slot] = dict(split='test_noisy', index=index, repeat=0, expected_slot=slot,
                           **capsule.samples['test_noisy'][index])
    return capsule, dict(setting=dict(evidence_case=name, gain=16. if k == 3 else 8.,
        contrast=.25 if k == 3 else 1., window_ms=1000., circuit=domain.anchor(task).to_dict()), items=items)


@pytest.mark.parametrize('k', [3, 4])
def test_independent_all30_bins_order_Hz_padded_zero_and_exact_clock(k):
    capsule, batch = image_batch(k)
    cfg = WangConfig(k, stim_off_ms=1050)
    e, gain, slots, physical, schedule = review.manual_program(capsule, batch, cfg)
    assert slots == [0, 5] and schedule.dtype == np.float64
    assert schedule.shape == (30000, 20, k) and not np.any(schedule[:500]) and not np.any(schedule[10500:])
    assert not np.any(schedule[:, 1:5])
    assert np.array_equal(schedule, construct_schedule(e, gain, offset_ms=1050))
    assert physical.to_dict() == batch['setting']['circuit']
    raw = capsule.arrays[batch['setting']['evidence_case']]['test_noisy'][0]
    assert np.allclose(e[0].sum(axis=1), raw.sum(axis=1), rtol=0, atol=1e-15)
    assert np.array_equal(schedule[500], e[:, 0]*gain)
    assert np.array_equal(schedule[10499], e[:, 29]*gain)


def test_zero_and_future_evidence_cannot_manufacture_past_input():
    capsule, batch = image_batch(3); cfg = WangConfig(3, stim_off_ms=1050)
    baseline = review.manual_program(capsule, batch, cfg)[4]
    evidence = capsule.arrays['source_0']['test_noisy']
    evidence[:, 20:] += .5
    changed = review.manual_program(capsule, batch, cfg)[4]
    assert np.array_equal(changed[:500+round(10000*20/30)], baseline[:500+round(10000*20/30)])
    evidence[:] = 0
    assert not np.any(review.manual_program(capsule, batch, cfg)[4])
    evidence[:] = 1e6
    with pytest.raises(ValueError, match='no clipping'):
        review.manual_program(capsule, batch, cfg)


def test_nominal_controls_are_rates_not_class_probabilities():
    capsule, batch = image_batch(4); cfg = WangConfig(4, stim_off_ms=1050)
    batch['items'] = [dict(control='background')]+[dict(control='equal')]+[
        dict(control='preferred', preferred=(slot-2) % 4) for slot in range(2, 20)]
    e, gain, _, _, schedule = review.manual_program(capsule, batch, cfg)
    assert not np.any(schedule[:, 0])
    assert np.allclose(schedule[500, 1], 40, rtol=0, atol=1e-12)
    assert np.allclose(schedule[500, 2], [50.24, 40*(1-.256/3), 40*(1-.256/3), 40*(1-.256/3)])
    assert np.array_equal(schedule[500], e[:, 0]*gain)


def source_fixture(tmp_path, wrong_payload=False, private=True):
    source = tmp_path/'source'; source.mkdir()
    payload = b'no human observations; immutable module\n'
    (source/'model.py').write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    manifest = dict(files={'model.py': digest}, fixed_SNN_and_connector=True,
                    **dict.fromkeys(review.SOURCE_FLAGS, False))
    if not private:
        manifest['human_response_targets_included'] = True
    raw = json.dumps(manifest).encode(); (source/'source_manifest.json').write_bytes(raw)
    bundle = tmp_path/'source.zip'
    with zipfile.ZipFile(bundle, 'x') as z:
        z.writestr('source_manifest.json', raw); z.writestr('model.py', b'changed' if wrong_payload else payload)
    return source, bundle, dict(source_sha256={'model.py': digest})


def test_source_zip_origin_registration_integrity_and_privacy(tmp_path):
    source, bundle, reg = source_fixture(tmp_path)
    proof = review.source_bundle(bundle, source, reg)
    assert proof['files'] == 1 and proof['source_bytes'] == (source/'model.py').stat().st_size
    (source/'model.py').write_bytes(b'changed')
    with pytest.raises(ValueError, match='payload differs'):
        review.source_bundle(bundle, source, reg)
    assert not any(review.safe_member(n) for n in ('../secrets', '/absolute', 'C:/escape', 'a\\b', None))


def test_source_has_no_uninventoried_target_or_changed_bytes(tmp_path):
    folder = tmp_path/'payload'; folder.mkdir(); source, bundle, reg = source_fixture(folder, wrong_payload=True)
    with pytest.raises(ValueError, match='payload differs'): review.source_bundle(bundle, source, reg)
    folder = tmp_path/'private'; folder.mkdir(); source, bundle, reg = source_fixture(folder, private=False)
    with pytest.raises(ValueError, match='no human observations'): review.source_bundle(bundle, source, reg)


def test_reserved_request_binds_exact_physics_history_and_method(tmp_path):
    task = '3class'; unit = [.2, .4, .8]
    reg = dict(path='synthetic registration', sha256='b'*64)
    identity = dict(task=task, context='source_0', head_sha256=domain.HEADS[task], objective_sha256='b'*64,
                    support_sha256=domain.SUPPORT[task], anchor_sha256=domain.anchor_signature(task))
    digest = identity_hash(identity); key = domain.key(task, 'source_0', unit)
    point = dict(parameter_key=key, unit_point=unit, parameters=domain.circuit(task, unit).to_dict(),
        status='pending', objective=None, method='Ax_Sobol_initialization', trial_index=1,
        evaluation_key=fingerprint(dict(identity_sha256=digest, parameter_key=key)))
    state = dict(identity=identity, identity_sha256=digest, records=[point]); history = deepcopy(state)
    for name, data in (('state', state), ('history', history)):
        (tmp_path/(name+'.json')).write_text(json.dumps(data))
    group = dict(identity=identity, identity_sha256=digest, context='source_0', candidates=[point],
        ax_state_binding=review.bind(tmp_path/'state.json'), history_binding=review.bind(tmp_path/'history.json'))
    spec = dict(point, parameter_order=list(domain.ORDER), optimizer_identity_sha256=digest)
    assert review.point_request(group, spec, reg, task) == point
    bad = deepcopy(spec); bad['method'] = 'substituted method'
    with pytest.raises(ValueError, match='exact pending Ax reservation'):
        review.point_request(group, bad, reg, task)
    bad = deepcopy(spec); bad['parameters']['gaba_decay_ms'] = 5.5
    with pytest.raises(ValueError): review.point_request(group, bad, reg, task)


def test_cpu_fixture_requires_new_physical_point_and_anchor_both_slot_orders(tmp_path, monkeypatch):
    import decision.protected_kinetic_validation as physical
    folder = tmp_path/'fixtures'; folder.mkdir()
    (folder/'index.json').write_text('{}'); (folder/'report.json').write_text('{"passed":true}')
    candidate, baseline = domain.circuit('4class', [.2, .3, .8]).to_dict(), domain.anchor('4class').to_dict()
    index = dict(original_report=dict(sha256=review.sha(folder/'report.json')))
    cases = dict(ab=dict(parameters=[baseline, candidate]), ba=dict(parameters=[candidate, baseline]))
    actual = dict(config=asdict(WangConfig(4, batch_size=2, duration_ms=10)), cases=cases)
    monkeypatch.setattr(physical, 'load_index', lambda *args: (index, actual))
    job = dict(synaptic_CPU_reference=dict(relative_directory='fixtures', manifest_sha256=review.sha(folder/'report.json')),
               CPU_portable_index_sha256=review.sha(folder/'index.json'))
    assert review.cpu_fixtures(job, tmp_path, '4class', dict(parameters=candidate))['exact_point_and_anchor_both_slot_orders']
    del cases['ba']
    with pytest.raises(ValueError, match='both actual CPU slot orders'):
        review.cpu_fixtures(job, tmp_path, '4class', dict(parameters=candidate))
