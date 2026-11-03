"""Scientific selection guards without human outcomes or neural reruns."""
import json

import numpy as np
import pytest

from tools import calibrate_time_scale_control_readout as producer
from tools import review_time_scale_control_readout as reviewer


@pytest.fixture
def synthetic_controls(tmp_path, monkeypatch):
    clock = np.arange(4001) * .1
    policy = dict(rule='gated_sustained_same_winner', threshold_hz=20.,
                  margin_hz=0., dwell_ms=50., gate_fraction=.25)
    items = [dict(control='preferred', preferred=i % 3) for i in range(15)] + [None] * 5
    interpretation = ('Minimal nominal 40 Hz control responsiveness, not a statistical capacity proof '
                      'or human-fit acceptance criterion.')
    preferred = dict(n=15, unique_fraction=1., preferred_accuracy=1., recall=[1., 1., 1.],
                     eligible=True, interpretation=interpretation)
    cases = [dict(candidate=dict(id=f'case-{i}'), background_crossings=20,
                  preferred_control=preferred.copy(), readout_eligible=False) for i in range(4)]
    reg = dict(thresholds_hz=[10., 15., 20., 25., 30., 35., 40.])
    registration = tmp_path / 'registration.json'
    registration.write_text('{}', encoding='utf-8')
    raw = tmp_path / 'controls.json'
    raw.write_text('{}', encoding='utf-8')
    background = np.zeros((20, 3, len(clock)))
    # The native rule requires a strict threshold crossing: use36, not35,
    # so the35Hz setting still responds to the background control.
    background[:, 0, :] = 36.
    stimulus = np.zeros_like(background)
    for i in range(15):
        stimulus[i, i % 3, :] = 50.

    def inputs(_):
        return reg, dict(candidates=cases), {}, {}

    def batches(*_):
        return dict(decision_readout=policy), [
            dict(batch=dict(index=0, phase='background_control'), rates=background,
                 clock=clock, raw_artifact=producer.bind(raw)),
            dict(batch=dict(index=1, phase='rotating_control', items=items), rates=stimulus,
                 clock=clock, raw_artifact=producer.bind(raw)),
        ]

    for module in (producer, reviewer):
        monkeypatch.setattr(module, 'inputs', inputs)
        monkeypatch.setattr(module, 'control_batches', batches)
    return registration, background, stimulus, cases


def test_neural_only_selection_preserves_fixed20_failures_and_changes_only_threshold(
        synthetic_controls, tmp_path):
    registration, _, _, _ = synthetic_controls
    result = producer.run(registration, tmp_path / 'selection')
    assert result['raw_human_outcomes_read'] is False
    assert result['image_trajectories_read'] is False
    assert result['new_neural_paths'] == 0
    assert result['new_observer_fits'] == 0
    for case in result['cases']:
        assert case['original_fixed20_eligible'] is False
        assert case['selected_threshold_hz'] == 40.
        assert case['selected_policy']['dwell_ms'] == 50.
        assert case['selected_policy']['gate_fraction'] == .25
    proof = reviewer.review(tmp_path / 'selection/selection.json', tmp_path / 'proof.json')
    assert proof['status'] == 'verified'
    assert proof['all_original_fixed20_failures_retained'] is True
    with pytest.raises(FileExistsError):
        producer.run(registration, tmp_path / 'selection')


def test_high_preferred_accuracy_cannot_override_missing_class_responsiveness(
        synthetic_controls, tmp_path):
    registration, background, stimulus, cases = synthetic_controls
    background[:] = 0.
    stimulus[:, 2, :] = 0.
    for case in cases:
        case['background_crossings'] = 0
        case['preferred_control'].update(unique_fraction=2/3, preferred_accuracy=2/3,
                                         recall=[1., 1., 0.], eligible=False)
    result = producer.run(registration, tmp_path / 'no-class')
    assert all(case['selected_threshold_hz'] is None for case in result['cases'])


def test_independent_review_rejects_unregistered_dwell_change(synthetic_controls, tmp_path):
    registration, _, _, _ = synthetic_controls
    result = producer.run(registration, tmp_path / 'tamper')
    result['cases'][0]['selected_policy']['dwell_ms'] = 100.
    path = tmp_path / 'tamper/selection.json'
    path.write_text(json.dumps(result), encoding='utf-8')
    with pytest.raises(ValueError, match='dwell/gate/window'):
        reviewer.review(path, tmp_path / 'rejected.json')
