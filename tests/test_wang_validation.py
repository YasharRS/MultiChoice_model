"""Focused gate tests; the full-size local audit is run once as an artifact job."""
import json

import numpy as np
import pytest

from decision.config import WangConfig
from decision.validation import (
    _batch_inputs, _category_permutation, _load_reference, _permute_inputs,
    _undo_category_permutation, compare_snapshots, deterministic_replay,
)


def test_replay_is_deterministic_on_grid_and_contains_simultaneous_events():
    cfg = WangConfig(3, batch_size=1, duration_ms=20, stim_on_ms=5, stim_off_ms=15)
    first, second = deterministic_replay(cfg), deterministic_replay(cfg)
    for name, (indices, times) in first[0].items():
        np.testing.assert_array_equal(indices, second[0][name][0])
        np.testing.assert_array_equal(times, second[0][name][1])
        np.testing.assert_allclose(times / cfg.dt_ms, np.rint(times / cfg.dt_ms))
        assert len(set(zip(indices, np.rint(times / cfg.dt_ms).astype(int)))) == len(indices)
    assert np.all(first[0]["stimulus_e"][1][:720] == 5)
    assert np.all(first[1][[0, 240, 480, 720]] == -49)
    assert first[2][0] == -49


def test_batch_replay_offsets_sources_without_changing_times():
    cfg = WangConfig(2, batch_size=1, duration_ms=20, stim_on_ms=5, stim_off_ms=15)
    first = deterministic_replay(cfg)
    second = deterministic_replay(cfg, seed=999)
    replay, e, i = _batch_inputs(first, second, cfg)
    assert e.shape == (3200,) and i.shape == (800,)
    for name, count in (("background_e", 1600), ("background_i", 400), ("stimulus_e", 1600)):
        indices, times = replay[name]
        selected = indices >= count
        assert selected.sum() == len(second[0][name][0])
        np.testing.assert_array_equal(indices[selected] - count, second[0][name][0])
        np.testing.assert_array_equal(times[selected], second[0][name][1])


def test_category_permutation_preserves_nonselective_and_reorders_initial_state():
    cfg = WangConfig(4, batch_size=1, duration_ms=20, stim_on_ms=5, stim_off_ms=15)
    inputs = deterministic_replay(cfg)
    permutation, mapping = _category_permutation(cfg)
    changed = _permute_inputs(inputs, mapping)
    np.testing.assert_array_equal(mapping[960:], np.arange(960, 1600))
    np.testing.assert_array_equal(changed[1][mapping], inputs[1])
    np.testing.assert_array_equal(changed[2], inputs[2])
    assert permutation.tolist() == [3, 1, 2, 0]


def test_fixed_tolerances_reject_voltage_error_wrong_spikes_and_nonfinite():
    reference = {"e_state_V_mV": np.array([[-55., -54.]]),
                 "e_spike_indices": np.array([0]), "e_spike_times_ms": np.array([.5])}
    candidate = {key: value.copy() for key, value in reference.items()}
    assert compare_snapshots(reference, candidate)["passed"]
    candidate["e_state_V_mV"][0, 1] += .01
    assert not compare_snapshots(reference, candidate)["passed"]
    candidate = {key: value.copy() for key, value in reference.items()}
    candidate["e_spike_times_ms"][0] = .6
    assert not compare_snapshots(reference, candidate)["passed"]
    candidate["e_state_V_mV"][0, 1] = np.nan
    assert not compare_snapshots(reference, candidate)["passed"]


def test_missing_or_failed_cpu_reference_cannot_authorize_gpu_gate(tmp_path):
    manifest = {"schema": "wang_deterministic_replay_reference_v1", "local_validation_passed": False}
    (tmp_path / "reference_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="passing local"):
        _load_reference(tmp_path)
