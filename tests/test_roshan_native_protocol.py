"""Exercise the 500 ms native math without a GPU submission."""

import numpy as np
import pytest

from behavioral.research import roshan_native_protocol as protocol
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from tools import final_wang_kaggle_gpu as native


def short_config(k=3, batch_size=2):
    return WangConfig(k, batch_size=batch_size, total_neurons=1000 * k, stim_off_ms=550.)


@pytest.mark.parametrize("k", [3, 4])
def test_all_ordered_bins_preserve_expected_sensory_events_and_silence(k):
    cfg = short_config(k)
    evidence = np.arange(30 * 2 * k, dtype=float).reshape(2, 30, k) / 20.
    evidence[1, :, -1] = 0.
    gain = 3.
    selected = protocol.make_protocol()
    old = construct_schedule(evidence, gain, offset_ms=1050.)
    current = protocol.stimulus_schedule(evidence, gain, cfg, selected)
    current_ticks = protocol.bin_ticks(cfg.dt_ms, 500.)
    old_ticks = protocol.bin_ticks(cfg.dt_ms, 1000.)
    assert current.shape == (30000, 2, k)
    assert current_ticks[0] == 500 and current_ticks[-1] == 5500
    assert len(current_ticks) == 31 and set(np.diff(current_ticks)) == {166, 167}
    assert not current[:500].any() and not current[5500:].any() and not current[:, 1, -1].any()
    for i, (start, end) in enumerate(zip(current_ticks[:-1], current_ticks[1:], strict=True)):
        assert np.all(current[start:end] == current[start])
        np.testing.assert_allclose(current[start] * (end - start),
                                   old[old_ticks[i]] * (old_ticks[i + 1] - old_ticks[i]), rtol=4 * np.finfo(float).eps)


def test_keep_rate_and_known_nominal_controls_are_exactly_baseline_hz():
    cfg = short_config()
    control = np.full((2, 30, 3), 10.)
    kept = protocol.stimulus_schedule(control, 4., cfg, protocol.make_protocol(rate_dose="keep_rate"))
    native_control = protocol.stimulus_schedule(control, 4., cfg, protocol.make_protocol(), control=True)
    assert np.array_equal(native_control, kept)
    assert np.all(kept[500:5500] == 40.)
    with pytest.raises(ValueError, match="native integration clock"):
        protocol.stimulus_schedule(control, 4., WangConfig(3, batch_size=2, stim_off_ms=1050.), protocol.make_protocol())
    with pytest.raises(ValueError, match="Bernoulli"):
        protocol.stimulus_schedule(control * 1000., 40., cfg, protocol.make_protocol())


def test_causal_per_neuron_crossing_has_strict_threshold_tie_and_no_dwell():
    cfg = short_config(batch_size=4)
    times = np.arange(8000, dtype=float) * cfg.dt_ms
    counts = np.zeros((4, 3, len(times)), dtype=np.uint16)
    # 450 recent events / (360 neurons * .05 seconds) is exactly 25 Hz.
    counts[0, 0, [400, 500]] = 225
    counts[0, 0, 501] = 1
    counts[1, :2, 500] = 300
    counts[1, :2, 501] = 200
    counts[2, 1, 7000:7002] = 300
    actual = protocol.decode(counts, times, cfg, protocol.make_protocol())
    np.testing.assert_array_equal(actual["choice"], [0, -1, 1, -1])
    np.testing.assert_array_equal(actual["tie"], [False, True, False, False])
    np.testing.assert_array_equal(actual["timeout"], [False, False, False, True])
    np.testing.assert_allclose(actual["neural_latency_ms"][[0, 2]], [.1, 650.1], atol=1e-8)
    assert np.isnan(actual["confidence_rate_gap_hz"][[1, 3]]).all()
    lower = protocol.decode(counts, times, cfg, protocol.make_protocol(threshold_hz=24.))
    assert lower["neural_latency_ms"][0] == 0.


def test_short_protocol_cannot_reuse_legacy_or_different_threshold_proofs():
    task = "3class"
    physical = native.incumbent(task).to_dict()
    geometry = dict(schema=native.GEOMETRY_SCHEMA, task=task, total_neurons=3000, center=physical)
    geometry.update(geometry_sha256=native.digest(geometry))
    old_key = native.digest(dict(geometry_sha256=geometry["geometry_sha256"], parameters=physical))
    selected = protocol.make_protocol()
    alternate = protocol.make_protocol(threshold_hz=30.)
    assert native.trial_identity(physical, geometry) == old_key
    assert len({native.trial_identity(physical, geometry, spec) for spec in (None, selected, alternate)}) == 3
    assert len({native.batch_identity("data", [], physical, 7, [0], geometry, spec)
                for spec in (None, selected, alternate)}) == 3
    assert native.native_config(task, 7, geometry, selected).stim_off_ms == 550.
    assert native.native_config(task, 7, geometry).stim_off_ms == 1050.
    with pytest.raises(ValueError, match="fresh sized"):
        native.protocol_for_job({"native_protocol": selected}, None)
    with pytest.raises(ValueError, match="registered hash"):
        native.protocol_for_job({"native_protocol": dict(selected, threshold_hz=30.)}, geometry)


@pytest.mark.parametrize("k", [3, 4])
def test_bounded_strong_preferred_probe_preserves_other_physical_inputs(k):
    from behavioral.research.intrinsic_plan import control_evidence
    from behavioral.research.wang_accuracy_dt_stage import physical_protocol_sha256, threshold_protocols

    default = protocol.make_protocol()
    selected = protocol.make_protocol(positive_control=protocol.DIRECT_PREFERRED_CONTROL)
    gain = 7.25
    cfg = short_config(k)
    assert "positive_control" not in default
    assert protocol.positive_control_name(default) == "40 Hz"
    assert protocol.positive_control_name(selected) == "240/40 Hz"
    assert physical_protocol_sha256(selected) != physical_protocol_sha256(default)
    logical = protocol.at_threshold(selected, 22.5)
    assert logical == threshold_protocols(selected, (22.5,))["22.5"]
    assert logical["protocol_sha256"] != selected["protocol_sha256"]
    assert physical_protocol_sha256(selected) == physical_protocol_sha256(logical)
    probe_item = dict(control="preferred", preferred=k-1)
    new = protocol.control_evidence_for_protocol(probe_item, k, gain, selected)
    baseline = protocol.control_evidence_for_protocol(probe_item, k, gain, default)
    np.testing.assert_array_equal(baseline, control_evidence(probe_item, k, gain))
    schedule = protocol.stimulus_schedule(np.stack([new, new]), gain, cfg, selected, control=True)
    np.testing.assert_allclose(schedule[500:5500, :, :-1], 40., rtol=1e-15)
    np.testing.assert_allclose(schedule[500:5500, :, -1], 240., rtol=1e-15)
    assert not schedule[:500].any() and not schedule[5500:].any()
    for kind in ("background", "equal"):
        item = dict(control=kind)
        np.testing.assert_array_equal(protocol.control_evidence_for_protocol(item, k, gain, selected),
                                      control_evidence(item, k, gain))
    image = np.ones((2, 30, k))
    np.testing.assert_array_equal(protocol.stimulus_schedule(image, gain, cfg, selected),
                                  protocol.stimulus_schedule(image, gain, cfg, default))
    with pytest.raises(ValueError, match="Unregistered native positive control"):
        protocol.make_protocol(positive_control="unsupported-positive-control")
