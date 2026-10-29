"""Connected-run reporting and actual timed-argument contract without GPU work."""
import subprocess
import sys

import numpy as np

from bridge.runner import make_repeat_items, metrics
from bridge.schedule import construct_schedule


def test_runner_import_starts_no_simulation_or_classifier_runtime():
    result = subprocess.run([sys.executable, "-c",
        "import bridge.runner,sys; assert 'brian2' not in sys.modules; assert 'torch' not in sys.modules; assert 'sklearn' not in sys.modules"],
        capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_metrics_keep_ties_and_timeouts_in_class_denominators():
    rows = [dict(label=0, choice=0, tie=False, timeout=False, neural_latency_ms=100., rate_gap_hz=5.),
            dict(label=0, choice=-1, tie=False, timeout=True, neural_latency_ms=None, rate_gap_hz=None),
            dict(label=1, choice=-1, tie=True, timeout=False, neural_latency_ms=200., rate_gap_hz=None),
            dict(label=1, choice=1, tie=False, timeout=False, neural_latency_ms=300., rate_gap_hz=7.),
            dict(label=2, choice=0, tie=False, timeout=False, neural_latency_ms=400., rate_gap_hz=8.),
            dict(label=2, choice=2, tie=False, timeout=False, neural_latency_ms=500., rate_gap_hz=10.)]
    result = metrics(rows, ["cow", "dog", "horse"])
    assert result["confusion_matrix"] == [[1, 0, 0, 0, 1], [0, 1, 0, 1, 0], [1, 0, 1, 0, 0]]
    assert result["accuracy"] == .5 and result["balanced_accuracy"] == .5
    assert result["recall"] == [.5, .5, .5]
    assert result["ties"] == 1 and result["no_decisions"] == 1
    assert "not observed human" in result["timing"]


def test_repeat_manifest_is_deterministic_matched_and_has_five_distinct_native_slots():
    samples = {"test_clean": [], "test_noisy": []}
    for label in range(3):
        for source in range(5):
            identity = f"{label}/{4-source}"
            samples["test_clean"].append(dict(label=label, source_id=identity, noise_level=0.))
            for noise in (.2, .8):
                samples["test_noisy"].append(dict(label=label, source_id=identity, noise_level=noise))
    cache = dict(classes=["cow", "dog", "horse"], samples=samples)
    items = make_repeat_items(cache)
    assert items == make_repeat_items(cache) and len(items) == 120
    groups = {}
    for index, item in enumerate(items):
        row = samples[item["split"]][item["index"]]
        key = (row["source_id"], item["split"])
        groups.setdefault(key, []).append((item["repeat"], index % 20))
        if item["split"] == "test_noisy":
            assert row["noise_level"] == .8
    assert len(groups) == 24
    for values in groups.values():
        assert [repeat for repeat, slot in values] == list(range(5))
        assert len({slot for repeat, slot in values}) == 5
    assert {source for source, split in groups} == {f"{label}/{i}" for label in range(3) for i in range(4)}
    for source in {source for source, split in groups}:
        assert groups[(source, "test_clean")] == groups[(source, "test_noisy")]


def test_bridge_schedule_and_padding_pass_real_brian_timed_hz_contract():
    import brian2 as br
    from brian2.devices.cpp_standalone.device import CPPStandaloneDevice
    from brian2.units.fundamentalunits import get_dimensions
    from decision.config import WangConfig
    from decision.inputs import RateSchedule
    from decision.model import WangNetwork
    config = WangConfig(3)
    evidence = np.zeros((20, 30, 3))
    evidence[:4, :, 1] = np.arange(1, 31)
    schedule = RateSchedule(construct_schedule(evidence, 2.))
    zeros = np.zeros((30000, 20 * 4))
    stimulus = br.TimedArray(zeros * br.Hz, dt=.1 * br.ms)
    bundle = WangNetwork(config, None, None, None, {}, stimulus, "cuda_standalone", "population_exact", {}, {})
    arguments = bundle.run_args(schedule)
    assert get_dimensions(arguments[stimulus]) == get_dimensions(br.Hz)
    _, _, _, prepared = CPPStandaloneDevice()._prepare_timed_array_run_arg(stimulus, arguments[stimulus])
    assert prepared.shape == (30000, 80)
    unpacked = prepared.reshape(30000, 20, 4)
    assert not unpacked[:, 4:].any()
    assert not unpacked[:, :, 3].any()
    assert not unpacked[:500].any() and not unpacked[5500:].any()
    assert unpacked[500, 0, 1] == 2 and unpacked[5499, 0, 1] == 60
