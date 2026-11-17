"""Regression checks for stage nesting, neural repeat identity and exact readout reuse."""

import copy

import numpy as np
import pytest

from behavioral.research import roshan_native_protocol as protocol
from behavioral.research.wang_accuracy_dt_stage import (
    NOISES, activity_identity, compact_plan, decode_thresholds, image_ids_for_phase,
    phase_batches, verify_compact_plan,
)
from decision.config import WangConfig


def archive(c):
    rows = []
    split = dict(train_sources=[], held_sources=[], train_image_ids=[], held_image_ids=[])
    for label in range(c):
        for i in range(36):
            source = f"{label}/{i}"
            key = "train" if i < 28 else "held"
            split[f"{key}_sources"].append(source)
            for noise_level in NOISES:
                index = len(rows)
                split[f"{key}_image_ids"].append(index)
                rows.append(dict(index=index, label=label, source_id=source, noise_level=noise_level))
    repeats = [dict(repeat=n, seed=456, batches=[
        [dict(row, repeat=n, expected_slot=j) for j, row in enumerate(rows[i:i+20])]
        for i in range(0, len(rows), 20)
    ]) for n in range(10)]
    return dict(repeats=repeats, anchors={"456": {}}), split


@pytest.mark.parametrize("k", [3, 4])
def test_compact_phase_prefixes_share_streams_without_duplicate_repeats(k):
    original, split = archive(k)
    task = f"{k}class"
    plan = compact_plan(original, task, split, "a" * 64)
    assert verify_compact_plan(plan, task) == plan["phase_manifest"]
    assert plan == compact_plan(original, task, split, "a" * 64)
    assert image_ids_for_phase(plan, "train_full") == split["train_image_ids"]
    rows0 = plan["repeats"][0]["batches"]
    for phase, n in dict(train40=8, train100=20, train_full=28, all=36).items():
        rows = [row for batch in rows0[:phase_batches(plan, phase)] for row in batch]
        for label in range(k):
            sources = {}
            for row in rows:
                if row["label"] == label:
                    sources.setdefault(row["source_id"], set()).add(row["noise_level"])
            assert len(sources) == n and all(levels == set(NOISES) for levels in sources.values())
    corrupted = copy.deepcopy(plan)
    corrupted["repeats"][0]["batches"][0][0]["expected_slot"] = 9
    with pytest.raises(ValueError, match="registered compact plan changed"):
        verify_compact_plan(corrupted, task)


def test_threshold_reuse_keeps_exact_latency_tie_and_timeout():
    cfg = WangConfig(3, batch_size=3, stim_on_ms=50., stim_off_ms=550.)
    counts = np.zeros((3, 3, 700), dtype=np.uint16)
    counts[0, 0, 501], counts[0, 1, 501] = cfg.pool_size, cfg.pool_size
    counts[1, 0, 501], counts[1, 0, 510] = cfg.pool_size, cfg.pool_size
    ticks = np.arange(700) * cfg.dt_ms
    baseline = protocol.make_protocol()
    thresholds = [18., 25., 45.]
    decoded = decode_thresholds(counts, ticks, cfg, baseline, thresholds)
    for threshold in thresholds:
        expected = protocol.decode(counts, ticks, cfg, protocol.make_protocol(threshold_hz=threshold))
        assert all(np.array_equal(expected[name], decoded[str(threshold)][name], equal_nan=True)
                   for name in expected)
    assert decoded["18.0"]["tie"][0]
    assert decoded["25.0"]["choice"][1] == 0
    assert decoded["45.0"]["timeout"][1]
    key = lambda q: activity_identity({}, dict(geometry_sha256="1" * 64), q, "2" * 64)
    assert key(baseline) == key(protocol.make_protocol(threshold_hz=30.))
    assert key(baseline) != key(protocol.make_protocol(rate_dose="keep_rate"))


def test_stage_uses_noncanonical_eligible_readout_and_saves_preferred_control_gate(monkeypatch):
    from tools import staged_wang_native_runner as runner

    original, split = archive(3)
    obj = object.__new__(runner.StagedNativeRunner)
    obj.plan = compact_plan(original, "3class", split, "a" * 64)
    obj.task = "3class"
    obj.geometry = dict(total_neurons=3000, geometry_sha256="b" * 64)
    obj.protocol = protocol.make_protocol()
    obj.root = runner.Path("synthetic")
    obj.center = runner.SynapticCircuit().to_dict()
    obj.job = dict(native_plan=dict(batches=[
        dict(items=[dict(control="background")] * 20),
        dict(items=[dict(control="preferred", preferred=i % 3) for i in range(20)]),
    ]))
    calls = []

    def measure(mode, parameters, record, specs):
        calls.append((mode, len(specs)))
        return [None] * len(specs)

    def replay(spec, proof, cfg, thresholds):
        assert proof is None
        name = runner.Path(spec["path"]).name
        decoded = {}
        for threshold in thresholds:
            if name == "control-0":
                choice = np.full(20, -1)
            elif name == "control-1":
                choice = np.full(20, -1) if threshold == 25. else np.arange(20) % 3
            else:
                assert threshold == 20.
                choice = np.array([r["label"] for r in spec["items"]])
            decoded[str(threshold)] = dict(choice=choice, tie=np.zeros(20, bool), timeout=choice == -1,
                                           neural_latency_ms=np.full(20, 150.),
                                           confidence_rate_gap_hz=np.full(20, 12.))
        return decoded

    monkeypatch.setattr(obj, "_measure", measure)
    monkeypatch.setattr(obj, "_replay_thresholds", replay)
    result = obj.run_stage(obj.center, [0], "train40", (20., 25.))
    assert calls == [("control", 2), ("data", 6)]
    accepted, ineligible = result["readouts"]["20.0"], result["readouts"]["25.0"]
    assert accepted["native_controls_eligible"] and len(accepted["rows"]) == 120
    assert all(row["gap_hz"] == 12. and row["L_s"] == .15 for row in accepted["rows"])
    assert not ineligible["native_controls_eligible"] and ineligible["rows"] == []
