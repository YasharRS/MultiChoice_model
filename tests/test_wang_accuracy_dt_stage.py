"""Regression checks for stage nesting, neural repeat identity and exact readout reuse."""

import copy
from dataclasses import replace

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



def test_paired_r10_keeps_seed_workers_reuses_prefix_and_preserves_each_arm(monkeypatch, tmp_path):
    from tools import staged_wang_native_runner as runner

    original, split = archive(3)
    for repeat in original["repeats"]:
        repeat["seed"] += repeat["repeat"]
    original["anchors"] = {str(repeat["seed"]): {} for repeat in original["repeats"]}
    plan = compact_plan(original, "3class", split, "a" * 64)
    verify_compact_plan(plan, "3class")
    geometry = dict(total_neurons=3000, geometry_sha256="b" * 64)
    native_protocol = protocol.make_protocol()
    center = runner.SynapticCircuit()
    trials = [
        dict(id="reference", parameters=center.to_dict(), repeat_ids=list(range(10)), thresholds_hz=[25.]),
        dict(id="candidate", parameters=replace(center, w_plus=1.7).to_dict(),
             repeat_ids=list(range(10)), thresholds_hz=[20., 25.]),
    ]
    identities = {activity_identity(trial["parameters"], geometry, native_protocol, plan["phase_manifest_sha256"]):
                  trial["id"] for trial in trials}
    seeds = [record["seed"] for record in plan["repeats"]]
    train_count = phase_batches(plan, "train_full")

    def fake(root, selected):
        obj = object.__new__(runner.StagedNativeRunner)
        obj.plan, obj.task, obj.geometry, obj.protocol = plan, "3class", geometry, native_protocol
        obj.root, obj.center = root, center.to_dict()
        obj.job = dict(native_plan=dict(batches=[
            dict(items=[dict(control="background")] * 20),
            dict(items=[dict(control="preferred", preferred=i % 3) for i in range(20)]),
        ]))
        active, opened, calls = set(), [], []

        def checkpoint(path):
            path.mkdir(parents=True)
            (path / "verified.json").touch()

        for physical, name in identities.items():
            if name in selected:
                for repeat in range(3):
                    prefix = root / "trials" / physical / f"repeat-{repeat:02d}"
                    for name in ("control-0", "control-1", *(f"batch-{i:04d}" for i in range(train_count))):
                        checkpoint(prefix / name)

        def pair(seed):
            if seed not in active:
                if seed in opened:
                    raise FileExistsError("An evicted seed's worker directories still exist")
                if seed not in seeds[:3]:
                    active.clear()
                active.add(seed)
                opened.append(seed)
            return seed

        def command(seed, mode, parameters, groups):
            physical = activity_identity(parameters, geometry, native_protocol, plan["phase_manifest_sha256"])
            paths = []
            for gpu, items in enumerate(groups):
                for spec in items:
                    path = runner.Path(spec["path"])
                    assert int(path.name.split("-")[-1]) % 2 == gpu
                    checkpoint(path)
                    paths.append(path)
            calls.append((seeds.index(seed), identities[physical], mode, len(paths)))

        def replay(spec, proof, cfg, thresholds):
            path = proof["path"]
            name = identities[path.parent.parent.name]
            repeat = int(path.parent.name.split("-")[-1])
            decoded = {}
            for threshold in thresholds:
                if path.name == "control-0":
                    choice = np.full(20, -1)
                elif path.name == "control-1":
                    fail = name == "candidate" and (repeat == 7 or (repeat == 2 and threshold == 20.))
                    choice = np.full(20, -1) if fail else np.arange(20) % 3
                else:
                    choice = np.array([(row["label"] + repeat) % 3 for row in spec["items"]])
                decoded[str(threshold)] = dict(choice=choice, tie=np.zeros(20, bool), timeout=choice == -1,
                                               neural_latency_ms=np.full(20, 150. + repeat),
                                               confidence_rate_gap_hz=np.full(20, 12.))
            return decoded

        monkeypatch.setattr(obj, "_pair", pair)
        monkeypatch.setattr(obj, "_command", command)
        monkeypatch.setattr(obj, "_replay_thresholds", replay)
        return obj, opened, calls

    monkeypatch.setattr(runner, "sized_batch_proof", lambda path, geometry, key, protocol: dict(path=path))
    sequential = {}
    for trial in trials:
        runner_for_arm, _, _ = fake(tmp_path / trial["id"], {trial["id"]})
        sequential[trial["id"]] = runner_for_arm.run_stage(
            trial["parameters"], trial["repeat_ids"], "all", trial["thresholds_hz"])

    obj, opened, calls = fake(tmp_path / "paired", {"reference", "candidate"})
    starts = []
    results = list(obj.run_paired_r10(trials, lambda trial: starts.append(trial["id"])))
    assert [name for name, _ in results] == ["reference", "candidate"]
    assert dict(results) == sequential
    assert starts == ["reference", "candidate"] * 10
    assert opened == seeds
    total_count = phase_batches(plan, "all")
    expected_calls = [(rep, trial["id"], mode, count)
                      for rep in range(10) for trial in trials
                      for mode, count in (("control", 2), ("data", total_count))
                      if not (rep >= 7 and trial["id"] == "candidate" and mode == "data")
                      and not (rep < 3 and mode == "control")]
    assert calls == [(rep, name, mode, count - train_count if rep < 3 else count)
                     for rep, name, mode, count in expected_calls]
    reference = sequential["reference"]["readouts"]["25.0"]
    assert len(reference["rows"]) == 5400 and reference["native_controls_eligible"]
    assert [(row["repeat"], row["index"], row["slot"], row["native_seed"]) for row in reference["rows"]] == [
        (rep["repeat"], item["index"], item["expected_slot"], rep["seed"])
        for rep in plan["repeats"] for batch in rep["batches"] for item in batch]
    candidate = sequential["candidate"]["readouts"]
    assert not candidate["20.0"]["controls"]["2"]["eligible"]
    assert candidate["25.0"]["controls"]["2"]["eligible"]
    for row in candidate.values():
        assert row["controls"]["9"]["eligible"] and not row["native_controls_eligible"] and row["rows"] == []

    shared_trial = dict(trials[0], id="same-circuit-other-threshold", thresholds_hz=[20.])
    obj, shared_opened, shared_calls = fake(tmp_path / "same_circuit", {"reference"})
    measured = dict(obj.run_paired_r10([trials[0], shared_trial], lambda trial: None))
    steady, shared = measured["reference"], measured[shared_trial["id"]]
    assert shared_opened == seeds
    assert shared_calls == [call for call in calls if call[1] == "reference"]
    assert shared["physical_identity"] == steady["physical_identity"]
    assert shared["readouts"]["20.0"]["trial_identity"] != steady["readouts"]["25.0"]["trial_identity"]
    assert len(shared["readouts"]["20.0"]["rows"]) == 5400


@pytest.mark.parametrize(("phase", "repeats", "arms", "paired", "pause"), [
    ("all", list(range(10)), 2, True, False),
    ("all", list(range(10)), 2, True, True),
    ("all", list(range(10)), 1, False, False),
    ("train_full", list(range(3)), 2, False, False),
    ("train40", [0], 2, False, False),
])
def test_hosted_routes_only_multi_arm_final_r10_and_preserves_completed_results(
        tmp_path, monkeypatch, phase, repeats, arms, paired, pause):
    from types import SimpleNamespace

    from tools import accuracy_dt_wang_hosted_entry as entry
    from tools import final_wang_kaggle_gpu as gpu

    task = "3class"
    center = gpu.SynapticCircuit()
    geometry = dict(schema=gpu.GEOMETRY_SCHEMA, task=task, total_neurons=3000, center=center.to_dict())
    geometry["geometry_sha256"] = gpu.digest(geometry)
    code, output = tmp_path / "code", tmp_path / "output"
    entry.write(code / "base_job.json", dict(tasks=[task], geometry=geometry, native_protocol=protocol.make_protocol()))
    entry.write(code / "paired_plan.json", {})
    ids = ["reference", "candidate"][:arms]
    trials = [dict(id=name, parameters=parameters.to_dict(), repeat_ids=repeats, thresholds_hz=[25.])
              for name, parameters in zip(ids, (center, replace(center, w_plus=1.7)))]
    entry.write(code / "accuracy_dt_native_request.json", dict(schema="wang_accuracy_dt_native_requests_v1",
        task=task, phase=phase, trials=trials, paired_plan_sha256=entry.sha(code / "paired_plan.json")))
    dispatch = []

    def result(label):
        return dict(physical_identity=label, readouts={"25.0": dict(native_controls_eligible=True, rows=[label])})

    class FakeNative:
        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def run_stage(self, parameters, received_repeats, received_phase, thresholds):
            assert received_repeats == repeats and received_phase == phase and thresholds == [25.]
            dispatch.append("sequential")
            return result(parameters["w_plus"])

        def run_paired_r10(self, requested, before_repeat):
            assert requested == trials
            dispatch.append("paired")
            for trial in requested:
                before_repeat(trial)
                yield trial["id"], result(trial["id"])
                if pause:
                    raise TimeoutError("Synthetic next-arm pause")

    monkeypatch.setattr(entry, "StagedNativeRunner", FakeNative)
    monkeypatch.setattr(entry, "disk_usage", lambda _: SimpleNamespace(free=1024 * 2**20))
    kwargs = dict(deadline=entry.time.monotonic() + 120, package_sha256="a" * 64)
    measurements = output / "native_stage_measurements.json"
    if pause:
        with pytest.raises(TimeoutError, match="Synthetic"):
            entry.run(code, output, **kwargs)
        assert list(entry.read(measurements)) == ["reference"]
        assert not (output / "stage_result.json").exists()
        assert entry.read(output / "progress.json")["status"] == "paused_checkpoint"
    else:
        stage = entry.run(code, output, **kwargs)
        assert stage["trials"] == list(entry.read(measurements)) == ids
        assert stage["measurements_sha256"] == entry.sha(measurements)
        assert entry.read(output / "stage_result.json") == stage
    assert dispatch == (["paired"] if paired else ["sequential"] * arms)
