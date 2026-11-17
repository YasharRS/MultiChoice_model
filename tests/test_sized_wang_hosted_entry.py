from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import pytest

from decision.synaptic_precision import SynapticCircuit
from tools import final_wang_kaggle_objective as objective
from tools import sized_wang_hosted_entry as sized


@pytest.fixture
def package(tmp_path, monkeypatch):
    code = tmp_path / "code"
    code.mkdir()
    task, total = "3class", 3000
    center = SynapticCircuit().to_dict()
    geometry = dict(schema=sized.GEOMETRY_SCHEMA, task=task, total_neurons=total, center=center)
    geometry["geometry_sha256"] = sized.digest(geometry)
    levels = [.68, .74, .8, .86, .92]
    cells = []
    items = []
    for label in range(3):
        for source in range(36):
            for noise in levels:
                index = len(items)
                items.append(dict(index=index, label=label, noise_level=noise, source_id=f"{label}/{source}",
                                  split="test_noisy", expected_slot=index % 20))
    for noise in levels:
        for label in range(3):
            choice = [float(answer == label) for answer in range(5)]
            cells.append(dict(noise_level=noise, label=label, choice=choice, DT=.55, C=50.,
                              valid_observations={"choice": 720, "DT": 720, "C": 720}))
    plan, data = [], []
    for rep in range(10):
        batch_items = [dict(item, repeat=rep) for item in items]
        plan.append(dict(repeat=rep, seed=1000 + rep, batches=[batch_items[i:i + 20]
                                                             for i in range(0, len(batch_items), 20)]))
        data.extend(dict(item, choice=item["label"], tie=False, timeout=False, L_s=.4, gap_hz=2.,
                         native_seed=1000 + rep, slot=item["expected_slot"], total_neurons=total,
                         geometry_sha256=geometry["geometry_sha256"]) for item in batch_items)
    target = dict(schema=objective.SCHEMA, scope=objective.SCOPE, task=task, registration_sha256="a" * 64,
                  tolerance=objective.TOLERANCE, choice_guards=list(objective.CHOICE_GUARDS),
                  error_keys=objective.ERROR_KEYS, contains_individual_or_image_level_human_outcomes=False,
                  images=540, observations=10800, cells=cells, noise_levels=levels, DT_offset_s=.15,
                  confidence_theta=[0., 0., 0.], confidence_normal_draws=[0.] * 64,
                  margins=dict(choice_jsd=.02, accuracy=.08, DT=.2, C=10.))
    for file, payload in (
        ("sized_fit.json", dict(schema=sized.SCHEMA, task=task, total_neurons=total, center=center,
                                origin={"label": "synthetic"})),
        ("base_job.json", {"geometry": geometry}),
        ("paired_plan.json", {"repeats": plan}), ("objective_summary.json", target),
        ("hosted_study.json", dict(schema="continuous_wang_hosted_study_v1", task=task,
                                   registration_sha256=target["registration_sha256"], search={})),
    ):
        sized.write(code / file, payload)
    monkeypatch.setattr(sized, "disk_usage", lambda path: SimpleNamespace(free=1024 * 2**20))
    return code, tmp_path / "output", target, geometry, data


def fake_native(monkeypatch, rows):
    calls = []

    class Runner:
        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def run(self, parameters, repeats):
            calls.append((parameters, repeats))
            return rows

    monkeypatch.setattr(sized, "NativeRunner", Runner)
    return calls


def test_fresh_center_can_be_accepted_once_without_optimization(package, monkeypatch):
    code, output, _, geometry, data = package
    calls = fake_native(monkeypatch, data)

    def plots(target, rows, report, path):
        assert rows is None
        assert target["reference_arms"]["10"]["native_paths"] == 5400
        assert target["reference_neural_intervals_R10"]["repeats"] == 10
        path.mkdir()
        (path / "focal.png").write_bytes(b"synthetic")
        return {"pooled": "focal.png"}

    monkeypatch.setattr(sized, "write_figures", plots)
    monkeypatch.setattr(sized.search, "run", lambda **kwargs: pytest.fail("Center should skip optimizer"))
    kwargs = dict(deadline=monotonic() + 300, package_sha256="d" * 64)
    result = sized.run(code, output, **kwargs)
    assert result["accepted"] is True and result["recommended"] == "sized_center"
    assert result["optimizer_started"] is False
    assert result["measured_center_R1_count"] == 1 and result["seeded_R1_geometry_count"] == 0
    assert result["identity"]["geometry_sha256"] == geometry["geometry_sha256"]
    assert result["reference_R10_report"]["reference_acceptance_thresholds_met"] is True
    assert sized.run(code, output, **kwargs) == result
    assert calls == [(geometry["center"], sized.R10)]


def test_only_sized_measured_R1_seeds_search(package, monkeypatch):
    code, output, target, geometry, data = package
    for cell in target["cells"]:
        cell["choice"] = [0.33, 0.33, 0.34, 0., 0.]
    sized.write(code / "objective_summary.json", target)
    calls = fake_native(monkeypatch, data)

    def advance(**kwargs):
        [seed] = kwargs["initial_measurements"]
        assert seed["parameters"] == kwargs["initial_center"] == geometry["center"]
        assert seed["score"]["repeat_ids"] == [0]
        assert seed["score"]["native_paths"] == 540
        assert kwargs["baseline_R10"]["native_paths"] == 5400
        assert kwargs["nominal_observations"] == [dict(parameters=geometry["center"], passed=True)]
        assert all(value == 0. for value in kwargs["guide"].values())
        raise TimeoutError("synthetic pause")

    monkeypatch.setattr(sized.search, "run", advance)
    with pytest.raises(TimeoutError, match="synthetic pause"):
        sized.run(code, output, deadline=monotonic() + 300, package_sha256="d" * 64)
    assert sized.read(Path(output) / "progress.json")["status"] == "paused_checkpoint"
    assert calls == [(geometry["center"], sized.R10)]


def test_wrong_geometry_or_seed_rejected_before_behavioral_scoring(package):
    code, _, _, geometry, data = package
    _, _, _, streams, _ = sized.input_contract(code)
    row = dict(data[0], geometry_sha256="0" * 64)
    with pytest.raises(ValueError, match="frozen image, seed, slot or sized geometry"):
        sized.verify_rows([row], streams, geometry, sized.R1)
    with pytest.raises(ValueError, match="exact full-corpus physical repeat grid"):
        sized.verify_rows([data[0]], streams, geometry, sized.R1)


def test_failed_sized_center_nominal_controls_preserve_no_cost_and_no_retry(package, monkeypatch):
    code, output, _, geometry, _ = package
    calls = fake_native(monkeypatch, None)
    monkeypatch.setattr(sized.search, "run", lambda **kwargs: pytest.fail("Reject unmeasured center"))
    kwargs = dict(deadline=monotonic() + 300, package_sha256="d" * 64)
    result = sized.run(code, output, **kwargs)
    assert result["status"] == "sized_center_nominal_control_failed"
    assert result["J"] is None and not result["accepted"]
    assert not (output / "center_reference.json").exists()
    assert sized.run(code, output, **kwargs) == result
    assert calls == [(geometry["center"], sized.R10)]
