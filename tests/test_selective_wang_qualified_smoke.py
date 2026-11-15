from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    return import_module("run_selective_wang_protocol")


def test_smoke_requires_nominally_qualified_circuit_before_queuing(runner):
    study = object.__new__(runner.Study)
    study.smoke_circuit = None

    def unexpected_bank(*args, **kwargs):
        pytest.fail("Candidate jobs must wait for nominal circuit qualification")

    study.bank = unexpected_bank
    with pytest.raises(RuntimeError):
        study.smoke_bank("visual-initial", {((0,), (10,), (20,)): "visual"})


def test_both_rounds_share_one_qualified_coordinate_and_seven_input_designs(runner):
    memberships = {((0,), (10,), (20,)): "visual", ((1,), (11,), (21,)): "refinement"}
    study = object.__new__(runner.Study)
    unit = [.5] * len(runner.intrinsic.NAMES)
    study.smoke_circuit = {"unit": unit}
    queued = {}

    def bank(label, specs):
        queued[label] = specs
        return dict.fromkeys(spec["id"] for spec in specs), None

    study.bank = bank
    assert study.smoke_bank("visual-initial", memberships) == []
    assert study.smoke_bank("guided-size-256", memberships) == []
    expected_inputs = set(runner.inputs.INPUT_DESIGNS)
    assert len(expected_inputs) == 7 and all(normalization > 0. and gain > 0. and sigma > 0.
                                              for normalization, gain, sigma in expected_inputs)
    expected = {(membership, design) for membership in memberships for design in expected_inputs}
    for specs in queued.values():
        assert len(specs) == 7 * len(memberships)
        assert all(spec["unit"] == unit for spec in specs)
        assert {(tuple(map(tuple, spec["members"])), tuple(spec["input"])) for spec in specs} == expected
