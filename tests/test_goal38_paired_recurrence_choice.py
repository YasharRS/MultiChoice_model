"""Exercise paired choice scoring without behavioral files or new native results."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from tools import score_goal38_paired_recurrence_choice as choice
from tools.protected_kinetic_api import bind


def response(winner=-1, *, tie=False, timeout=False):
    return dict(choice=winner, tie=tie, timeout=timeout)


def test_choice_states_never_convert_ties_or_silence_to_winners():
    for value in (response(0), response(tie=True), response(timeout=True)):
        assert choice.validated_response(value, 3) == value
    for value in (response(), response(tie=True, timeout=True), response(0, tie=True), response(3)):
        with pytest.raises(ValueError, match="unique winner"):
            choice.validated_response(value, 3)


def test_train_projection_does_not_parse_held_outcomes(tmp_path):
    path = tmp_path / "trials.csv"
    columns = (
        "task", "subject_id", "source_id", "decision_time_s", "reaction_time_s", "confidence_0_100",
        "noise_level", "true_label_vision", "choice_vision", "valid_choice", "valid_DT", "valid_RT", "valid_C",
    )
    train = ["3class", "s0", "img", "1", "2", "55", "0.68", "0", "1", "True", "True", "True", "True"]
    held = ["3class", "s1", "img", "HELD", "HELD", "HELD", "0.68", "0", "HELD", "HELD", "HELD", "HELD", "HELD"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([columns, train, held])
    selected = choice.human_subset(path, "3class", "subject", {"s0"})
    assert len(selected) == 1 and selected[0]["choice_vision"] == 1
    assert selected[0]["valid_choice"] is True


def test_paired_views_check_physical_slot_and_equal_clock_dose(tmp_path, monkeypatch):
    monkeypatch.setitem(choice.TASKS, "3class", 3)
    rates = np.zeros((20, 30, 3))
    # At the physical clock, bin 1 is 33.4 ms, bin 0 is 33.3 ms.
    # Equal amplitudes must choose class 1 rather than declaring an equal-bin tie.
    rates[0, 0, 0] = rates[0, 1, 1] = 2.
    rates[1, :, (0, 1)] = 2.
    path = tmp_path / "activity.npz"
    np.savez_compressed(path, input_evidence=rates, gain_hz=2.)
    original, pairs = [], []
    for repeat in range(3):
        for i in range(3):
            meta = dict(index=i, repeat=repeat, label=i, source_id=str(i), noise_level=.68)
            on = dict(ref="owner/on", version=1, batch=repeat, slot=i, seed=123)
            off = dict(on, ref="owner/off")
            original.append(dict(meta, physical_native_path=on, setting={"window_ms":1000}, **response(1)))
            pairs.append(dict(meta, original_ON=on, OFF_physical=off, original_ON_activity=bind(path),
                              cached_OFF=False, ON_response=response(1), OFF_response=response(0)))
    bank = dict(pairs="pairs", native_pairs=9, cached_OFF=0)
    original_plan = {"tasks":{"3class":{"endpoints":"original"}}}
    monkeypatch.setattr(choice, "rows", {"pairs":pairs, "original":original}.__getitem__)
    result = choice.paired_views("3class", bank, original_plan)
    assert [r["outcomes"]["direct_sensory_dose"] for r in result] == [
        response(1), response(tie=True), response(timeout=True)] * 3
    pairs[-1]["OFF_physical"]["slot"] = 0
    with pytest.raises(ValueError, match="alignment changed"):
        choice.paired_views("3class", bank, original_plan)


def test_choice_report_exposes_separate_metrics_rejections_and_margins():
    target = SimpleNamespace(k=3, valid=9, groups=[(.68, 0), (.68, 1), (.68, 2)],
                             matrix=np.eye(5)[:3])
    views = [
        dict(source_id=str(i), noise_level=.68, label=i, repeat=0,
             outcomes=dict(ON=response(i), OFF=response(tie=True) if i<2 else response(timeout=True),
                           direct_sensory_dose=response((i+1)%3), protected_reference_R3=response(i)))
        for i in range(3)
    ]
    got = choice.report(views, target, choice.noise_only_model(target), dict(choice_jsd=.05, accuracy=.10))
    assert got["changed_paired_paths"] == 3
    assert got["arms"]["ON"]["metrics"]["choice_jsd"] == 0
    assert got["arms"]["ON"]["original_margins_pass"] == {"choice_jsd":True, "accuracy_mae":True}
    assert got["arms"]["OFF"]["metrics"]["tie_fraction"] == pytest.approx(2/3)
    assert got["arms"]["OFF"]["metrics"]["timeout_fraction"] == pytest.approx(1/3)
    assert got["arms"]["OFF"]["unique_decision_fraction"] == 0
    assert got["arms"]["OFF"]["metrics"]["accuracy_mae"] == 1
    assert not got["arms"]["OFF"]["original_margins_pass"]["accuracy_mae"]
    assert got["arms"]["ownTRAIN_noise_only"]["metrics"]["accuracy_mae"] == pytest.approx(2/3)
    assert got["error_contrasts"]["OFF_minus_ON"]["accuracy_mae"] == 1
