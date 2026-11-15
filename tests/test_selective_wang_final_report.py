from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from behavioral.research.selective_wang_final_report import (
    OBJECTIVES,
    compare_paired,
    optimizer_measurement,
    protocol_report,
    score_absolute,
    train_guard_limits,
)


@pytest.fixture
def corpus(monkeypatch):
    tools = Path(__file__).resolve().parents[3] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    metrics = pytest.importorskip("joint_fit_metrics")
    rows = [dict(label=label, noise_level=noise, source_id=f"{label}/{number}-0-0")
            for number in range(3) for label in range(3) for noise in (.68, .74, .80, .86, .92)]
    human = np.zeros((len(rows), 12, 6))
    for n, row in enumerate(rows):
        for participant in range(human.shape[1]):
            choice = (row["label"] + ((n + participant) % 4 == 0)) % 3
            human[n, participant, choice] = 1.
            human[n, participant, 3:] = [.6 + participant / 100., .2 + (n % 3) / 30., 50 + participant + n % 5]
    return rows, human, metrics


def test_human_only_guard_limits_ignore_rows_outside_calibration(corpus):
    rows, human, metrics = corpus
    train = list(range(30))
    expected = train_guard_limits("3class", rows, human, train, draws=40, metrics=metrics)
    human[30:] = 0
    assert train_guard_limits("3class", rows, human, train, draws=40, metrics=metrics) == expected
    assert set(expected["margins"]) == set(OBJECTIVES)
    assert 0 < expected["easy_accuracy_mae"] < 1
    assert 0 < expected["focal"]["cow_to_dog"] < 1
    assert expected["unresolved_fraction"] == .02
    with pytest.raises(ValueError, match="class-by-noise"):
        train_guard_limits("3class", rows, human, list(range(14)), draws=20,
                           margins=expected["margins"], metrics=metrics)


def test_round_one_gate_and_optimizer_use_absolute_human_limits(corpus, monkeypatch):
    rows, human, metrics = corpus
    limits = dict(margins=dict.fromkeys(OBJECTIVES, .4), easy_accuracy_mae=.2,
                  unresolved_fraction=.02, focal={"cow_to_dog": .08})
    arm = dict(errors=dict.fromkeys(OBJECTIVES, .32), normalized_errors=dict.fromkeys(OBJECTIVES, .8),
               objective=.8, complete=True, choice=dict(easy_accuracy_mae=.18, tie_fraction=.004, timeout_fraction=.002),
               reports={}, focal=[dict(stimulus="cow", response="dog", error=.04)])
    result = dict(arms={"candidate": arm}, support={}, observers={}, observer_warnings={})

    def prepare(task, rows, human, arms, before, after, calibration_ids, score_ids):
        assert list(arms) == ["candidate"] and before == after == "candidate"
        return {"candidate_only": True}

    monkeypatch.setattr(metrics, "prepare", prepare)
    monkeypatch.setattr(metrics, "score_prepared", lambda *args: result)
    ids = list(range(len(rows)))

    def score(controls=True):
        return score_absolute("3class", rows, human, [], ids, ids, limits, native_controls=controls, metrics=metrics)

    fitted = score()
    assert fitted["round_one_sufficient"] and fitted["guards_passed"] and fitted["objective"] == .8
    opt = optimizer_measurement(fitted)
    assert opt["guards"]["dFocal"] == pytest.approx(-.04) and opt["guards"]["dUnresolved"] < 0
    assert not score(False)["round_one_sufficient"] and optimizer_measurement(score(False)) is None

    arm["choice"]["timeout_fraction"] = .02
    assert not score()["round_one_sufficient"] and optimizer_measurement(score())["guards"]["dUnresolved"] > 0
    arm["choice"]["timeout_fraction"] = .002
    arm["objective"] = 1.01
    assert score()["guards_passed"] and not score()["round_one_sufficient"]


def test_final_report_labels_same_archive_and_validates_noise_control():
    first = dict(objective=1.2, errors=dict.fromkeys(OBJECTIVES, .2), round_one_sufficient=False)
    second = dict(objective=.8, errors=dict.fromkeys(OBJECTIVES, .1), round_one_sufficient=True)
    results = {"round_one": first, "round_two": second, "gain_sigma_control": first}
    observed = {"id": "used", "sha256": "a", "image_ids": [1, 2]}
    roles = {key: observed for key in ("human_selection", "wang_fitting", "observer_calibration", "guard_calibration")}
    roles["scoring"] = {"id": "test_noisy", "sha256": "b", "image_ids": [3], "untouched_verified": True}
    settings = {key: {"gain": .8, "sigma_hz": 2.} for key in ("round_two", "gain_sigma_control")}
    report = protocol_report("3class", results, role_manifest=roles, settings=settings)
    assert report["evaluation"] == "descriptive" and not report["independent_generalization"]
    assert report["comparisons"]["round_two_vs_gain_sigma_control"]["objective_delta"] == pytest.approx(-.4)
    assert not report["comparisons"]["round_two_vs_round_one"]["matched_report_support"]

    held = dict(roles, scoring=dict(roles["scoring"], id="independent"))
    assert protocol_report("3class", results, role_manifest=held, settings=settings)["independent_generalization"]
    held["scoring"]["image_ids"] = [2, 3]
    assert not protocol_report("3class", results, role_manifest=held, settings=settings)["independent_generalization"]
    settings["gain_sigma_control"]["sigma_hz"] = 3.
    with pytest.raises(ValueError, match="exact gain and sigma"):
        protocol_report("3class", results, role_manifest=roles, settings=settings)


def test_final_paired_contrast_checks_seed_and_uses_matched_scoring():
    banks = {key: [dict(index=0, repeat=0, seed=31)] for key in ("round_one", "round_two")}
    scores = {key: dict(objective=i, errors=dict.fromkeys(OBJECTIVES, i))
              for key, i in (("round_one", 1.5), ("round_two", .8))}
    metrics = SimpleNamespace(prepare=lambda *args: {}, score_prepared=lambda *args: dict(arms=scores, complete=True))
    paired = compare_paired("3class", [], None, banks, "round_one", "round_two", [], [], {"margins": {}}, metrics=metrics)
    assert paired["matched_report_support"] and paired["objective_delta"] == pytest.approx(-.7)
    assert paired["shared_report_support_complete"] and paired["status"] == "complete"
    prior = dict(scores["round_one"], round_one_sufficient=False)
    results = dict(scores, round_one=prior)
    report = protocol_report("3class", results, role_manifest={"scoring": {"id": "test_noisy"}},
                             paired_comparisons={"round_two_vs_round_one": paired})
    assert report["comparisons"]["round_two_vs_round_one"]["matched_report_support"]
    wrong = deepcopy(banks)
    wrong["round_two"][0]["seed"] = 32
    with pytest.raises(ValueError, match="seed identities"):
        compare_paired("3class", [], None, wrong, "round_one", "round_two", [], [], {"margins": {}}, metrics=metrics)


def test_incomplete_pair_preserves_choice_and_nested_partial_metrics():
    paths = {key: [dict(index=0, repeat=0, seed=31)] for key in ("round_one", "round_two")}
    scores = {key: dict(objective=None, errors=dict.fromkeys(OBJECTIVES, value))
              for key, value in (("round_one", .2), ("round_two", .1))}
    nested = dict(complete=False, arms=scores, support={"images": 15, "shared_reports": 14})
    metrics = SimpleNamespace(prepare=lambda *args: {}, score_prepared=lambda *args: nested)
    result = compare_paired("3class", [], None, paths, "round_one", "round_two", [], [], {"margins": {}},
                            metrics=metrics)
    assert result["matched_report_support"] and not result["shared_report_support_complete"]
    assert result["status"] == "insufficient_shared_report_support" and result["objective_delta"] is None
    assert result["raw_error_deltas"] == dict(choice_jsd=-.1, accuracy_mae=-.1, DT=None, RT=None, C=None)
    assert result["score"] is nested and result["score"]["arms"]["round_two"]["errors"]["DT"] == .1
