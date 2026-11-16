from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from behavioral.research.selective_wang_report import ARMS, FINAL_PRIMARY, PRIMARY, descriptive_report, held_report


SEEDS = (91, 92, 93)
OBJECTIVES = ("choice_jsd", "accuracy_mae", "DT", "RT", "C")
LEVELS = (.68, .74, .80, .86, .92)


@pytest.fixture
def cohort():
    rows = [dict(label=label, noise_level=noise, source_id=f"{label}/{object_number}-0-0")
            for object_number in range(3) for label in range(3) for noise in LEVELS]
    folds = []
    for index in range(3):
        held, train, validation = [list(range(i * 15, (i + 1) * 15))
                                   for i in (index, (index + 1) % 3, (index + 2) % 3)]
        paths = [dict(index=i, repeat=0) for i in train] + [
            dict(index=i, repeat=repeat, seed=seed) for i in held for repeat, seed in enumerate(SEEDS)]
        folds.append(dict(fold=index, split=dict(train=train, validation=validation, held=held, train_panel=train),
                          margins=dict.fromkeys(OBJECTIVES, 1.), paths={arm: deepcopy(paths) for arm in ARMS}))
    return rows, folds


def test_incomplete_arms_are_not_substituted_for_reference(cohort):
    rows, folds = cohort
    # No arm is ready in all folds, so this must never call the scoring helpers.
    folds[0]["paths"] = {"reference": folds[0]["paths"]["reference"]}
    folds[1]["paths"].pop(PRIMARY)
    report = held_report("3class", rows, None, folds, seeds=SEEDS, expected_folds=3,
                         metrics=SimpleNamespace(OBJECTIVES=OBJECTIVES))
    assert report["comparisons_to_reference"][PRIMARY] == {
        "status": "unavailable", "missing_folds": [0, 1], "improved": False}
    assert report["factorial"] == {"status": "unavailable", "missing_folds": [0, 1]}
    assert report["arm_coverage"][PRIMARY] == [2]
    assert not report["improved"]


def test_missing_seed_or_split_object_is_rejected(cohort):
    rows, folds = cohort
    bad_seed = deepcopy(folds)
    bad_seed[0]["paths"][PRIMARY][-1]["seed"] = 99
    with pytest.raises(ValueError, match="held seed"):
        held_report("3class", rows, None, bad_seed, seeds=SEEDS, expected_folds=3,
                    metrics=SimpleNamespace(OBJECTIVES=OBJECTIVES))

    bad_object = deepcopy(folds)
    crossed = bad_object[0]["split"]["held"].pop()
    bad_object[0]["split"]["train"].append(crossed)
    with pytest.raises(ValueError, match="physical object crossed"):
        held_report("3class", rows, None, bad_object, seeds=SEEDS, expected_folds=3,
                    metrics=SimpleNamespace(OBJECTIVES=OBJECTIVES))


@pytest.mark.parametrize("primary", [PRIMARY, FINAL_PRIMARY])
def test_paired_object_ci_and_factorial_scores_use_all_five_errors(cohort, monkeypatch, primary):
    # The data workspace supplies the shared project scorer independently of this worktree.
    tools = Path(__file__).resolve().parents[3] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    metrics = pytest.importorskip("joint_fit_metrics")
    rows, folds = cohort
    labels = np.array([row["label"] for row in rows])
    noise = np.array([row["noise_level"] for row in rows])
    objects = np.array([row["source_id"].rsplit("-", 2)[0] for row in rows])
    rates = dict(reference=10., visual_fixed=9., visual_refit=8., human_raw_fixed=7., human_raw_refit=5.,
                 human_normalized_fixed=4., human_normalized_refit=1.)
    renamed = {arm: arm.replace("human_", "final_") if primary == FINAL_PRIMARY else arm for arm in ARMS}
    rates = {renamed[arm]: rate for arm, rate in rates.items()}
    for fold in folds:
        fold["paths"] = {renamed[arm]: endpoints for arm, endpoints in fold["paths"].items()}

    def prepare(task, rows, human, banks, before, after, calibration_ids, comparison_ids, **kwargs):
        comparison = np.isin(np.arange(len(rows)), comparison_ids)
        targets = {
            "choice": np.where(comparison[:, None], np.eye(5)[labels], np.nan),
            "report": np.where(comparison[:, None], np.broadcast_to([65., .7, 1.1], (len(rows), 3)), np.nan),
        }
        targets["conditional"] = np.stack((targets["report"], targets["report"]))
        targets["conditional_counts"] = np.broadcast_to(comparison, (2, len(rows)))
        return dict(task=task, labels=labels, noise=noise, objects=objects, human_mask=comparison[:, None],
                    comparison=comparison, human=targets, calibration_images=len(calibration_ids),
                    shared_calibration_images=len(calibration_ids), parameters={}, warnings={},
                    models={name: dict(choice=targets["choice"], report=targets["report"] + rates[name],
                                       conditional=targets["conditional"] + rates[name]) for name in banks})

    monkeypatch.setattr(metrics, "prepare", prepare)
    report = held_report("3class", rows, None, folds, seeds=SEEDS, expected_folds=3, bootstrap_draws=8,
                         primary=primary, metrics=metrics)
    assert report["primary"] == primary
    compare = report["comparisons_to_reference"][primary]
    assert compare["objective_delta"] == pytest.approx(-9 * 3 / 5)
    assert compare["bootstrap"]["objective_delta_95"] == pytest.approx([-9 * 3 / 5] * 2)
    assert compare["guards_passed"] and compare["improved"] and report["improved"]
    assert all(report["arm_coverage"][name] == [0, 1, 2] for name in renamed.values())
    if primary == FINAL_PRIMARY:
        assert report["arm_coverage"]["expanded_normalized_refit"] == []
    interaction = report["factorial"]["contrasts"]["interaction"]
    assert interaction["objective_delta"] == pytest.approx(-3 / 5)
    assert interaction["bootstrap"]["objective_delta_95"] == pytest.approx([-3 / 5] * 2)
    assert interaction["error_changes"]["DT"] == pytest.approx(-1.)


def test_descriptive_report_explicitly_reuses_fitting_images(cohort):
    rows, _ = cohort
    all_ids = list(range(len(rows)))
    split = dict(train=all_ids, train_panel=all_ids[:15], score=all_ids)
    bank = [dict(index=i, repeat=repeat, seed=seed) for i in all_ids for repeat, seed in enumerate(SEEDS)]
    paths = {"reference": bank, "full_data": deepcopy(bank)}

    def prepare(task, incoming_rows, human, arms, baseline, candidate, train, score):
        assert incoming_rows == rows and train == split["train_panel"] and score == all_ids
        assert (baseline, candidate) == ("reference", "full_data")
        assert arms == paths
        return {"prepared": True}

    metrics = SimpleNamespace(prepare=prepare, score_prepared=lambda *args: {"complete": True})
    report = descriptive_report("3class", rows, None, paths, split, {}, seeds=SEEDS, selection={"candidate": "all"},
                                metrics=metrics)
    assert report["evaluation"] == "in_sample" and not report["generalization_claim"]
    assert report["image_count"] == len(rows) and "improved" not in report
    assert report["comparisons_to_reference"] == {"full_data": {"complete": True}}

    paths["full_data"][0]["seed"] = 32
    with pytest.raises(ValueError, match="unpaired descriptive path"):
        descriptive_report("3class", rows, None, paths, split, {}, seeds=SEEDS, selection={}, metrics=metrics)
