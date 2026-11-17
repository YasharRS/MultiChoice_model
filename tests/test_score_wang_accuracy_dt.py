from copy import deepcopy

import numpy as np
import pytest

from behavioral.research.pooled_observation import PooledTarget
from tools import score_wang_accuracy_dt as score


NOISES = [.68, .74, .80, .86, .92]


def fixture(task, *, held=False, repeats=1, offset=None):
    k = score.TASKS[task][0]
    sources = range(28, 36) if held else range(28)
    cells, rows = [], []
    for n, noise in enumerate(NOISES):
        for label in range(k):
            choice = np.zeros(k+2)
            choice[label] = 1.
            cells.append(dict(noise_level=noise, label=label, choice=choice.tolist(),
                              DT=.65 + .01*n + .02*label, C=70.,
                              valid_observations=dict(choice=20*len(sources),
                                                      DT=20*len(sources), C=20*len(sources))))
            for source in sources:
                for rep in range(repeats):
                    rows.append(dict(index=(n*k+label)*36+source, repeat=rep, label=label, noise_level=noise,
                                     source_id=f"class{label}/object{source}", choice=label, tie=False,
                                     timeout=False, L_s=.30 + .01*n + .02*label))
    image_ids = sorted({row["index"] for row in rows})
    base = dict(task=task, classes=[f"Class {i}" for i in range(k)], images=len(image_ids),
                image_ids=image_ids, observations=len(image_ids)*20, noise_levels=NOISES, cells=cells,
                margins=dict(choice_jsd=.08, accuracy=.15, DT=.10, C=20.), confidence_theta=[1.,2.,3.],
                reference_arms={"legacy": True},
                scope=score.HELD_SCOPE if held else score.SCOPE,
                contains_individual_or_image_level_human_outcomes=False)
    return score.aggregate_target(base, offset, "a"*64), rows


@pytest.mark.parametrize("task", score.TASKS)
def test_train_reference_offset_agrees_with_existing_l1_and_is_reused_for_held(task):
    train, reference = fixture(task)
    assert len(reference) == (420 if task == "3class" else 560)
    order, choices, means = score.checked_target(train, allow_uncalibrated=True)
    original = PooledTarget([], score.TASKS[task][0], order, choices, means,
                            {key: [cell["valid_observations"][key] for cell in train["cells"]]
                             for key in ("choice", "DT")}, train["margins"])
    offset = score.calibrate_dt_aggregate(train, reference)
    assert offset == pytest.approx(.35)
    assert offset == pytest.approx(score.calibrate_dt(original, reference), abs=1e-12)
    train["DT_offset_s"] = offset
    assert score.native_arm(train, reference)["objective"]["J"] == pytest.approx(0., abs=1e-12)
    assert score.score_arm(original, reference, train["margins"], offset)["objective"]["J"] == pytest.approx(
        0., abs=1e-12)
    held, held_rows = fixture(task, held=True, offset=offset)
    assert not (set(train["image_ids"]) & set(held["image_ids"]))
    assert score.native_arm(held, held_rows)["objective"]["J"] == pytest.approx(0., abs=1e-12)
    with pytest.raises(ValueError, match="Only the uncalibrated TRAIN target"):
        score.calibrate_dt_aggregate(held, held_rows)
    with pytest.raises(ValueError, match="Only the uncalibrated TRAIN target"):
        score.calibrate_dt_aggregate(train, reference)


def test_aggregate_boundary_rejects_foreign_missing_and_duplicate_paths():
    target, rows = fixture("3class", offset=.35)
    held, held_rows = fixture("3class", held=True, offset=.35)
    assert set(held["image_ids"]) == {r["index"] for r in held_rows}
    with pytest.raises(ValueError, match="Duplicate or foreign"):
        score.native_arm(target, [*rows[1:], held_rows[0]])
    with pytest.raises(ValueError, match="Every registered split image"):
        score.native_arm(target, rows[1:])
    with pytest.raises(ValueError, match="Duplicate or foreign"):
        score.native_arm(target, [*rows[1:], rows[1]])
    foreign = deepcopy(target)
    foreign["cells"][0]["C"] = 70.
    with pytest.raises(ValueError, match="accuracy and DT aggregates only"):
        score.native_arm(foreign, rows)


def test_locked_dt_uses_unique_actual_decisions_and_retains_choice_omissions():
    target, rows = fixture("3class", offset=.35)
    rows[0] = dict(rows[0], choice=-1, tie=True, L_s=None)
    rows[1] = dict(rows[1], choice=-1, timeout=True, L_s=None)
    arm = score.native_arm(target, rows)
    assert arm["metrics"]["DT_mean_mae_s"] == pytest.approx(0., abs=1e-12)
    assert arm["metrics"]["accuracy_mae"] == pytest.approx(2/len(rows))
    assert arm["metrics"]["tie_fraction"] == pytest.approx(1/len(rows))
    assert arm["metrics"]["timeout_fraction"] == pytest.approx(1/len(rows))
    assert arm["native_unique_decisions"] == len(rows)-2
    assert set(arm["conditions"][0]["model"]) == {"DT"}
    assert "C" not in target["cells"][0] and "confidence_theta" not in target and "reference_arms" not in target
    target["DT_offset_s"] = -.3
    failed = score.native_arm(target, rows)
    assert failed["invalid_additive_DT_paths"] != 0 and failed["objective"] is None
    assert failed["metrics"]["accuracy_mae"] == arm["metrics"]["accuracy_mae"]


def test_lower_joint_cost_cannot_hide_degraded_accuracy():
    target, rows = fixture("3class", offset=.35)
    reference = score.native_arm(target, [dict(r, L_s=r["L_s"] + .30) for r in rows])
    target["reference_arms"] = {"1": reference}
    candidate = [dict(rows[0], choice=1), *rows[1:]]
    measured = score.score(target, candidate, 1)
    assert measured["joint_better_than"] == {"reference": True, "no_image": True}
    assert not measured["matched_reference_choice_guards"]["accuracy_mae"]
    assert not measured["eligible_for_promotion"]
    assert set(measured["endpoints_within_pooled_human_margins"]) == {"accuracy_mae", "DT_mean_mae_s"}
    old_margin = dict(target["margins"], DT=.2)
    with pytest.raises(ValueError, match="same locked human"):
        score.compare_arms(reference, measured["arms"]["candidate"], measured["arms"]["no_image"], old_margin)


def test_r3_requires_real_paired_improvement_and_produces_two_endpoint_bars():
    target, rows = fixture("3class", repeats=3, offset=.35)
    baseline = [dict(r, L_s=r["L_s"] + .30) for r in rows]
    target["reference_arms"] = {"3": score.native_arm(target, baseline)}
    target["reference_repeats"] = {str(rep): score.native_arm(
        target, [r for r in baseline if r["repeat"] == rep], [rep]) for rep in range(3)}
    assert not score.paired_R3(target, baseline)["eligible_to_lock"]
    paired = score.paired_R3(target, rows)
    assert paired["eligible_to_lock"] and paired["improved_pairs"] == 3
    assert not paired["pooled_score"]["pooled_fit_accepted"]
    bars = score.neural_intervals(target, rows, 3, draws=12)
    assert np.array(bars["by_class"]["mean"]).shape == (3, 5, 2)
    assert np.array(bars["by_class"]["lower95"]).shape == (3, 5, 2)
