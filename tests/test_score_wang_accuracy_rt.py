import numpy as np
import pytest

from behavioral.research.pooled_observation import PooledTarget
from tools import score_wang_accuracy_rt as score


MARGINS = {"accuracy": .2, "RT": .1}


def target(matrix=None):
    return PooledTarget(
        [],
        3,
        [(.68, label) for label in range(3)],
        np.pad(np.eye(3), ((0, 0), (0, 2))) if matrix is None else np.array(matrix),
        {"RT": np.array([.8, 1.2, .9]), "C": np.full(3, np.nan)},
        {"choice": [20] * 3, "RT": [20] * 3, "C": [0] * 3},
        {},
    )


def native(index, label, latency=None, *, choice=None, tie=False, timeout=False, repeat=0):
    return dict(index=index, repeat=repeat, source_id=f"image{index}", noise_level=.68,
                label=label, choice=label if choice is None else choice, tie=tie, timeout=timeout,
                L_s=latency)


def test_calibration_uses_median_cell_residual_not_path_count():
    rows = [native(i, 0, .2) for i in range(5)] + [native(5, 1, .3), native(6, 2, .6)]
    assert score.calibrate_rt(target(), {(r["index"], 0): r for r in rows}) == pytest.approx(.6)
    with pytest.raises(ValueError, match="repeat 0"):
        score.calibrate_rt(target(), [*rows, native(0, 0, .2, repeat=1)])


def test_accuracy_and_rt_are_equal_cell_errors_and_keep_missing_choices():
    human = target([[.75, .25, 0, 0, 0], [.1, .9, 0, 0, 0], [0, 0, 1, 0, 0]])
    rows = [
        native(0, 0, .2), native(1, 0, .4, choice=1),
        native(2, 1, .8), native(3, 1, choice=-1, tie=True),
        native(4, 2, .3), native(5, 2, choice=-1, timeout=True),
    ]
    arm = score.score_arm(human, rows, MARGINS, .5)
    accuracy = (.25 + .4 + .5) / 3
    rt = (.1 + .1) / 3
    assert arm["metrics"]["accuracy_mae"] == pytest.approx(accuracy)
    assert arm["metrics"]["RT_mean_mae_s"] == pytest.approx(rt)
    assert arm["metrics"]["tie_fraction"] == pytest.approx(1 / 6)
    assert arm["metrics"]["timeout_fraction"] == pytest.approx(1 / 6)
    assert arm["objective"]["J"] == pytest.approx(.5 * (accuracy / .2 + rt / .1))
    assert arm["native_paths"] == 6
    assert arm["native_unique_decisions"] == 4
    assert arm["conditions"][2]["model"] == {"RT": .8}
    assert arm["conditions"][2]["human"] == {"RT": .9}
    assert arm["conditions"][2]["native_unique_decisions"] == 1
    assert arm["conditions"][1]["model_response"] == [0, .5, 0, .5, 0]


def test_no_image_pools_classes_equally():
    arm = score.score_no_image(target(), MARGINS)
    for condition in arm["conditions"]:
        assert condition["model_response"] == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0, 0])
        assert condition["model"]["RT"] == pytest.approx((.8 + 1.2 + .9) / 3)
    assert arm["metrics"]["accuracy_mae"] == pytest.approx(2 / 3)


def test_missing_or_invalid_rt_cell_is_ineligible_with_original_choice_metrics():
    rows = [native(0, 0, 0.), native(1, 1, .4), native(2, 2, choice=-1, timeout=True)]
    arm = score.score_arm(target(), rows, MARGINS, 0.)
    assert arm["objective"] is None
    assert arm["invalid_additive_RT_paths"] == 1
    assert arm["conditions"][0]["model"]["RT"] is None
    assert arm["conditions"][1]["model"]["RT"] == .4
    assert arm["conditions"][2]["model"]["RT"] is None
    assert arm["metrics"]["accuracy_mae"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="Native choice"):
        score.score_arm(target(), [dict(rows[0], choice=0.), *rows[1:]], MARGINS, 0.)


def test_comparison_requires_both_improvements_original_choice_guards_and_margins():
    human = target()
    reference = score.score_arm(human, [native(i, i, .1) for i in range(3)], MARGINS, .5)
    rows = [native(i, i, latency) for i, latency in enumerate([.3, .7, .4])]
    good = score.score_arm(human, rows, MARGINS, .5)
    no_image = score.score_no_image(human, MARGINS)
    result = score.compare_arms(reference, good, no_image, MARGINS)
    assert result["passes_scientific_gates"]
    assert result["endpoints_within_pooled_human_margins"] == {"accuracy_mae": True, "RT_mean_mae_s": True}
    assert set(result["matched_reference_choice_guards"]) == set(score.GUARDS)
    worse_accuracy = score.score_arm(human, [dict(rows[0], choice=1), *rows[1:]], MARGINS, .5)
    result = score.compare_arms(reference, worse_accuracy, no_image, MARGINS)
    assert all(result["joint_better_than"].values())
    assert not result["matched_reference_choice_guards"]["accuracy_mae"]
    assert not result["endpoints_within_pooled_human_margins"]["accuracy_mae"]
    assert not result["eligible_for_promotion"]
    assert not score.compare_arms(good, good, no_image, MARGINS)["passes_scientific_gates"]
    r2 = score.score_arm(human, rows + [dict(r, repeat=1) for r in rows], MARGINS, .5)
    with pytest.raises(ValueError, match="same stimulus and repetition coverage"):
        score.compare_arms(reference, r2, no_image, MARGINS)
