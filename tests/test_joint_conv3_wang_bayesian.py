import os

import numpy as np
import pytest

from tools.joint_conv3_wang_bayesian import MINIMUM_MEASURED, same_domain, suggest
from tools.propose_joint_conv3_wang_wave import METRICS, observed_constraint_margins


def point(x, y, *, delivery="weighted_Conv3_rate_Poisson", connector="direct",
          intrinsic="circuit", state="measured_joint_objectives"):
    shape = [(x - .5) ** 2, (y - 1.03) ** 2, (x - .65) ** 2 + (y - 1) ** 2,
             (x - .74) ** 2, (y - .95) ** 2]
    margins = {"nominal_controls": -1., "focal_directions": x - .45}
    return dict(task="4class", comparable_family="native", delivery=delivery, variant="competition",
                connector={"sha256": connector}, intrinsic_parameters_sha256=intrinsic,
                state=state, score=f"{x}:{y}:{delivery}:{connector}:{intrinsic}", direct_fraction=x,
                direct_gain=y, objectives={k: 1 + .2*v for (k, v) in zip(METRICS, shape, strict=True)},
                constraint_margins=margins, measured_guard_failures=[] if x <= .45 else ["focal_directions"],
                observer_identity="shared", reference_response_identity="shared", shared_baseline="shared",
                normalization="shared")


def grid():
    return [point(x, y) for x in (.3, .5, .8) for y in (.84, 1., 1.16)]


def test_do_not_pool_delivery_connectors_or_wang_parameters():
    anchor = point(.3, .84)
    rows = [anchor, point(.4, .95, delivery="actual_events"), point(.5, 1., connector="other"),
            point(.7, 1.1, intrinsic="other_wang")]
    assert same_domain(rows, anchor) == [anchor]
    result = suggest(rows, anchor, 2)
    assert result["status"] == "insufficient_independent_fraction_gain_support"
    assert result["choices"] == []


def test_one_dimensional_measurements_cannot_fit_two_dimensional_gp():
    rows = [point(x, 1.) for x in np.linspace(.2, .95, MINIMUM_MEASURED)]
    result = suggest(rows, rows[0], 2)
    assert result["status"] == "insufficient_independent_fraction_gain_support"
    assert result["support"] == MINIMUM_MEASURED


def test_constrained_bayesian_optimizer_real_acquisition():
    if os.environ.get("JOINT_BOTORCH_TEST") != "1":
        pytest.skip("Run explicitly with the project's isolated BoTorch runtime")
    rows = grid()
    bad = point(.7, 1.1, state="nominal_control_ineligible")
    bad.update(constraint_margins={"nominal_controls": 1.}, objectives=None)
    result = suggest([bad, *rows], rows[0], 2)
    assert result["status"] == "constrained_batch_qLogNEHVI", result
    assert len(result["choices"]) == 2
    control_counts = {element["name"]: element["observations"] for element in result["modeled_controls"]}
    assert control_counts == {"focal_directions": 9, "nominal_controls": 10}
    for fraction, gain in result["choices"]:
        assert .3 <= fraction <= .8 and .84 <= gain <= 1.16
        assert (fraction, gain) not in {(x["direct_fraction"], x["direct_gain"]) for x in [bad, *rows]}
    assert result["unknown_R1_noise_estimated_not_fixed"]


def test_signed_guard_margins_keep_focal_no_change_infeasible():
    choice = dict(metrics={"reference": {"max_response_bias": .04, "tie_fraction": 0., "timeout_fraction": .02},
                           "candidate": {"max_response_bias": .03, "tie_fraction": 0., "timeout_fraction": .02}},
                  easy_accuracy_mae={"reference": .1, "candidate": .2},
                  focal=[{"reference_error": .2, "candidate_error": .1},
                         {"reference_error": .3, "candidate_error": .3}])
    guards = {k: True for k in ("max_response_bias", "tie_fraction", "timeout_fraction", "nominal_controls")}
    guards.update(easy_accuracy_error=False, focal_directions=False)
    result = observed_constraint_margins({"native_choice": choice, "guards": guards})
    assert result["focal_directions"] > 0.
    assert result["timeout_fraction"] <= 0.
    assert result["easy_accuracy_error"] > 0.

