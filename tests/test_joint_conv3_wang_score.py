import pytest

from tools.score_joint_conv3_wang import REPORT_FIELDS, objective_vector, validate_pairs


def test_maximin_preserves_a_confidence_regression():
    reference = dict.fromkeys(REPORT_FIELDS, 1.)
    candidate = dict.fromkeys(REPORT_FIELDS, .5)
    candidate["C_mean_mae"] = 1.2
    noise = dict.fromkeys(REPORT_FIELDS, 1.5)
    margins = dict.fromkeys(REPORT_FIELDS.values(), 2.)
    result = objective_vector(reference, candidate, noise, margins, {"nominal": True}, True)
    assert result["min_normalized_gain"] == pytest.approx(-.1)
    assert not result["passes_all_five_with_guards"]
    assert result["optimization_objectives"]["accuracy_mae"] == .25


def test_missing_continuous_coverage_does_not_become_an_objective():
    reference = dict.fromkeys(REPORT_FIELDS, 1.)
    candidate = dict.fromkeys(REPORT_FIELDS, .5)
    candidate["RT_mean_mae_s"] = None
    result = objective_vector(reference, candidate, reference, dict.fromkeys(REPORT_FIELDS.values(), 1.),
                              {"nominal": True}, False)
    assert result["min_normalized_gain"] is None
    assert not result["passes_all_five_with_guards"]
    assert all(value is None for value in result["optimization_objectives"].values())


def test_matched_reference_rejects_changed_readout_or_seed():
    rk = (1, 2)
    baseline = dict(physical_native_path={"slot": 3, "seed": 4},
                    choice=0, tie=False, timeout=False, L_s=.2, gap_hz=4.,
                    threshold_hz=20., readout_gate_fraction=.25, readout_rule="sustained",
                    readout_dwell_ms=20., readout_margin_hz=0., slot=3, native_seed=4)
    candidate = dict(baseline, physical_native_path={"slot": 3, "seed": 4, "ref": "other"},
                     paired_baseline_native_path=baseline["physical_native_path"], choice=1)
    streams = {rk: dict(slot=3, seed=4, cached_reference=None)}
    validate_pairs({rk: baseline}, {rk: candidate}, {}, streams)
    candidate["readout_dwell_ms"] *= 2
    with pytest.raises(ValueError, match="readout or random streams"):
        validate_pairs({rk: baseline}, {rk: candidate}, {}, streams)

