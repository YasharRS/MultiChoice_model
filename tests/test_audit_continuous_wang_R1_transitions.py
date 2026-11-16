import pytest

from tools.audit_continuous_wang_R1_transitions import cell_contributions, focal_comparison


def cow_cell(current):
    return dict(
        noise=.92, true_class="cow", paired_paths=4, human_response=[.5, .25, .25, 0., 0.],
        reference_counts=[2, 1, 1, 0, 0], challenger_counts=current,
        counts=[[1, 1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0] * 5, [0] * 5],
        net_outcome_count_change=[-1, 1, 0, 0, 0],
    )


def test_focal_pair_reports_actual_response_switches_for_each_tier():
    classes = ["cow", "dog", "horse"]
    old = dict(output_order=[*classes, "tie", "timeout"], cells=[cow_cell([1, 2, 1, 0, 0])])
    result, = focal_comparison({"cells": [cow_cell([1, 2, 1, 0, 0])]}, old, "3class", classes)
    assert result["current_observation"] == "increased_rival_choices"
    assert result["current_R1"]["human"] == .25
    assert result["current_R1"]["net_choices"] == 1
    assert result["current_R1"]["switches_into_rival"] == {"cow": 1}
    assert result["current_R1"]["switches_out_of_rival"] == {}
    assert result["archival_R3"] == result["current_R1"]


def test_cell_signed_bias_reconciles_but_is_not_a_maximum_bias_contribution():
    classes = ["cow", "dog", "horse"]
    cell_a = dict(cow_cell([1, 2, 1, 0, 0]), accuracy_MAE_change=.25)
    cell_b = dict(cell_a, true_class="dog", reference_counts=cell_a["challenger_counts"],
                  challenger_counts=cell_a["reference_counts"], accuracy_MAE_change=-.25)
    result = dict(cells=[cell_a, cell_b],
                  guard_delta=dict(choice_jsd=0., accuracy_mae=0., tie_fraction=0., timeout_fraction=0.),
                  response_bias_by_class=[dict(answer=label, signed_change=0.) for label in classes])
    cell_contributions(result, classes)
    a = cell_a["all_cell_guard_contribution"]
    b = cell_b["all_cell_guard_contribution"]
    assert a["choice_jsd"] > 0. and a["choice_jsd"] == pytest.approx(-b["choice_jsd"])
    assert a["accuracy_mae"] == .125
    assert a["response_bias_signed"] == {"cow": -.125, "dog": .125, "horse": 0.}
    assert b["response_bias_signed"] == {"cow": .125, "dog": -.125, "horse": 0.}
