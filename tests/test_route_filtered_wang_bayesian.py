"""Fabricated native-contract fixtures test the authenticated future route."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from behavioral.research import filtered_wang_target as target_api
from tools import advance_filtered_native_wang as advance
from tools import route_filtered_wang_bayesian as router
from tools import run_filtered_native_wang as runner
from behavioral.research.targeted_wang_search import parameter_registry
from tools.filtered_wang_native import gain_spec
from tools.adaptive_filtered_wang_gpu import NATIVE_FIELDS
from test_advance_filtered_native_wang import collected, experiment, run
from test_run_filtered_native_wang import native_fixture, repin_bank, save


def advance_pin(f, name):
    return runner.pin(f["root"]/name/"advance.json")


def route(f, source, name, **kwargs):
    return runner.checked(router.route(f["prepared"], source, f["root"]/name,
                                      candidate_count=16, mc_samples=64, **kwargs))


def biased_preparation(f, monkeypatch, *, human_accuracy=1., dt_margin=.2):
    target = f["targets"]["3class"]
    target["margins"]["DT"] = dt_margin
    for cell in target["cells"]:
        label = cell["label"]
        cell["choice"] = [human_accuracy if choice == label else (1.-human_accuracy)/2. for choice in range(3)]+[0., 0.]
    target["target_sha256"] = target_api._digest({key: value for key, value in target.items() if key != "target_sha256"})
    baseline = f["banks"]["3class"]
    rows = runner.checked(baseline["endpoints"])
    for row in rows:
        if human_accuracy == 1.:
            if row["label"] == 0:
                row["choice"] = 2
        elif row["index"] % 36 >= 18:
            row["choice"] = (row["label"]+1) % 3
    baseline["endpoints"] = save(Path(baseline["endpoints"]["path"]), rows)
    repin_bank(f, "3class")
    save(f["model_path"], f["models"])
    monkeypatch.setattr(runner, "prepare_target", lambda selection, task: deepcopy(f["targets"][task]))
    f["prepared"] = runner.prepare(f["selection"], f["model_path"], f["root"]/"biased_prepared")
    f["manifest"] = runner.checked(f["prepared"])


def change_candidate_accuracy(bank_pin):
    bank = runner.checked(bank_pin)
    for record in bank["records"][1:]:
        rows = runner.checked(record["endpoints"])
        for row in rows:
            slot = row["index"] % 36
            row["choice"] = row["label"] if slot < 16 else (row["label"]+1+slot % 2) % 3
        record["endpoints"] = save(Path(record["endpoints"]["path"]), rows)
    return save(Path(bank_pin["path"]), bank)


def test_flat_initial_actual_cost_routes_one_registered_bias_probe_and_new_compatible_history(experiment, monkeypatch):
    f = experiment
    biased_preparation(f, monkeypatch)
    initial = run(f, collected(f, "initial"), "advance1")
    assert initial["decision"]["status"] == "no_new_positive_step_or_confirmation_available"
    original_pin = initial["actual_history"]
    original = runner.checked(original_pin)
    result = route(f, advance_pin(f, "advance1"), "route1")
    assert result["decision"]["status"] == "registered_Bayesian_initialization_R1_probe_requires_actual_native_measurement"
    request, history = runner.checked(result["next_request"]), runner.checked(result["actual_history"])
    assert request["kind"] == "Bayesian_initialization_R1_probe"
    np.testing.assert_allclose(request["normalized_coordinates"], [2., 0.])
    assert set(request["native_request"]) == NATIVE_FIELDS
    assert history["next_request"] == result["next_request"]
    assert history["records"] == original["records"] and history["rounds"] == original["rounds"]
    assert runner.pin(original_pin["path"]) == original_pin
    assert result["registration"] == history["proposal_policy"]["registration"]
    assert request["proposal_registration"] == result["registration"]
    assert result["exact_cost_ledgers"] == [original["rounds"][0]["cost_ledger"]]
    assert result["decision"]["current_frozen_advance_models_only_four_guards"]
    assert not result["accepted"] and result["remote_submissions"] == 0
    assert route(f, advance_pin(f, "advance1"), "route1") == result


def test_registered_probe_native_result_enters_frozen_advance_then_actual_gp_routes_a_native_request(experiment, monkeypatch):
    f = experiment
    biased_preparation(f, monkeypatch)
    run(f, collected(f, "initial"), "advance1")
    first = route(f, advance_pin(f, "advance1"), "route1")
    measured = collected(f, "measured-probe", next_request=first["next_request"], response="failed")
    second = run(f, measured, "advance2", history=first["actual_history"], expected_request=first["next_request"])
    result = route(f, advance_pin(f, "advance2"), "route2")
    assert result["decision"]["status"] == "registered_Bayesian_R1_step_requires_actual_native_measurement"
    backend = runner.checked(result["backend_diagnostics"])
    assert backend["actual_training_observations"] == 4 and backend["best_expected_improvement"] > 0
    assert backend["actual_reference_J"] > 1. and 0. not in backend["actual_observed_J"]
    request = runner.checked(result["next_request"])
    assert request["kind"] == "Bayesian_R1_step"
    assert request["diagnostics"]["constrained_noisy_expected_improvement"] > 0
    history = runner.checked(result["actual_history"])
    assert history["records"] == runner.checked(second["actual_history"])["records"]
    # The routed history/request is accepted by the unchanged native intake.
    third_bank = collected(f, "measured-GP", next_request=result["next_request"], response="failed")
    third = run(f, third_bank, "advance3", history=result["actual_history"], expected_request=result["next_request"])
    assert third["decision"]["plateau_rounds"] == 2
    plateau = route(f, advance_pin(f, "advance3"), "route3")
    assert plateau["decision"]["status"] == "two_actual_nonimproving_rounds_require_bottleneck_review"
    assert plateau["next_request"] is None


def test_actual_promising_r1_keeps_r3_priority_and_registered_pending_r3_is_not_duplicated(experiment, monkeypatch):
    f = experiment
    initial = run(f, collected(f, "initial", response="promising"), "advance1")
    monkeypatch.setattr(router.bayes, "propose", lambda *args, **kwargs: pytest.fail("R3 must precede GP"))
    result = route(f, advance_pin(f, "advance1"), "route1")
    assert result["decision"]["status"] == "preserved_actual_R1_to_paired_R3_priority"
    request = runner.checked(result["next_request"])
    assert request["native_request"] == runner.checked(initial["next_request"])["native_request"]
    assert all(t["repeat_ids"] == [0, 1, 2] for t in request["native_request"]["trials"])
    waiting = route(f, advance_pin(f, "advance1"), "waiting", pending_requests=[initial["next_request"]])
    assert waiting["decision"]["status"] == "await_registered_paired_R3_before_additional_search"
    assert waiting["next_request"] is None


def test_r3_noise_is_recomputed_from_independently_verified_paired_native_endpoints(experiment):
    f = experiment
    initial = run(f, collected(f, "initial", response="promising"), "advance1")
    bank_pin = collected(f, "R3", next_request=initial["next_request"], response="promising")
    bank = runner.checked(bank_pin)
    candidate = bank["records"][1]
    rows = runner.checked(candidate["endpoints"])
    for row in rows:
        row["L_s"] += .02*row["repeat"]
    candidate["endpoints"] = save(Path(candidate["endpoints"]["path"]), rows)
    bank_pin = save(Path(bank_pin["path"]), bank)
    confirmed = run(f, bank_pin, "advance2", history=initial["actual_history"], expected_request=initial["next_request"])
    assert confirmed["decision"]["status"] == "bridge_R3_promising_requires_intrinsic_stage"
    result = route(f, advance_pin(f, "advance2"), "route2")
    assert result["decision"]["status"] == "actual_R3_requires_independent_five_guard_uncertainty_review"
    noise = runner.checked(result["R3_noise_provenance"])
    record = next(row for row in noise["noise"] if any(row["coordinates"]))
    np.testing.assert_allclose([row["J"] for row in record["per_repeat"]], [0., .1, .2], atol=1e-10)
    assert np.var([row["J"] for row in record["per_repeat"]], ddof=1) == pytest.approx(.01)
    assert all(trace["single_repeat_variance_not_divided_by_three"] for trace in noise["traces"])
    for trace in noise["traces"]:
        for score_pair in trace["per_repeat_scores"]:
            assert runner.checked(score_pair["candidate"])["actual_native_objective"]
            assert runner.checked(score_pair["reference"])["actual_native_objective"]
    assert result["next_request"] is None and not result["accepted"]


def test_new_five_guard_review_catches_accuracy_worsening_hidden_by_lower_dt_dominated_j(experiment, monkeypatch):
    f = experiment
    biased_preparation(f, monkeypatch, human_accuracy=.6, dt_margin=.05)
    first_bank = change_candidate_accuracy(collected(f, "initial", response="promising"))
    first = run(f, first_bank, "advance1")
    assert first["decision"]["status"] == "actual_R1_promising_requires_paired_R3"
    R3 = change_candidate_accuracy(collected(f, "R3", next_request=first["next_request"], response="promising"))
    second = run(f, R3, "advance2", history=first["actual_history"], expected_request=first["next_request"])
    assert second["decision"]["status"] == "bridge_R3_promising_requires_intrinsic_stage"
    result = route(f, advance_pin(f, "advance2"), "route2")
    assert result["decision"]["status"] == "R3_accuracy_or_other_guard_blocks_automatic_promotion"
    review = runner.checked(result["five_guard_promotion_review"])
    trace = review["traces"][0]
    assert trace["aggregate_J_delta"] < 0
    assert trace["aggregate_guard_deltas"]["accuracy_mae"] > 0
    assert not trace["all_five_point_guards_noninferior"]
    assert all(value > 0 for value in trace["paired_repeat_accuracy_deltas"])
    assert not trace["scientific_promotion_allowed"] and result["next_request"] is None


@pytest.mark.parametrize("change", ["score", "coordinates", "validation", "endpoints", "cost", "bank", "round_link", "source"])
def test_history_is_reauthenticated_against_banks_endpoints_validation_cost_and_coordinates(experiment, change):
    f = experiment
    initial = run(f, collected(f, "initial"), "advance1")
    history = runner.checked(initial["actual_history"])
    record = history["records"][1]
    if change == "coordinates":
        record["coordinates"][0] += .1
    elif change == "round_link":
        history["rounds"][0]["new_measurements"].pop()
    else:
        key = {"score": "score", "validation": "native_validation", "endpoints": "endpoints", "bank": "native_bank"}.get(change)
        if key:
            value = runner.checked(record[key])
            if change == "score":
                value["objective"]["J"] = 0.
            elif change == "validation":
                value["actual_native_execution"] = False
            elif change == "endpoints":
                value[0]["native_seed"] += 1
            else:
                value["status"] = "synthetic"
            record[key] = save(Path(record[key]["path"]), value)
        elif change == "cost":
            ledger = history["rounds"][0]["cost_ledger"]
            value = runner.checked(ledger)
            value["native_device_seconds"] += 99.
            history["rounds"][0]["cost_ledger"] = save(Path(ledger["path"]), value)
        else:
            bank = runner.checked(record["native_bank"])
            Path(bank["source"]["path"]).write_text("# changed\n", encoding="utf-8")
    history_pin = save(f["root"]/"forged_history.json", history)
    doc = runner.checked(advance_pin(f, "advance1"))
    doc["actual_history"] = history_pin
    source = save(f["root"]/"forged_advance.json", doc)
    with pytest.raises(ValueError):
        route(f, source, "bad-route")


def test_unregistered_pending_point_cannot_become_a_posterior_reservation(experiment, monkeypatch):
    f = experiment
    biased_preparation(f, monkeypatch)
    run(f, collected(f, "initial"), "advance1")
    first = route(f, advance_pin(f, "advance1"), "route1")
    request = runner.checked(first["next_request"])
    request.pop("proposal_registration")
    unregistered = save(f["root"]/"unregistered_pending.json", request)
    with pytest.raises(ValueError, match="authenticated history registration"):
        route(f, advance_pin(f, "advance1"), "bad", pending_requests=[unregistered])
    # The new registration roots the same actual request in the authenticated
    # parent history, so it can reserve a prospective point without a fake label.
    waiting = route(f, advance_pin(f, "advance1"), "reserved", pending_requests=[first["next_request"]])
    backend = runner.checked(waiting["backend_diagnostics"])
    assert backend["pending_points"] == 1 and backend["actual_training_observations"] == 3
    if waiting["next_request"] is not None:
        assert runner.checked(waiting["next_request"])["normalized_coordinates"] != request["normalized_coordinates"]


def test_historical_failed_r3_does_not_veto_latest_independently_passing_nomination():
    registry = parameter_registry("3class")
    old = dict(coordinates=[1., 0.], native_bank=dict(sha256="a"*64),
               all_five_point_guards_noninferior=False, every_paired_repeat_accuracy_noninferior=False)
    current = dict(coordinates=[0., 1.], native_bank=dict(sha256="b"*64),
                   all_five_point_guards_noninferior=True, every_paired_repeat_accuracy_noninferior=True)
    status, chosen = router._nominated_R3_review([old, current], gain_spec([0., .05], 3),
                                                current["native_bank"], registry)
    assert status == "actual_R3_requires_independent_five_guard_uncertainty_review"
    assert chosen is current and old["all_five_point_guards_noninferior"] is False
    failed = dict(current, every_paired_repeat_accuracy_noninferior=False)
    status, chosen = router._nominated_R3_review([old, failed], gain_spec([0., .05], 3),
                                                failed["native_bank"], registry)
    assert status == "R3_accuracy_or_other_guard_blocks_automatic_promotion" and chosen is failed
    with pytest.raises(ValueError, match="current actual R3 guard trace"):
        router._nominated_R3_review([old, current], gain_spec([.05, 0.], 3), current["native_bank"], registry)
