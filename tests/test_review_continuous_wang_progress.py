import hashlib

import pytest

from decision.synaptic_precision import SynapticCircuit
from tools.control_final_wang_feedback import VARIABILITY_SCHEMA
from tools.propose_final_wang_fit import CHOICE_GUARDS, SCHEMA, save
from tools.review_continuous_wang_progress import (
    CONTROLLER_SCHEMA, TASK_OBSERVATIONS, TASK_STIMULI, classify, measure_windows, read_R3, review, scientific_progress,
)


def setting(w_plus):
    circuit = SynapticCircuit(w_plus=w_plus).to_dict()
    return dict(circuit=circuit)


def arm(jsd, cost, *, bias=.05):
    return dict(objective={"J": cost}, metrics=dict(choice_jsd=jsd, accuracy_mae=.095,
                max_response_bias=bias, tie_fraction=0., timeout_fraction=0.,
                DT_mean_mae_s=.08, C_mean_mae=8.))


def score(task, objective, repeats, *, reference=True, parameters=1.6, bias=.05):
    ref = arm(.025, 1.2)
    arms = dict(reference=ref, no_image=arm(.1, 2.))
    if not reference:
        arms["candidate"] = arm(.020, 1.1, bias=bias)
    target = arms.get("candidate", ref)
    ref["native_paths"] = target["native_paths"] = TASK_STIMULI[task] * repeats
    deltas = {name: target["metrics"][name] - ref["metrics"][name] for name in CHOICE_GUARDS}
    return dict(task=task, repeats=repeats, registration=objective, status="scored", complete_coverage=True,
                actual_native_objective=True, observer_refits=0, RT_scored=False,
                original_observations=TASK_OBSERVATIONS[task], candidate_setting=setting(parameters),
                arms=arms, J=target["objective"]["J"], guard_deltas=deltas,
                matched_reference_choice_guards={name: value <= 1e-12 for name, value in deltas.items()},
                endpoints_within_pooled_human_margins=dict(choice_jsd=False, accuracy_mae=False,
                                                           DT_mean_mae_s=True, C_mean_mae=True),
                joint_better_than=dict(reference=not reference, no_image=True),
                margins=dict(choice_jsd=.01, accuracy=.08, DT=.16, C=10.))


def test_queue_and_failures_do_not_age_behavioral_evidence(tmp_path):
    objective = save(tmp_path / "objective.json", {})
    guides = {task: dict(absolute_difference_guide={name: .03 for name in ("J", *CHOICE_GUARDS)})
              for task in TASK_OBSERVATIONS}
    guide = save(tmp_path / "guide.json", dict(schema=VARIABILITY_SCHEMA, registration=objective, tasks=guides))
    tasks = {}
    for task in TASK_OBSERVATIONS:
        ref = save(tmp_path / f"{task}-baseline.json", score(task, objective, 1))
        tasks[task] = dict(measurements=[dict(parameters=setting(1.6)["circuit"], repeat_ids=[0], score=ref)])
    start = dict(schema=SCHEMA, objective_registration=objective, repeat_variability=guide, tasks=tasks)
    archive = save(tmp_path / "bootstrap.json", start)
    t11 = tasks["3class"]
    negative = save(tmp_path / "negative.json", dict(
        task="3class", status="verified", scientific_status="native_control_infeasible",
        native_controls_eligible=False))
    technical = save(tmp_path / "technical.json", dict(task="3class", status="verified_terminal_technical_failure"))
    t11["nominal_observations"] = [dict(parameters=setting(1.7)["circuit"], passed=False, receipt=negative)]
    t11["pending"] = [setting(1.8)["circuit"]]
    history = save(tmp_path / "history.json", start)
    state = tmp_path / "state.json"
    saved = save(state, dict(schema=CONTROLLER_SCHEMA, bootstrap=archive, history=history, confirmation={},
        jobs=[
            dict(task="3class", request_id="nominal", status="native_controls_infeasible",
                 bank=negative, parameters=setting(1.7)["circuit"]),
            dict(task="3class", request_id="compiler", status="native_objective_unavailable", bank=technical),
            dict(task="3class", request_id="queue", status="awaiting_exact_terminal_preservation", kaggle="QUEUED"),
        ]))
    output = review(state)
    t11_review = output["tasks"]["3class"]
    assert output["observed_controller_snapshot"] == saved
    assert hashlib.sha256(state.read_bytes()).hexdigest() == saved["sha256"]
    assert t11_review["status"] == "awaiting_verified_feedback"
    assert t11_review["new_nominal_failures"] == 1
    assert t11_review["job_counts"] == {"verified_nominal_failure": 1, "verified_technical_failure": 1, "queued": 1}
    assert t11_review["new_scored_R1_count"] == 0 and not t11_review["R1_windows"]


def test_review_requires_two_completed_behavioral_windows_and_resolved_repeat_evidence():
    archive = [dict(receipt={"tag": "baseline"}, max_endpoint_margin_excess=2.)]
    new = [dict(receipt={"tag": index}, max_endpoint_margin_excess=2.) for index in range(6)]
    partial = measure_windows(archive, new[:-1])
    full = measure_windows(archive, new)
    assert len(partial) == 1
    assert len(full) == 2 and all(window["R1_reduction"] == 0. for window in full)
    for kwargs, expected in [
        ((partial, False, [], [], [], ""), "insufficient_new_measured_feedback"),
        ((full, False, [{"pending": True}], [], [], ""), "paired_confirmation_pending_or_available"),
        ((full, False, [], [], [], "waiting_for_R3_capacity"), "paired_confirmation_pending_or_available"),
        ((full, False, [], [], [], ""), "scientific_localization_review_due"),
        ((full, True, [], [], [], ""), "verified_paired_constraint_improvement"),
        (([], False, [], [False, False, True, False, True, False], [], ""), "native_operating_region_review_due"),
    ]:
        assert classify(*kwargs) == expected


def test_paired_progress_requires_registered_guards_even_with_lower_cost(tmp_path):
    obj = save(tmp_path / "objective.json", {})
    parameters = setting(1.7)["circuit"]
    bank = save(tmp_path / "bank.json", dict(task="3class", status="verified", repeats_per_image=3,
                                           native_controls_eligible=True, physical_parameters=parameters,
                                           native_data_paths=1620))
    proof = dict(status="R3_reviewed_paired_full_corpus", contributed_to_R1_BO=False, bank=bank,
                 per_repeat_comparisons=[dict(repeat=i, paired_J_delta=-.1 if i < 2 else .01)
                                         for i in range(3)], improved_pairs=2)
    for case, bias in [("clean", .05), ("biased", .08)]:
        pooled = score("3class", obj, 3, reference=False, parameters=1.7, bias=bias)
        receipt = save(tmp_path / f"{case}.json", dict(proof, pooled_score=pooled, eligible_to_lock=bias == .05))
        _, result = read_R3(receipt, obj, "3class")
        assert result["verified_paired_gains"] == 2
        assert scientific_progress(result) is (bias == .05)
    forged = save(tmp_path / "forged.json", dict(proof, pooled_score=pooled, eligible_to_lock=True))
    with pytest.raises(ValueError, match="registered paired checks"):
        read_R3(forged, obj, "3class")
