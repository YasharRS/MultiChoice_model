"""Synthetic contract fixtures exercise planning, never stand in for native data."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from behavioral.research import filtered_wang_target as target_api
from tools import advance_filtered_native_wang as advance
from tools import run_filtered_native_wang as runner
from tools.filtered_wang_native import digest, gain_spec, zero_gain_spec
from test_run_filtered_native_wang import native_fixture, repin_bank, save


@pytest.fixture
def experiment(native_fixture, monkeypatch):
    f = native_fixture
    task = "3class"
    target = f["targets"][task]
    # Symmetric human DT cells let either axis alone tie the reference J,
    # while the measured linear response identifies a better combined step.
    for i, cell in enumerate(target["cells"]):
        cell["DT"] = .9 if i < 7 else 1.3 if i < 14 else 1.1
    target["target_sha256"] = target_api._digest({k: v for k, v in target.items() if k != "target_sha256"})
    for task_name in ("3class", "4class"):
        registration = dict(tasks={task_name: dict(sensory=dict(mapping_sha256="d"*64, evidence_sha256="e"*64))})
        f["banks"][task_name]["registration"] = save(f["root"]/task_name/"registration.json", registration)
        repin_bank(f, task_name)
    save(f["model_path"], f["models"])
    monkeypatch.setattr(runner, "prepare_target", lambda selection, task_name: deepcopy(f["targets"][task_name]))
    f["prepared"] = runner.prepare(f["selection"], f["model_path"], f["root"]/"prepared")
    f["manifest"] = runner.checked(f["prepared"])
    return f


def collected(f, name, coordinates=None, *, response="linear", next_request=None, repeats=(0,)):
    folder = f["root"]/name
    task = "3class"
    outputs = f["manifest"]["tasks"][task]
    target, lock = runner.checked(outputs["target"]), runner.checked(outputs["reference_lock"])
    baseline = runner.checked(lock["native_bank"])
    original = runner.checked(lock["native_endpoints"])
    if next_request is None:
        coordinates = [[1., 0.], [0., 1.]] if coordinates is None else coordinates
        def trial(name, x):
            return dict(id=name, parameters=lock["intrinsic_parameters"], repeat_ids=list(repeats),
                        threshold_hz=25., thresholds_hz=[25.], class_gain_spec=gain_spec(np.asarray(x)*.05, 3))
        trials = [trial("reference-zero", [0., 0.])]
        trials.extend(trial(f"probe-{i}", x) for i, x in enumerate(coordinates))
        request = dict(schema="wang_accuracy_dt_native_requests_v1", task=task, phase="all", trials=trials,
            registration=baseline["registration"], paired_plan_sha256=baseline["paired_plan"]["sha256"],
            filtered_target_sha256=target["target_sha256"], filtered_target_file_sha256=outputs["target"]["sha256"],
            base_bridge_sha256="d"*64, base_evidence_sha256="e"*64,
            baseline_bank_sha256=lock["native_bank"]["sha256"], scope="full_current_corpus_filtered_DT3_C1_local_score")
    else:
        request = deepcopy(runner.checked(next_request)["native_request"])
    identity = dict(schema="filtered_wang_native_identity_v1", task=task, package_sha256="f"*64,
        request_sha256=digest(request), geometry_sha256=lock["geometry"]["geometry_sha256"],
        protocol_sha256=lock["native_protocol"]["protocol_sha256"], phase="all", full_images=540)
    inventory = save(folder/"inventory.json", dict(schema="vision_artifact_inventory_v1", ref="fixture/"+name,
        version_number=1, backup_complete=True, status="backed_up", session_status="COMPLETE"))
    deployment = save(folder/"deployment.json", dict(request=request, request_content_sha256=digest(request),
        package_sha256=identity["package_sha256"], plan=baseline["paired_plan"],
        job=dict(kernel_slug="fixture/"+name), submission=dict(version_number=1)))
    records = []
    for number, trial in enumerate(request["trials"]):
        x = np.asarray(trial["class_gain_spec"]["coordinates"])/.05
        rows = []
        for rep in trial["repeat_ids"]:
            for original_row in original:
                row = dict(original_row, repeat=rep, native_seed=123+rep)
                if number:
                    cell = row["index"]//36
                    if response == "linear":
                        row["L_s"] += -.4*x[0] if cell < 7 else .4*x[1] if cell < 14 else 0.
                    elif response == "promising":
                        row["L_s"] += -.2*x[0] if cell < 7 else .2*x[0] if cell < 14 else 0.
                    elif response != "failed":
                        raise ValueError(response)
                rows.append(row)
        endpoints = save(folder/f"endpoints_{number:03d}.json", rows)
        physical_id = digest(dict(spec=trial["class_gain_spec"], repeats=trial["repeat_ids"]))
        validation = save(folder/f"validation_{number:03d}.json", dict(
            schema="filtered_wang_trial_native_validation_v1", trial=trial["id"], physical_trial_identity=physical_id,
            inventory=inventory, source_identity=identity, kinetic_and_dual_gpu_replay_passed=True,
            runtime_schedule_and_parameters_verified=True, strict_25_hz_redecoded=True,
            seed_slot_and_full_coverage_verified=True, baseline_replay_passed=True,
            synthetic=False, fantasy=False, actual_native_execution=True))
        records.append(dict(task=task, id=trial["id"], class_gain_spec=trial["class_gain_spec"],
            intrinsic_parameters=trial["parameters"], repeat_ids=trial["repeat_ids"],
            geometry_sha256=identity["geometry_sha256"], protocol_sha256=identity["protocol_sha256"],
            base_bridge_sha256="d"*64, filtered_target_sha256=target["target_sha256"],
            native_validation_sha256=validation["sha256"], native_validation=validation,
            physical_trial_identity=physical_id, endpoints=endpoints, native_controls_eligible=True))
    cost = save(folder/"cost_ledger.json", dict(schema="filtered_wang_actual_native_cost_v1",
        remote=dict(ref="fixture/"+name, version=1), inventory=inventory, authoritative_job_wall_seconds=None,
        wall_seconds_status="pending_authoritative_remote_runtime", native_device_seconds=123.4,
        completed_full_corpus_trials=len(records), synthetic=False, fantasy=False))
    source = folder/"collector.py"
    source.write_text("# Fabricated contract fixture only.\n", encoding="utf-8")
    bank = dict(schema=advance.BANK_SCHEMA, status="independently_verified_native_bank", baseline_replay_passed=True,
        records=records, inventory=inventory, source_identity=identity, deployment=deployment,
        baseline_bank=lock["native_bank"], source=runner.pin(source), cost_ledger=cost,
        raw_human_outcomes_used=False, remote_submissions=0, new_native_runs=0)
    return save(folder/"verified_bank.json", bank)


def run(f, bank, name, **kwargs):
    return runner.checked(advance.advance(f["prepared"], bank, f["root"]/name, **kwargs))


def test_initial_full_actual_measurements_identify_a_bounded_positive_focused_step(experiment):
    f = experiment
    bank = collected(f, "initial")
    result = run(f, bank, "advance1")
    assert result["decision"]["status"] == "focused_R1_step_requires_actual_measurement"
    assert not result["accepted"] and not result["final_identity_locked"] and result["remote_submissions"] == 0
    assert result["authoritative_wall_cost_pending"]
    request = runner.checked(result["next_request"])
    assert request["kind"] == "focused_R1_step" and not request["accepted"]
    np.testing.assert_allclose(request["normalized_coordinates"], [.5, .5], atol=1e-8)
    assert request["diagnostics"]["predicted_J"] == pytest.approx(0., abs=1e-10)
    assert request["diagnostics"]["predicted_improvement"] > 0
    assert request["native_request"]["trials"][0]["class_gain_spec"] == zero_gain_spec(3)
    assert all(t["repeat_ids"] == [0] for t in request["native_request"]["trials"])
    history = runner.checked(result["actual_history"])
    assert len(history["records"]) == 3 and history["next_request"] == result["next_request"]
    assert history["rounds"][0]["cost_ledger"] == runner.checked(bank)["cost_ledger"]
    for record in history["records"]:
        score = runner.checked(record["score"])
        assert score["actual_native_objective"] and score["DT_offset_s"] == pytest.approx(.4)
        assert record["metadata"]["scope"] == "filtered_DT3_C1_full_cohort_fit"
    assert run(f, bank, "advance1") == result


def test_actual_r1_improvement_requests_paired_r3_without_predicted_acceptance(experiment):
    f = experiment
    initial = run(f, collected(f, "initial", response="promising"), "advance1")
    assert initial["decision"]["status"] == "actual_R1_promising_requires_paired_R3"
    request = runner.checked(initial["next_request"])
    assert request["kind"] == "paired_R3_confirmation"
    assert all(t["repeat_ids"] == [0, 1, 2] for t in request["native_request"]["trials"])
    confirmed = run(f, collected(f, "confirmation", next_request=initial["next_request"], response="promising"),
        "advance2", history=initial["actual_history"], expected_request=initial["next_request"])
    assert confirmed["decision"]["status"] == "bridge_R3_promising_requires_intrinsic_stage"
    assert all(delta < 0 for delta in confirmed["decision"]["paired_R3_J_deltas"])
    assert confirmed["decision"]["final_R10_still_required"]
    assert not confirmed["accepted"] and confirmed["next_request"] is None
    history = runner.checked(confirmed["actual_history"])
    assert sum(r["repeat_ids"] == [0] for r in history["records"]) == 3
    assert sum(r["repeat_ids"] == [0, 1, 2] for r in history["records"]) == 2


def test_failed_actual_prediction_shrinks_trust_and_two_rounds_trigger_bottleneck_review(experiment):
    f = experiment
    first = run(f, collected(f, "initial"), "advance1")
    second = run(f, collected(f, "failed1", next_request=first["next_request"], response="failed"),
        "advance2", history=first["actual_history"], expected_request=first["next_request"])
    assert second["decision"]["failed_prediction"] and second["decision"]["trust_radius"] == .5
    assert second["decision"]["plateau_rounds"] == 1
    assert second["next_request"] is not None
    third = run(f, collected(f, "failed2", next_request=second["next_request"], response="failed"),
        "advance3", history=second["actual_history"], expected_request=second["next_request"])
    assert third["decision"]["status"] == "plateau_requires_bottleneck_review"
    assert third["decision"]["trust_radius"] == .25 and third["next_request"] is None
    assert third["decision"]["plateau_rounds"] == 2 and not third["accepted"]


def test_rank_deficient_initial_archive_requests_a_new_independent_native_probe(experiment):
    f = experiment
    result = run(f, collected(f, "one-axis", [[1., 0.]]), "advance1")
    assert result["decision"]["status"] == "needs_independent_native_probe"
    fit = result["decision"]["linear_response"]
    assert fit["rank"] == 1 and fit["coefficients"] is None
    request = runner.checked(result["next_request"])
    assert request["kind"] == "independent_R1_probe"
    assert abs(request["normalized_coordinates"][1]) > .5


@pytest.mark.parametrize("change", ["raw_producer", "target", "protocol", "controls", "synthetic", "fantasy", "unverified_zero", "source"])
def test_raw_untrusted_mixed_target_and_protocol_measurements_are_rejected(experiment, change):
    f = experiment
    bank_pin = collected(f, "initial")
    bank = runner.checked(bank_pin)
    if change == "raw_producer":
        bank["schema"] = "filtered_wang_native_stage_v1"
    elif change == "target":
        bank["records"][1]["filtered_target_sha256"] = "0"*64
    elif change == "protocol":
        bank["records"][1]["protocol_sha256"] = "0"*64
    elif change == "controls":
        bank["records"][1]["native_controls_eligible"] = False
    elif change in ("synthetic", "fantasy", "unverified_zero"):
        record = bank["records"][1]
        validation = runner.checked(record["native_validation"])
        validation["baseline_replay_passed" if change == "unverified_zero" else change] = change != "unverified_zero"
        record["native_validation"] = save(Path(record["native_validation"]["path"]), validation)
        record["native_validation_sha256"] = record["native_validation"]["sha256"]
    else:
        Path(bank["source"]["path"]).write_text("# changed\n", encoding="utf-8")
    bank_pin = save(Path(bank_pin["path"]), bank)
    with pytest.raises(ValueError):
        run(f, bank_pin, "bad")


@pytest.mark.parametrize("change", ["seed", "slot", "duplicate", "foreign_source", "zero_latency"])
def test_full_native_identity_pairing_and_zero_reference_replay_are_checked_locally(experiment, change):
    f = experiment
    bank_pin = collected(f, "initial")
    bank = runner.checked(bank_pin)
    index = 0 if change == "zero_latency" else 1
    record = bank["records"][index]
    rows = runner.checked(record["endpoints"])
    if change == "seed":
        rows[0]["native_seed"] += 1
    elif change == "slot":
        rows[0]["slot"] += 1
    elif change == "duplicate":
        rows[-1] = deepcopy(rows[0])
    elif change == "foreign_source":
        rows[0]["source_id"] = "foreign"
    else:
        rows[0]["L_s"] += .001
    record["endpoints"] = save(Path(record["endpoints"]["path"]), rows)
    bank_pin = save(Path(bank_pin["path"]), bank)
    with pytest.raises(ValueError):
        run(f, bank_pin, "bad")


def test_duplicate_measurements_and_unrelated_expected_requests_cannot_advance_the_loop(experiment):
    f = experiment
    with pytest.raises(ValueError, match="Duplicate parameter"):
        run(f, collected(f, "duplicate", [[1., 0.], [1., 0.]]), "bad")
    initial_bank = collected(f, "initial")
    initial = run(f, initial_bank, "advance1")
    with pytest.raises(ValueError, match="already ingested"):
        run(f, initial_bank, "again", history=initial["actual_history"])
    candidate = collected(f, "candidate", next_request=initial["next_request"])
    with pytest.raises(ValueError, match="exact prior next-step"):
        run(f, candidate, "missing-request", history=initial["actual_history"])
    request = runner.checked(initial["next_request"])
    request["diagnostics"]["predicted_improvement"] += .01
    other = save(f["root"]/"unrelated_request.json", request)
    with pytest.raises(ValueError, match="not emitted by this actual history"):
        run(f, candidate, "wrong-request", history=initial["actual_history"], expected_request=other)


def test_pending_identical_focused_point_is_withheld_and_costs_cannot_be_fabricated(experiment):
    f = experiment
    bank = collected(f, "initial")
    initial = run(f, bank, "advance1")
    pending = run(f, bank, "with-pending", pending_requests=[initial["next_request"]])
    assert pending["next_request"] is None
    assert pending["decision"]["status"] == "no_new_positive_step_or_confirmation_available"
    bank_doc = runner.checked(bank)
    cost = runner.checked(bank_doc["cost_ledger"])
    cost["native_device_seconds"] = -1.
    bank_doc["cost_ledger"] = save(Path(bank_doc["cost_ledger"]["path"]), cost)
    bad = save(f["root"]/"bad_cost_bank.json", bank_doc)
    with pytest.raises(ValueError, match="device intervals"):
        run(f, bad, "badcost")
