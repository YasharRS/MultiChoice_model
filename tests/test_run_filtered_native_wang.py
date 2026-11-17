"""Contract checks for local preparation, with explicitly fabricated test fixtures."""
from copy import deepcopy
import json

import numpy as np
import pytest

from behavioral.research import filtered_wang_target as target_api
from behavioral.research import targeted_wang_search as planner
from tools import run_filtered_native_wang as runner


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    return runner.pin(path)


def make_target(task):
    k, count = int(task[0]), 180*int(task[0])
    metadata, cells = {}, []
    for n, noise in enumerate(target_api.NOISES):
        for label in range(k):
            cells.append(dict(noise_level=noise, label=label,
                choice=[float(c == label) for c in range(k)]+[0., 0.], DT=1.,
                valid_observations=dict(choice=720, DT=720)))
            for source in range(36):
                metadata[str((n*k+label)*36+source)] = [f"{label}/{source}", noise, label]
    result = dict(schema=target_api.SCHEMA, task=task, formula=target_api.FORMULA,
        scope="all_user_selected_DT3_C1_images", confidence_scored=False,
        contains_individual_or_image_level_human_outcomes=False,
        images=count, image_ids=list(range(count)), image_metadata=metadata, cells=cells,
        classes=[f"class{i}" for i in range(k)], noise_levels=list(target_api.NOISES),
        margins=dict(accuracy=.1, DT=.2, choice_jsd=.02), observations=20*count,
        participants=20, endpoint_valid_counts=dict(choice=20*count, DT=20*count, RT=20*count, C=18*count))
    result["target_sha256"] = target_api._digest(result)
    return result


@pytest.fixture
def native_fixture(tmp_path):
    models, targets, banks = {"models": {}}, {}, {}
    for task in ("3class", "4class"):
        folder = tmp_path/task
        target = targets[task] = make_target(task)
        parameters = dict(planner.INTRINSIC)
        parameters = {name: entry[2] for name, entry in parameters.items()}
        parameters.update(selective_recurrence_scale=1., sensory_event_scale=1.)
        parameters.update(w_minus=1.-.15*(parameters["w_plus"]-1.)/.85,
                          effective_w_plus=parameters["w_plus"],
                          effective_w_minus=1.-.15*(parameters["w_plus"]-1.)/.85)
        geometry = dict(schema="sized_wang_native_geometry_v1", task=task,
                        total_neurons=1000*int(task[0]), geometry_sha256="a"*64)
        protocol = dict(schema="roshan_wang_native_protocol_v1", stimulus_onset_ms=50.,
                        stimulus_duration_ms=500., rate_window_ms=50., threshold_hz=25.,
                        decision_rule="first_strict_threshold_crossing", protocol_sha256="b"*64)
        rows = [dict(index=index, repeat=0, label=label, source_id=source, noise_level=noise,
                     choice=label, tie=False, timeout=False, L_s=.7, native_seed=123,
                     slot=index % 20, total_neurons=geometry["total_neurons"],
                     geometry_sha256=geometry["geometry_sha256"],
                     native_protocol_sha256=protocol["protocol_sha256"])
                for index in target["image_ids"]
                for source, noise, label in [target["image_metadata"][str(index)]]]
        endpoint_pin = save(folder/"endpoints.json", rows)
        paired_plan = save(folder/"paired_plan.json", {"task": task, "repeat_ids": [0]})
        inventory = save(folder/"inventory.json", dict(schema="vision_artifact_inventory_v1",
            backup_complete=True, session_status="COMPLETE", status="backed_up", errors=[],
            ref="fixture-account/"+task, version_number=1))
        bank = banks[task] = dict(schema="verified_wang_accuracy_dt_native_bank_v1",
            status="independently_verified_native_bank", task=task, phase="all",
            native_controls_eligible=True, threshold_hz=25., repeat_ids=[0],
            geometry_sha256=geometry["geometry_sha256"], protocol_sha256=protocol["protocol_sha256"],
            parameters=parameters, physical_trial_identity="c"*64, image_ids=target["image_ids"],
            endpoints=endpoint_pin, paired_plan=paired_plan, inventory=inventory,
            remote=dict(ref="fixture-account/"+task, version=1))
        bank_pin = save(folder/"bank.json", bank)
        review = save(folder/"review.json", dict(schema="wang_accuracy_dt_native_review_v1",
            task=task, inventory=inventory, banks=[bank_pin], raw_human_outcomes_used=False,
            remote_submissions=0, new_native_runs=0))
        proofs = [dict(proof=save(folder/f"native_proof_{i:03d}.json", {"test_fixture_only": True, "batch": i}))
                  for i in range(len(rows)//20+2)]
        models["models"][task] = dict(native_bank=bank_pin, native_review=review,
            native_inventory=inventory, geometry=geometry, native_protocol=protocol,
            intrinsic_parameters=parameters, physical_trial_identity=bank["physical_trial_identity"],
            verified_activity=proofs)
    model_path = tmp_path/"models.json"
    save(model_path, models)
    selection = tmp_path/"selected.json"
    save(selection, {"test_fixture_only": True})
    return dict(root=tmp_path, models=models, targets=targets, banks=banks,
                model_path=model_path, selection=selection)


def repin_bank(fixture, task):
    model = fixture["models"]["models"][task]
    model["native_bank"] = save(fixture["root"]/task/"bank.json", fixture["banks"][task])
    review = runner.checked(model["native_review"])
    review["banks"] = [model["native_bank"]]
    model["native_review"] = save(fixture["root"]/task/"review.json", review)


def test_preparation_pins_the_same_target_native_reference_and_unit_slope_clock(native_fixture, monkeypatch):
    fixture = native_fixture
    calls = []
    def selected_target(selection, task):
        assert selection == fixture["selection"]
        calls.append(task)
        return deepcopy(fixture["targets"][task])
    monkeypatch.setattr(runner, "prepare_target", selected_target)
    prepared_pin = runner.prepare(fixture["selection"], fixture["model_path"], fixture["root"]/"prepared")
    prepared = runner.checked(prepared_pin)
    assert calls == ["3class", "4class"]
    assert prepared["scope"] == "filtered_DT3_C1_full_cohort_fit"
    assert prepared["objective_formula"] == target_api.FORMULA
    assert not prepared["accepted"] and not prepared["final_identity_locked"]
    assert not prepared["raw_human_upload_allowed"] and not prepared["duplicate_submission_allowed"]
    for task, outputs in prepared["tasks"].items():
        target = runner.checked(outputs["target"])
        lock = runner.checked(outputs["reference_lock"])
        score = runner.checked(outputs["baseline_score"])
        registry = runner.checked(outputs["registry"])
        probes = runner.checked(outputs["initial_probes"])
        assert target == fixture["targets"][task]
        assert lock["target"] == outputs["target"]
        assert lock["baseline_score"] == outputs["baseline_score"]
        assert lock["native_bank"] == fixture["models"]["models"][task]["native_bank"]
        assert lock["DT_slope"] == 1. and lock["DT_offset_s"] == pytest.approx(.3)
        assert lock["offset_frozen_for_all_candidates"]
        assert not lock["fitted_DT_regression"] and not lock["fitted_probabilistic_choice_readout"]
        assert not lock["confidence_in_objective"]
        assert score["actual_native_objective"] and score["paired_reference_verified"]
        assert score["objective"]["J"] == pytest.approx(0., abs=1e-12)
        assert score["coverage"]["observed_paths"] == 180*int(task[0])
        assert probes["reference_lock"] == outputs["reference_lock"]
        assert probes["q95_and_global_gain_fixed"] and probes["actual_native_measurements_required"]
        assert len(probes["probes"]) == 2*(int(task[0])-1)
        assert len({tuple(p["coordinates"]) for p in probes["probes"]}) == len(probes["probes"])
        assert all(np.count_nonzero(p["coordinates"]) == 1 for p in probes["probes"])
        assert all(p["parameters"][key] == value for p in probes["probes"]
                   for key, value in registry["fixed_parameters"].items())
        # The preserved reference was already scored; do not relaunch a duplicate
        # neutral scientific observation as a newly proposed parameter point.
        assert not any(p["kind"] == "neutral_reference" for p in probes["probes"])
    assert runner.prepare(fixture["selection"], fixture["model_path"], fixture["root"]/"prepared") == prepared_pin


@pytest.mark.parametrize("change", ["neurons", "duration", "onset", "window", "threshold", "decoder", "bank_parameters", "physical_identity"])
def test_reference_rejects_a_different_geometry_stimulus_decoder_or_intrinsic_identity(native_fixture, change):
    fixture = native_fixture
    model = fixture["models"]["models"]["3class"]
    if change == "neurons":
        model["geometry"]["total_neurons"] = 2000
    elif change in ("duration", "onset", "window", "threshold", "decoder"):
        key, value = {"duration": ("stimulus_duration_ms", 1000.), "onset": ("stimulus_onset_ms", 0.),
                      "window": ("rate_window_ms", 100.), "threshold": ("threshold_hz", 20.),
                      "decoder": ("decision_rule", "probabilistic_readout")}[change]
        model["native_protocol"][key] = value
    elif change == "bank_parameters":
        model["intrinsic_parameters"] = dict(model["intrinsic_parameters"], w_plus=1.7)
    else:
        model["physical_trial_identity"] = "f"*64
    with pytest.raises(ValueError, match="identity changed"):
        runner.native_reference(fixture["models"], "3class")


@pytest.mark.parametrize("change", [dict(status="unverified"), dict(phase="train_full"),
    dict(native_controls_eligible=False), dict(threshold_hz=20.), dict(repeat_ids=[0, 1, 2])])
def test_only_a_verified_complete_eligible_current_r1_bank_can_calibrate_the_clock(native_fixture, change):
    fixture = native_fixture
    fixture["banks"]["3class"].update(change)
    repin_bank(fixture, "3class")
    with pytest.raises(ValueError, match="eligible current native reference R1"):
        runner.native_reference(fixture["models"], "3class")


@pytest.mark.parametrize("change", ["missing", "foreign_protocol", "foreign_geometry", "wrong_size"])
def test_reference_endpoint_coverage_geometry_protocol_and_size_are_verified(native_fixture, change):
    fixture = native_fixture
    bank = fixture["banks"]["3class"]
    rows = runner.checked(bank["endpoints"])
    if change == "missing":
        rows.pop()
    else:
        key, value = {"foreign_protocol": ("native_protocol_sha256", "f"*64),
                      "foreign_geometry": ("geometry_sha256", "f"*64), "wrong_size": ("total_neurons", 2000)}[change]
        rows[0][key] = value
    bank["endpoints"] = save(fixture["root"]/"3class"/"endpoints.json", rows)
    repin_bank(fixture, "3class")
    with pytest.raises(ValueError, match="endpoint geometry/protocol or complete image coverage"):
        runner.native_reference(fixture["models"], "3class")


@pytest.mark.parametrize("change", ["duplicate_image", "foreign_source", "foreign_repeat"])
def test_preparation_cannot_calibrate_a_clock_from_duplicate_or_foreign_target_endpoints(native_fixture, monkeypatch, change):
    fixture = native_fixture
    bank = fixture["banks"]["3class"]
    rows = runner.checked(bank["endpoints"])
    if change == "duplicate_image":
        rows[-1] = dict(rows[0])
    elif change == "foreign_source":
        rows[0]["source_id"] = "another/source"
    else:
        rows[0]["repeat"] = 1
    bank["endpoints"] = save(fixture["root"]/"3class"/"endpoints.json", rows)
    repin_bank(fixture, "3class")
    save(fixture["model_path"], fixture["models"])
    monkeypatch.setattr(runner, "prepare_target", lambda selection, task: deepcopy(fixture["targets"][task]))
    with pytest.raises(ValueError):
        runner.prepare(fixture["selection"], fixture["model_path"], fixture["root"]/"prepared")


def test_frozen_clock_does_not_refit_itself_when_candidate_native_latencies_change(native_fixture):
    fixture = native_fixture
    target = fixture["targets"]["3class"]
    _, bank, reference = runner.native_reference(fixture["models"], "3class")
    offset = runner.calibrate_dt_offset(target, reference)
    candidate = [dict(row, L_s=row["L_s"]+.2) for row in reference]
    score = runner.score_native(target, candidate, offset, reference_rows=reference)
    assert score["DT_offset_s"] == pytest.approx(.3)
    assert score["metrics"]["DT_mean_mae_s"] == pytest.approx(.2)
    assert score["objective"]["J"] == pytest.approx(1.)
    assert bank["repeat_ids"] == [0]


def test_immutable_prepared_records_and_native_proofs_detect_changed_contents(native_fixture):
    fixture = native_fixture
    pin = runner.write_new(fixture["root"]/"record.json", {"offset": .3})
    assert runner.write_new(fixture["root"]/"record.json", {"offset": .3}) == pin
    with pytest.raises(ValueError, match="Existing record differs"):
        runner.write_new(fixture["root"]/"record.json", {"offset": .4})
    save(fixture["root"]/"record.json", {"offset": .4})
    with pytest.raises(ValueError, match="Changed pinned input"):
        runner.checked(pin)
    proof = fixture["models"]["models"]["3class"]["verified_activity"][0]["proof"]
    save(fixture["root"]/"3class"/"native_proof_000.json", {"changed_fixture": True})
    with pytest.raises(ValueError, match="native proof changed"):
        runner.native_reference(fixture["models"], "3class")


@pytest.mark.parametrize("change", ["review_membership", "review_inventory", "bank_inventory", "incomplete_backup",
    "running", "foreign_ref", "foreign_version", "missing_control_proof"])
def test_terminal_backup_and_independent_review_are_bound_to_the_exact_bank(native_fixture, change):
    fixture = native_fixture
    model = fixture["models"]["models"]["3class"]
    bank = fixture["banks"]["3class"]
    review = runner.checked(model["native_review"])
    if change == "review_membership":
        review["banks"] = []
    elif change == "review_inventory":
        review["inventory"] = dict(review["inventory"], sha256="f"*64)
    elif change == "bank_inventory":
        bank["inventory"] = dict(bank["inventory"], sha256="f"*64)
        repin_bank(fixture, "3class")
        review = runner.checked(model["native_review"])
    elif change == "missing_control_proof":
        model["verified_activity"].pop()
    else:
        inventory = runner.checked(model["native_inventory"])
        field, value = {"incomplete_backup": ("backup_complete", False), "running": ("session_status", "RUNNING"),
                        "foreign_ref": ("ref", "another/account"), "foreign_version": ("version_number", 2)}[change]
        inventory[field] = value
        inventory_pin = save(fixture["root"]/"3class"/"inventory.json", inventory)
        model["native_inventory"] = inventory_pin
        bank["inventory"] = inventory_pin
        review["inventory"] = inventory_pin
        model["native_bank"] = save(fixture["root"]/"3class"/"bank.json", bank)
        review["banks"] = [model["native_bank"]]
    model["native_review"] = save(fixture["root"]/"3class"/"review.json", review)
    with pytest.raises(ValueError, match="exact run|both control proofs"):
        runner.native_reference(fixture["models"], "3class")
