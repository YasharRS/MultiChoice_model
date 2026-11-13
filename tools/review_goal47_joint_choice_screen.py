"""Independently apply the active Goal47 choice-only rule to a verified joint pilot."""

from argparse import ArgumentParser
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import score_joint_conv3_wang as joint
from tools import score_goal47_direct_choices as direct
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.vision_artifacts import _io_path, sha256_file
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.validate_goal38_reporting_folds import checked, require


WORK = direct.ROOT.parent / "work"
PANEL_SHA = "a6828243207d3991c420175e964047a3f38eda06ebd35ba660cca280debb254a"
SCHEMA = "goal47_independent_joint_choice_screen_v1"


def normalized(rows):
    return {index: row for (index, repeat), row in rows.items() if repeat == 0}


def verify_direct(target, samples, arm, k):
    labels = {(row["noise_level"], row["label"]) for row in samples.values()}
    require(sorted(labels) == target.groups and all(
        sum((row["noise_level"], row["label"]) == group for row in samples.values()) == 6 for group in labels),
        "The balanced panel changed")
    tally = {group: np.zeros(k+2, dtype=np.int64) for group in labels}
    for index, row in arm.items():
        item = samples[index]
        column = row["choice"] if row["choice"] >= 0 else k+int(row["timeout"])
        tally[item["noise_level"], item["label"]][column] += 1
    matrix = np.stack([tally[g] for g in target.groups])
    require(np.all(matrix.sum(axis=1) == 6), "Actual categorical outcomes are missing")
    return matrix / 6.


def preservation(root, job, terminal):
    inventory_path = root / "artifact_inventory" / (job["job"] + ".json")
    inventory = WindowsArtifactInventory(inventory_path, job, terminal, root)
    saved = inventory.value
    require(saved["backup_complete"] is True and not inventory.unavailable
            and not saved.get("listing_stale") and saved["session_status"] == terminal["status"],
            "Exact-version artifacts must be fully preserved")
    folder = Path(saved["local_directory"]).resolve()
    logs = {}
    for field in ("log_backup", "live_log_backup"):
        receipt = saved.get(field)
        if not receipt or not receipt.get("local_path"):
            continue
        path = Path(receipt["local_path"]).resolve(strict=True)
        require(path.parent == folder and _io_path(path).stat().st_size == receipt["bytes"]
                and sha256_file(path) == receipt["sha256"], "Exact-version log digest differs")
        logs[field] = dict(path=str(path), sha256=receipt["sha256"], bytes=receipt["bytes"],
                           status=receipt.get("status", "captured"))
        if field == "live_log_backup":
            log_manifest = Path(receipt["manifest_path"]).resolve(strict=True)
            require(log_manifest.parent == folder, "Live log manifest escaped exact-version backup")
            live = read(log_manifest)
            require(live["ref"] == terminal["ref"] and live["version_number"] == 1
                    and len(live["events"]) == receipt["events"],
                    "Live log has another exact version")
            logs[field]["stream_manifest"] = bind(log_manifest)
    return dict(inventory=bind(inventory_path), files=len(inventory.verified),
                bytes=sum(item["downloaded_bytes"] for item in inventory.files.values()), logs=logs)


def verify_receipts(row, phase):
    manifest = read(checked(row["manifest"]))
    job, = manifest["jobs"]
    state = Path(row["state"]).resolve(strict=True)
    root = state.parent
    require(root.is_relative_to((WORK / "kaggle_parallel_vision").resolve()) and
            manifest["run_id"] == root.name and job["job"] == row["job"] and
            job["tasks"] == [row["task"]] and job["account"] == row["account"],
            "Registered private job differs")
    controller_path = Path(row["controller"]).resolve(strict=True)
    require(controller_path == root / "joint_conv3_wang_controller.json", "Require the exact existing controller")
    controller = read(controller_path)
    stage = controller["stage"]
    require(controller["preparation"] == row["preparation"] and
            stage in {"scored", "requires_review", "remote_failed_preserved"},
            "Wait for the existing job and scorer to terminate")
    terminal_ref = controller["terminal"]
    terminal_path = checked(terminal_ref)
    terminal = read(terminal_path)
    saved = terminal["jobs"][row["job"]]
    require(terminal_path == root / "terminal_deployment_01.json" and terminal["run_id"] == root.name
            and saved["ref"] == job["kernel_slug"] and saved["version_number"] == 1
            and saved["status"] == controller["exact_status"], "Wrong exact terminal job")
    official_ref = controller["official"]
    official_path = checked(official_ref)
    proof = read(official_path)
    official, = proof["jobs"]
    require(official_path == root / "server_submission_validation_01.json" and proof["status"] == "verified"
            and proof["jobs_manifest_sha256"] == row["manifest"]["sha256"]
            and official["ref"] == saved["ref"] and official["version"] == 1
            and official["is_private"] is True and official["enable_gpu"] is True
            and official["source_fingerprint"] == saved["source_fingerprint"],
            "Official notebook proof differs")
    prep = read(checked(row["preparation"]))
    require(prep["jobs_manifest"] == row["manifest"] and prep["phase"] == phase
            and prep["variant"] == job["native_plan"]["joint_variant"],
            "Prepared task or variant differs")
    delta_fields = job["changed_parameters"]
    params = job["native_plan"]["candidates"][0]["circuit"]
    result = dict(job=saved["ref"], task=row["task"], variant=prep["variant"],
                  terminal_status=saved["status"], terminal=terminal_ref, official_submission=official_ref,
                  controller=bind(controller_path), direct_fraction=prep.get("direct_fraction", 1.),
                  changed_parameters={name: params[name] for name in delta_fields},
                  preservation=preservation(root, job, saved),
                  cost=dict(submit_to_terminal_observation_s=(
                      datetime.fromisoformat(saved["checked_at"])-datetime.fromisoformat(saved["submitted_at"])
                  ).total_seconds(), local_calls=[entry for entry in controller["history"]
                       if entry["tool"] in {"backup_vision_outputs", "collect_joint_conv3_wang_native",
                                            "score_joint_conv3_wang"}]))
    if stage == "remote_failed_preserved":
        require(saved["status"] != "COMPLETE", "Expected a terminal remote technical failure")
        return result | dict(status="preserved_technical_failure", measured_choice=None,
                             eligible_for_bayesian_observation=False)

    recovery_path = root / "goal47_joint_local_recovery_01.json"
    record = controller
    if stage == "requires_review" and recovery_path.exists():
        record = read(recovery_path)
        result["local_recovery"] = bind(recovery_path)
        require(record["schema"] == "goal47_exact_joint_collection_recovery_v1"
                and record["original_controller"] == result["controller"]
                and record["terminal"] == terminal_ref and record["official"] == official_ref
                and record["preserved_inventory"] == result["preservation"]["inventory"]
                and record["new_remote_submissions"] == record["new_neural_paths"] == 0,
                "Local recovery is not bound to the original version and backup")
    bank_ref = record["bank"]
    bank = read(checked(bank_ref))
    report_ref = record.get("score")
    report = read(checked(report_ref)) if report_ref else None
    require(bank["schema"] == "joint_conv3_wang_native_bank_v1" and bank["task"] == row["task"]
            and bank["preparation"] == row["preparation"] and bank["status"] == "verified"
            and bank["phase"] == phase and bank["panel"] == prep["panel"]
            and bank["terminal_state"] == terminal_ref and bank["official_submission"] == official_ref
            and bank["inventory"] == result["preservation"]["inventory"]
            and bank["published_files_rehashed"] == result["preservation"]["files"]
            and bank["published_bytes"] == result["preservation"]["bytes"]
            and saved["status"] == bank["terminal_status"] == "COMPLETE", "Require a verified same-panel native bank")
    checked(bank["frozen_checkpoint"])
    if report is not None:
        require(report["schema"] == "joint_conv3_wang_behavioral_score_v1"
                and report["task"] == row["task"] and bank["panel"] == report["panel"]
                and report["bank"] == bank_ref and report["held_outcomes_read"] is False
                and report["human_fit_accepted"] is False, "Joint score points to another bank")
    else:
        require(stage == "requires_review", "Joint score is missing")
    result.update(bank=bank_ref, joint_score=report_ref, frozen_checkpoint=bank["frozen_checkpoint"],
                  nominal=bank["nominal_controls"], score_failure=record.get("error") if report is None else None)
    result["cost"].update(worker_wall_seconds=bank["worker_wall_seconds"],
                          collector_cpu_seconds=bank["actual_process_seconds"],
                          collector_wall_seconds=bank["actual_wall_seconds"])
    if not bank["readout_eligible"]:
        require(bank["native_data_paths"] == 0 and (report is None or report["status"] == "nominal_control_ineligible"),
                "Nominal ineligibility must carry no native image observations")
        return result | dict(status="nominal_control_ineligible", native_data_paths=0,
                             measured_choice=None, eligible_for_bayesian_observation=False)
    return result | dict(status="verified_native_ready")


def verify_joint_result(producer, target, a, b, result, control, margins):
    reference, candidate = (joint.make_native(list(rows.values()), target.k) for rows in (a, b))
    for arm in ("reference", "candidate", "no_image"):
        np.testing.assert_allclose(result["losses"][arm], producer["native_choice"]["losses"][arm], atol=1e-12, rtol=0.)
    scored = producer["native_choice"]
    require(result["guards"] == scored["guards"] and len(result["focal"]) == len(scored["focal"]),
            "Joint scorer choice guards or focal support differ")
    for direct_cell, scored_cell in zip(result["focal"], scored["focal"], strict=True):
        require(all(direct_cell[key] == scored_cell[key] for key in ("stimulus", "answer", "noise", "improved")),
                "Joint scorer focal outcome differs")
        fields = ("human", "reference", "candidate", "reference_error", "candidate_error")
        np.testing.assert_allclose([direct_cell[key] for key in fields], [scored_cell[key] for key in fields],
                                   atol=1e-12, rtol=0.)
    require(producer["observers_refit_on_candidate"] is False and producer["neural_readout_unchanged"] is True,
            "Continuous comparisons require the same readout and observer")
    comparison = {}
    no_image = joint.metrics_for_prediction(target, control)
    fields = {"DT": "DT_mean_mae_s", "RT": "RT_mean_mae_s", "C": "C_mean_mae"}
    for arm, native in (("reference", reference), ("candidate", candidate)):
        means = {}
        values = joint.native_predictions(native, producer["shared_observer"])
        groups = np.array([target.groups.index((row["noise_level"], row["label"]))
                           for row in native.rows])[native.valid_indices]
        for endpoint, field in fields.items():
            averaged = np.array([values[endpoint][groups == i].mean() if np.any(groups == i) else np.nan
                                 for i in range(len(target.groups))])
            shown = producer["arm_measurements"][arm]["cont_means"][endpoint]
            np.testing.assert_allclose(averaged, np.asarray(shown, dtype=float), atol=1e-11, rtol=0.)
            observed = target.means[endpoint]
            valid = np.isfinite(observed) & np.isfinite(averaged)
            value = float(np.mean(np.abs(averaged[valid]-observed[valid]))) if valid.any() else None
            reported = producer["arm_measurements"][arm]["metrics"][field]
            require((reported is None and value is None) or (
                reported is not None and value is not None and abs(reported-value) <= 1e-11),
                "Joint scorer continuous error differs")
            means[endpoint] = dict(mae=value, defined_conditions=int(valid.sum()))
        comparison[arm] = means
    return dict(complete=producer["estimation_complete"], arm_mae=comparison,
                only_noise_mae={key: no_image[field] for key, field in fields.items()},
                original_margins={key: margins[key] for key in fields},
                same_observer_both_arms=True, calibration_scope="source_0 discovery only")


def score(row, panel_ref):
    outcome = verify_receipts(row, "screen")
    if outcome["status"] != "verified_native_ready":
        return outcome
    bank = read(checked(outcome["bank"]))
    report_ref = outcome["joint_score"]
    producer = read(checked(report_ref)) if report_ref else None
    require(bank["panel"] == panel_ref, "Require the original locked Goal47 panel")
    panel = read(checked(panel_ref))
    task = bank["task"]
    k = int(task[0])
    samples, observations, discover, _, fold, classes = joint.local_support(panel, task, "screen")
    require(len(samples) == bank["native_data_paths"] == 30*k and bank["native_repetitions_per_image"] == 1
            and len(observations) == 20*len(samples), "Only the original actual one-repeat screen is eligible")
    a, b = (joint.validate_endpoints(bank[name], samples, (0,), task)
            for name in ("reference_endpoint", "candidate_endpoint"))
    archived = read(checked(dict(path=str(direct.REFERENCE), sha256=direct.REFERENCE_SHA)))
    origin = joint.archive_subset(archived["tasks"][task]["endpoints"],
                                  set(panel["tasks"][task]["screen_sources"]), (0,))
    require(origin.keys() == a.keys(), "No cached exact reference stream for every original screen path")
    joint.validate_pairs(a, b, origin, None)
    a, b = normalized(a), normalized(b)
    target = direct.make_target(observations, k, norms=fold["norms"])
    ref, candidate = (verify_direct(target, samples, rows, k) for rows in (a,b))
    control = direct.predict_noimage(direct.learn_noimage(discover, k), [g[0] for g in target.groups])
    margins = fold["human_human_margins"]
    result = direct.compare(target, ref, candidate, control["matrix"], margins,
                            bank["readout_eligible"], direct.FOCAL[task], classes)
    uncertainty = direct.paired_source_intervals(target, samples, a, b, margins, direct.FOCAL[task])
    continuous = verify_joint_result(producer, target, a, b, result, control, margins) if producer else None
    return outcome | dict(status="scored_actual_choice_screen", original_images=len(samples),
                native_data_paths=len(b), continuous_diagnostics=continuous,
                stimulus_program_sha256=bank["stimulus_program_sha256"], actual_repeats_per_image=1,
                changed_native_choices=sum(any(a[i][field]!=b[i][field] for field in ("choice","tie","timeout")) for i in a),
                paired_source_uncertainty_95=uncertainty, measured_choice=result,
                qualifies_for_disjoint_R3=bool(result["screen_qualified"] and result["beats_no_image"]),
                eligible_for_bayesian_observation=True, native_fit_accepted=False)


def run(records, output):
    output = output.resolve()
    require(output.parent == (WORK/"pooled_human_fit_20261113_v48").resolve() and not output.exists(),
            "Use a fresh Goal47 comparison")
    panel_ref = dict(path=str(direct.OUT/"panel_01.json"),sha256=PANEL_SHA)
    checked(panel_ref)
    started, cpu = perf_counter(), process_time()
    sources = []
    jobs = {}
    expected_root = (WORK/"conv3_wang_joint_fit_20261113_01").resolve()
    require(len(records) == 3 and {p.name for p in records} == {"execution.json", "execution_k3.json", "execution_k4.json"},
            "Use the three originally registered execution journals")
    for path in records:
        path = path.resolve()
        require(path.parent == expected_root, "Wrong recorded wave")
        record_ref = bind(path)
        document = read(checked(record_ref))
        require(document["schema"] == "parallel_conv3_wang_joint_fit_v1"
                and document["status"] == "wave_reviewed", "Wait for the original controller to close its journal")
        sources.append(record_ref)
        for wave in document["waves"]:
            for row in wave["jobs"]:
                require(row["job"] not in jobs, "Do not duplicate a candidate")
                jobs[row["job"]] = row
    require(len(jobs) == 6, "Review the six originally registered joint pilots")
    with reserve(WORK/"cpu_fit_slots",timeout=30), threadpool_limits(limits=1):
        results = {key: score(row, panel_ref) for key, row in jobs.items()}
    return save_new(output, dict(schema=SCHEMA, status="verified_choice_only_screen", panel=panel_ref,
        source=bind(__file__), original_choice_scorer=bind(direct.__file__), records=sources, candidates=results,
        candidates_eligible_for_R3=[key for key,v in results.items() if v.get("qualifies_for_disjoint_R3")],
        verified_candidate_native_paths=sum(v.get("native_data_paths") or 0 for v in results.values()),
        planned_candidate_native_paths=630, published_files_rehashed=sum(v["preservation"]["files"] for v in results.values()),
        published_bytes_rehashed=sum(v["preservation"]["bytes"] for v in results.values()),
        primary="Actual categorical circuit outputs only; human-scaled JSD and accuracy MAE",
        confidence_time_used_for_selection=False, held_human_outcomes_read=False,
        completed_R3=False, accepted_human_fit=False, new_native_paths_by_this_tool=0,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-started, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.record, args.output)))
