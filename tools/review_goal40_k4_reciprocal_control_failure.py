"""Verify preserved K4 reciprocal control failures without scoring human outcomes."""
from argparse import ArgumentParser
from pathlib import Path

from tools import score_goal40_k4_reciprocal_nmda as pilot
import numpy as np

from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read


ARMS = (("zero", 0.), ("reciprocal", pilot.FRACTION))
SCHEMA = "goal40_k4_reciprocal_preferred_failure_review_v1"


def verify_fixture(inventory, prefix, source_prefix, fixture):
    cpu_prefix = source_prefix + "validation_evidence/goal40_reciprocal_nmda/"
    cpu_path = inventory.get(cpu_prefix + "report.json")
    cpu = read(cpu_path)
    registration = inventory.get(cpu_prefix + "registration.json")
    cfg = pilot.WangConfig(**read(registration)["fixture_config"])
    report_path = inventory.get(prefix + "/report.json")
    report = read(report_path)
    pilot.require(bind(cpu_path)["sha256"] == fixture["sha256"]
                  and bind(registration)["sha256"] == pilot.CPU_REGISTRATION_SHA256
                  and report["schema"] == pilot.CUDA_SCHEMA and report["passed"]
                  and report["CPU_reference_sha256"] == fixture["sha256"]
                  and report["CPU_registration_sha256"] == pilot.CPU_REGISTRATION_SHA256
                  and report["native_image_paths"] == 0 and report["config"] == cfg.to_dict()
                  and set(report["cases"]) == set(pilot.CASES), "Exact completed CUDA fixtures required")
    for name, fractions in pilot.CASES.items():
        case = report["cases"][name]
        reference = inventory.get(cpu_prefix + name + ".npz")
        actual = inventory.get(prefix + "/" + name + ".npz")
        pilot.require(bind(reference)["sha256"] == cpu["files"][name]["sha256"]
                      and bind(actual)["sha256"] == case["output_sha256"]
                      and case["fractions"] == list(fractions), "Fixture arrays or fractions changed")
        replay = pilot.compare_snapshots(pilot.arrays(reference), pilot.arrays(actual), dt_ms=cfg.dt_ms)
        pilot.require(replay["passed"] and all(case[key] == value for key, value in replay.items()),
                      "CUDA fixture replay differs")
        argument = prefix + "/" + name + "_arguments.json"
        receipt = pilot.fraction_receipt(inventory, argument, None, cfg, fractions)
        pilot.verify_receipt_hash(inventory, argument, receipt, case["runtime_argument_receipt"])
    return bind(report_path)


def verify_controls(inventory, prefix, policy):
    path = inventory.get(prefix + "/report.json")
    report = read(path)
    schedules, labels = pilot.control_schedules(pilot.CFG)
    pilot.require(report["schema"] == pilot.CONTROL_SCHEMA and report["config"] == pilot.CFG.to_dict()
                  and report["decision_readout_policy"] == policy and report["native_image_paths"] == 0
                  and report["same_physical_seed_and_slots"] and not report["used_for_parameter_selection"]
                  and report["rotating_preferred_slot_labels"] == labels.tolist()
                  and set(report["cases"]) == {f"{arm}_{kind}" for arm, _ in ARMS for kind in schedules},
                  "Exact finished nominal controls required")
    items = [dict(control="equal") if label < 0 else dict(control="preferred", preferred=int(label))
             for label in labels]
    results = {}
    for arm, fraction in ARMS:
        for kind, schedule in schedules.items():
            name = arm + "_" + kind
            saved = report["cases"][name]
            activity = inventory.get(prefix + "/" + name + ".npz")
            argument = prefix + "/" + name + "_arguments.json"
            receipt = pilot.fraction_receipt(inventory, argument, schedule.rates_hz, pilot.CFG, fraction)
            pilot.verify_receipt_hash(inventory, argument, receipt, saved["runtime_argument_receipt"])
            pilot.require(bind(activity)["sha256"] == saved["output_sha256"]
                          and saved["stimulus_schedule_sha256"] == schedule.sha256
                          and saved["fraction"] == fraction and saved["control"] == kind,
                          "Matched control artifact or stimulation changed")
            raw = pilot.arrays(activity)
            decision = pilot.policy_values(raw, policy)
            pilot.require(all(np.array_equal(raw["decision_" + key], values, equal_nan=True)
                              for key, values in decision.items()), "Saved readout differs from raw counts")
            crossings = int(np.count_nonzero(~decision["timeout"]))
            result = dict(activity=bind(activity), fraction=fraction, crossings=crossings,
                          ties=int(np.count_nonzero(decision["tie"])),
                          timeouts=int(np.count_nonzero(decision["timeout"])),
                          choices=decision["choice"].tolist())
            if kind == "background":
                result["passed"] = crossings <= 1
                pilot.require(crossings == saved["background_crossings"], "Blank control count differs")
            else:
                preferred = pilot.preferred_response(items, decision["choice"], 4)
                pilot.require(preferred == saved["preferred"], "Preferred-drive gate differs from raw counts")
                rates = pilot.causal_rates(raw["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50.)
                mask = (raw["time_ms"] >= 50.) & (raw["time_ms"] < 1050.)
                focal = np.flatnonzero(labels >= 2)
                result.update(passed=preferred["eligible"], preferred=preferred,
                              focal_control_slots=focal.tolist(),
                              focal_preferred_pool_peak_hz=[
                                  float(rates[i, labels[i], mask].max()) for i in focal])
            pilot.require(result["passed"] is saved["passed"], "Worker gate verdict differs")
            results[name] = result
    passed = all(row["passed"] for row in results.values())
    pilot.require(report["passed"] is passed
                  and report["status"] == ("verified_preferred_controls" if passed else "failed_preferred_controls"),
                  "Physical controls did not replay their original verdict")
    return dict(report=bind(path), passed=passed, cases=results)


def run(preparation, digest, terminal, official_path, output):
    prep_ref, prep, _, _ = pilot.load_preparation(preparation, digest)
    manifest = pilot.read_ref(prep["jobs_manifest"])
    state, official = read(terminal), read(official_path)
    pilot.require(state["run_id"] == manifest["run_id"] == prep["run_id"] and official["status"] == "verified"
                  and official["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"],
                  "Exact official pilot versions required")
    fixture = pilot.read_ref(prep["registration"])["engineering_fixture"]
    work = preparation.parent
    results = []
    for job in manifest["jobs"]:
        saved = state["jobs"][job["job"]]
        server, = (row for row in official["jobs"] if row["ref"] == job["kernel_slug"] and row["version"] == 1)
        pilot.require(saved["status"] == "ERROR" and saved["ref"] == job["kernel_slug"]
                      and saved["version_number"] == 1 and server["is_private"], "Expected exact terminal failed pilot")
        inv = pilot.WindowsArtifactInventory(work / "artifact_inventory" / (job["job"] + ".json"), job, saved, work)
        pilot.require(inv.value["backup_complete"] and not inv.unavailable, "Complete published backup required")
        source_prefix = pilot.source_files(inv, job)
        native = inv.json("human_outputs/report.json")
        pilot.require(native["status"] == "failed"
                      and not any(row["phase"] == pilot.PHASE for row in native["result"]["batches"]),
                      "Scientific image execution needs a separate review")
        verified_devices, control_reports = {}, {}
        for device, prefix in ((0, "human_outputs/gpu_validation"),
                               (1, "human_outputs/parallel_workers/gpu1/gpu_validation")):
            verified_devices[str(device)] = verify_fixture(inv, prefix, source_prefix, fixture)
            controls_path = prefix + "/preferred_controls"
            if controls_path + "/report.json" in inv.verified:
                local = inv.json(controls_path + "/report.json")
                if local["status"] in ("verified_preferred_controls", "failed_preferred_controls"):
                    control_reports[str(device)] = verify_controls(inv, controls_path, job["decision_readout"])
        pilot.require(any(not record["passed"] for record in control_reports.values()),
                      "No verified failing control for this notebook")
        results.append(dict(ref=job["kernel_slug"], version=1, inventory=bind(inv.path),
                            published_files=len(inv.verified), CUDA_fixtures=verified_devices, controls=control_reports,
                            job_report=bind(inv.get("human_outputs/report.json")),
                            elapsed_worker_seconds=native["wall_seconds"]))
    return save_new(output, dict(schema=SCHEMA, status="verified_native_control_rejection",
        preparation=prep_ref, terminal=bind(terminal), official=bind(official_path), source=bind(__file__),
        jobs=results, published_files=sum(row["published_files"] for row in results),
        scientific_paths=0, held_outcomes_read=False, new_human_fits=0,
        repeat_controls_not_independent_samples=True, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("preparation", "terminal", "official", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(run(args.preparation.resolve(strict=True), args.sha256, args.terminal, args.official, args.output))
