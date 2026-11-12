"""Dispatch the sealed K4 t6 repeat pair once and preserve exact v1 output."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
from shutil import disk_usage
from time import sleep

from tools import kaggle_parallel_vision as kaggle
from tools.backup_vision_outputs import one as backup
from tools.kaggle_account_quota import query
from tools.protected_kinetic_api import bind, read
from tools.run_goal41_k3_focal_repeat import publish_manifest
from tools.upload_private_wang_bundles import upload, validate
from tools.verify_private_gpu_submission import pinned_runtime, verify


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work/kaggle_parallel_vision"
SCHEMA = "goal44_K4_t6_paired_repeat_preparation_v1"
RUN = r"goal44-k4-t6-paired-\d{8}t\d{6}z"
ACCOUNTS = {"ibrainbytes", "barekati77"}
PIN = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
PATHS_PER_JOB = 78
RESERVE = 900 * 2**20
TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bound(ref):
    path = Path(ref["path"]).resolve(strict=True)
    require(bind(path) == ref, "Registered preparation input changed")
    return path


def context(preparation, digest):
    folder = preparation.parent
    require(preparation.name == "preparation.json" and folder.parent == WORK
            and re.fullmatch(RUN, folder.name) and bind(preparation)["sha256"] == digest,
            "Exact registered paired preparation required")
    prep = read(preparation)
    require(prep["schema"] == SCHEMA and prep["status"] == "prepared_offline_not_submitted"
            and prep["run_id"] == folder.name and prep["held_outcomes_read"] is False,
            "Unexpected paired preparation")
    jobs_path = bound(prep["jobs_manifest"])
    proof = read(bound(prep["cold_source_preflight"]))
    require(proof["status"] == "verified_offline_before_submission"
            and proof["jobs_manifest"] == prep["jobs_manifest"]
            and proof["source"] == prep["source"]
            and prep["new_native_image_paths"] == proof["new_native_image_paths"]
                == proof["paired_ownTRAIN_paths"] == 2 * PATHS_PER_JOB
            and proof["exact_original_schedules"] is True
            and proof["exact_t6_candidate_replay_required"] is True
            and proof["source_target_rows_included"] is False,
            "Cold private-bundle verification or exact path count differs")
    registration = bound(prep["registration"])
    screen = read(bound(prep["cpu_screen"]))
    require(screen["schema"] == "goal44_K4_t6_group_protected_gate_result_v1"
            and screen["qualified_for_new_native_confirmation"] is True
            and screen["registration"] == bind(registration)
            and screen["outer_held_outcomes_read"] is False, "Qualified ownTRAIN gate required")
    bundle = bound(prep["source"])
    manifest = read(jobs_path)
    require(manifest["schema"] == "parallel_vision_jobs_v1" and manifest["run_id"] == folder.name
            and jobs_path.parent == ROOT / "dist/kaggle_parallel_vision" / folder.name
            and manifest["stage"].startswith("research_") and manifest["round_id"]
            and manifest["raw_human_upload"] is False, "Exact research and privacy scope required")
    jobs = manifest["jobs"]
    require(len(jobs) == 2 and {j["account"] for j in jobs} == ACCOUNTS
            and {j["native_plan"]["repeat"] for j in jobs} == {1, 2},
            "Expected one paired repeat on each registered account")
    require({p["job"]: (p["repeat"], p["paired_paths"], p["plan_sha256"]) for p in proof["jobs"]}
            == {j["job"]: (j["native_plan"]["repeat"], PATHS_PER_JOB, j["native_plan"]["plan_sha256"])
                for j in jobs}, "Cold plan identities differ")
    registry = read(WORK / "account_gpu_qualification.json")["accounts"]
    profiles = kaggle.registered_profiles()
    fingerprints = {}
    for job in jobs:
        bundle_path, capsule = validate(job)
        metadata, _, fingerprint = kaggle.prepare_job(job)
        account = registry[job["account"]]
        pin = pinned_runtime(job)
        require(job["account"] == job["profile"] in profiles
                and job["kernel_slug"].startswith(job["account"] + "/")
                and job["tasks"] == ["4class"] and job["new_native_image_paths"] == PATHS_PER_JOB
                and job["expected_version_number"] == 1 and job["human_data_uploaded"] is False
                and job["required_GPU_workers"] == 2 and bundle_path.resolve() == bundle
                and metadata["is_private"] is metadata["enable_gpu"] is True
                and metadata["machine_shape"] == "NvidiaTeslaT4"
                and metadata["docker_image"] == pin["requested_docker_image"] == PIN
                and metadata["docker_image_pinning_type"] == pin["docker_image_pinning_type"] == "original"
                and pin["required_nvcc_version"] == "12.8.93"
                and metadata["dataset_sources"] in ([capsule["ref"]], [capsule["ref"] + "/1"])
                and not metadata.get("kernel_sources") and not metadata.get("competition_sources")
                and account["status"] == "passed" and account["devices"] >= 2
                and account["profile"] == job["profile"],
                "Exact private two-device source, scope or qualification differs")
        fingerprints[job["job"]] = fingerprint
    path = folder / "deployment.json"
    state = read(path)
    require(Path(prep["state"]).resolve() == path and state["run_id"] == folder.name
            and set(state["jobs"]) == set(fingerprints)
            and all(state["jobs"][j["job"]]["ref"] == j["kernel_slug"] for j in jobs),
            "Paired deployment identity differs")
    return jobs_path, jobs, fingerprints, path


def save_state(path, state):
    state["updated_at"] = kaggle.now()
    kaggle.write_json(path, state)


def exact(job, saved, fingerprint):
    return (type(saved.get("version_number")) is int and saved["version_number"] == 1
            and saved.get("ref") == job["kernel_slug"]
            and saved.get("source_fingerprint") == fingerprint)


def launch(jobs_path, jobs, fingerprints, path, state, stamp):
    folder = path.parent
    source_root = folder / "source_publication"
    require(not source_root.exists() and not (folder / "submission_intents").exists()
            and not any(row.get("version_number") for row in state["jobs"].values()),
            "An earlier dispatch requires exact reconciliation")
    require(disk_usage(folder).free >= RESERVE, "Insufficient space to preserve all published artifacts")

    def account_preflight(job):
        quota = query(job["account"], job["profile"])
        require(quota["status"] == "available" and quota["remaining_hours"] is not None
                and quota["remaining_hours"] > 0., "Actual positive GPU quota required")
        with kaggle.account_client(job) as client:
            require(kaggle.get_existing(client, job) is None, "Exact remote notebook already exists")
        return quota

    with ThreadPoolExecutor(max_workers=2) as pool:
        quotas = dict(zip((j["job"] for j in jobs), pool.map(account_preflight, jobs), strict=True))
    portal = publish_manifest(jobs_path, folder)
    source_root.mkdir()
    preflights = folder / "dispatch_preflights"
    preflights.mkdir()
    state.update(jobs_manifest=str(jobs_path),
                 parallelism=dict(local_workers=2, jobs=2, accounts=2, scope="Paired private K4 repeats"))
    for job in jobs:
        name = job["job"]
        state["jobs"][name].update(quota_at_dispatch=quotas[name], local_phase="publishing_private_source")
    save_state(path, state)
    stamp("parallel_dispatch", portal_manifest=portal, planned_paths=2 * PATHS_PER_JOB)

    def one(job):
        name = job["job"]
        result = {}
        stage = "private_source"
        try:
            receipt = upload(job, source_root / (name + ".json"))
            require(receipt["status"] == "ready_private_v1" and receipt["is_private"] is True,
                    "Exact private capsule unavailable")
            stage = "remote_preflight"
            preflight = kaggle.preflight_one(job, {}, path)
            require(preflight["ok"] is True and preflight["gpu_hours_remaining"] > 0
                    and len(preflight["datasets"]) == 1
                    and all(x["is_private"] for x in preflight["datasets"].values()),
                    "Exact private source and GPU quota required at submission")
            kaggle.write_json(preflights / (name + ".json"), preflight)
            result["preflight"] = preflight
            stage = "kernel_submit"
            submitted = kaggle.submit_one(job, {}, path)
            require(exact(job, submitted, fingerprints[name]), "Unexpected submitted version or source")
            result.update(submitted, local_phase="submitted_exact_v1")
        except Exception as exc:
            result.update(local_phase="reconcile_" + stage, last_error={"action": stage, **kaggle.error_info(exc)})
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(one, job): job for job in jobs}
        for future in as_completed(pending):
            job = pending[future]
            name = job["job"]
            result = future.result()
            state["jobs"][name].update(result)
            save_state(path, state)
            print(json.dumps(dict(job=name, status=result.get("status"), version=result.get("version_number"),
                                  local_phase=result["local_phase"])), flush=True)


def reconcile(job, fingerprint, folder):
    name = job["job"]
    intent = folder / "submission_intents" / (name + ".json")
    preflight = folder / "dispatch_preflights" / (name + ".json")
    if not intent.exists() or not preflight.exists():
        return {}
    saved = read(preflight)
    require(saved["ok"] is True and saved["account"] == job["account"] and saved["job"] == name,
            "Prior remote preflight identity differs")
    with kaggle.account_client(job) as client:
        existing = kaggle.get_existing(client, job)
        if existing is None:
            return {}
        recovered = kaggle.adopt_existing(client, job, existing, fingerprint)
    require(recovered and exact(job, recovered, fingerprint), "Ambiguous notebook could not be reconciled to v1")
    return dict(**recovered, preflight=saved, local_phase="reconciled_exact_v1")


def poll(job, saved, folder):
    inventory = backup(job, saved, folder)
    require(inventory["version_number"] == 1 and inventory["ref"] == job["kernel_slug"],
            "Backup belongs to a different version")
    return {k: inventory.get(k) for k in ("status", "session_status", "checked_at", "listing_stale",
             "backup_complete", "currently_published_files", "available_files", "downloaded_files", "downloaded_bytes",
             "log_backup", "live_log_backup", "another_backup_in_progress", "error")}


def monitor(jobs_path, jobs, fingerprints, path, state, stamp):
    folder = path.parent
    official = folder / "server_submission_validation_01.json"
    done = {}
    empty = {}
    last = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            for job in jobs:
                name = job["job"]
                row = state["jobs"][name]
                if not row.get("version_number"):
                    try:
                        row.update(reconcile(job, fingerprints[name], folder))
                    except Exception as exc:
                        row["reconcile_error"] = kaggle.error_info(exc)
                if row.get("version_number"):
                    require(exact(job, row, fingerprints[name]), "Monitor requires the exact submitted version")
            save_state(path, state)
            active = [j for j in jobs if state["jobs"][j["job"]].get("version_number") == 1]
            if not active:
                stamp("submission_requires_reconciliation", submitted=0)
                return 1

            proof_error = None
            if len(active) == len(jobs):
                try:
                    if not official.exists():
                        verify(jobs_path, path, official)
                    proof = read(official)
                    require(proof["status"] == "verified"
                            and proof["jobs_manifest_sha256"] == bind(jobs_path)["sha256"]
                            and {r["ref"]: r["source_fingerprint"] for r in proof["jobs"]}
                                == {j["kernel_slug"]: fingerprints[j["job"]] for j in active}
                            and all(r["version"] == 1 and r["is_private"] is True and r["enable_gpu"] is True
                                    and r["requested_docker_image"] == PIN
                                    and r["required_nvcc_version"] == "12.8.93" for r in proof["jobs"]),
                            "Official pinned server metadata differs")
                except Exception as exc:
                    proof_error = kaggle.error_info(exc)

            pending = {pool.submit(poll, j, dict(state["jobs"][j["job"]]), folder): j for j in active
                       if j["job"] not in done}
            for future in as_completed(pending):
                job = pending[future]
                name = job["job"]
                row = state["jobs"][name]
                try:
                    inv = future.result()
                    row["artifact_backup"] = inv
                    fresh = inv["listing_stale"] is False and not inv["another_backup_in_progress"]
                    if fresh and inv["session_status"] not in (None, "UNKNOWN"):
                        row.update(status=inv["session_status"], checked_at=inv["checked_at"])
                    terminal = fresh and inv["session_status"] in TERMINAL
                    no_outputs = (terminal and inv["currently_published_files"] == 0
                                  and inv["downloaded_files"] == inv["available_files"]
                                  and inv["session_status"] != "COMPLETE")
                    empty[name] = empty.get(name, 0) + 1 if no_outputs else 0
                    cancelled_backed = (inv["session_status"] == "CANCELLED" and inv["status"] == "backed_up"
                                        and inv["currently_published_files"] == inv["available_files"]
                                            == inv["downloaded_files"] > 0)
                    if terminal and (inv["backup_complete"] or cancelled_backed or empty[name] >= 2):
                        done[name] = bind(folder / "artifact_inventory" / (name + ".json"))
                except Exception as exc:
                    row["observation_error"] = kaggle.error_info(exc)
                save_state(path, state)

            summary = {j["account"]: dict(ref=j["kernel_slug"], version=state["jobs"][j["job"]].get("version_number"),
                       status=state["jobs"][j["job"]].get("status"),
                       downloaded=state["jobs"][j["job"]].get("artifact_backup", {}).get("downloaded_files"))
                       for j in jobs}
            if summary != last:
                print(json.dumps(summary), flush=True)
                last = summary
            stamp("exact_version_monitoring", submitted=len(active), accounts=summary,
                  preserved_inventories=done, official_proof_error=proof_error)
            if len(done) == len(active):
                terminal = folder / "terminal_deployment_01.json"
                if len(active) == len(jobs):
                    if not terminal.exists():
                        with terminal.open("xb") as stream:
                            stream.write(path.read_bytes())
                    recorded = read(terminal)
                    require(recorded["run_id"] == state["run_id"]
                            and all(exact(j, recorded["jobs"][j["job"]], fingerprints[j["job"]])
                                    and recorded["jobs"][j["job"]]["status"] == state["jobs"][j["job"]]["status"]
                                    for j in active), "Frozen terminal deployment differs")
                stamp("preserved_terminal" if len(active) == len(jobs) else "partial_requires_reconciliation",
                      submitted=len(active), accounts=summary, preserved_inventories=done,
                      terminal_deployment=bind(terminal) if terminal.exists() else None,
                      official_proof_error=proof_error)
                return int(len(active) != len(jobs) or proof_error is not None
                           or any(state["jobs"][j["job"]]["status"] != "COMPLETE" for j in active))
            sleep(30)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--action", choices=("check", "submit-monitor", "monitor"), required=True)
    args = parser.parse_args()
    jobs_path, jobs, fingerprints, path = context(args.preparation.resolve(strict=True), args.sha256)
    if args.action == "check":
        print(json.dumps(dict(status="ready_offline", planned_paths=2 * PATHS_PER_JOB,
                              refs=[j["kernel_slug"] for j in jobs], fingerprints=fingerprints)))
        return 0
    controller = path.parent / "paired_repeat_controller.json"

    def stamp(phase, **fields):
        kaggle.write_json(controller, dict(phase=phase, pid=os.getpid(), run_id=path.parent.name,
                                          updated_at=kaggle.now(), **fields))

    with kaggle.state_lock(controller), kaggle.state_lock(path):
        state = read(path)
        if args.action == "submit-monitor":
            try:
                launch(jobs_path, jobs, fingerprints, path, state, stamp)
            except Exception as exc:
                stamp("dispatch_requires_reconciliation", error=kaggle.error_info(exc))
                raise
        return monitor(jobs_path, jobs, fingerprints, path, state, stamp)


if __name__ == "__main__":
    raise SystemExit(main())

