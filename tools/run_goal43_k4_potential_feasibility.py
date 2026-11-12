"""Submit and preserve the one frozen source_0 K4 potential extraction."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from tools import backup_vision_outputs as backup
from tools import kaggle_parallel_vision as api
from tools import verify_private_gpu_submission as official
from tools.finalize_input_reliability import TERMINAL, inventories_ready
from tools.protected_kinetic_api import bind, read


RUN = "goal43-k4-potential-source0-20261112t072308z"
PREP_SHA = "4dbd63fe7fbf5928fe65f0efe5bf0634428c34577d64cc58c9638e8b006f6181"
ROOT = Path(__file__).resolve().parents[1]
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
FRESH_WATCHDOG_SECONDS = 5400


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(ref):
    path = Path(ref["path"]).resolve()
    require(bind(path)["sha256"] == ref["sha256"], "Prepared byte hash changed: " + path.name)
    return path


def save_new(path, document):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, allow_nan=False, indent=2)
        stream.write("\n")
    return bind(path)


def run(preparation, state, science):
    cold = bind(preparation)
    require(cold["sha256"] == PREP_SHA, "Registered cold package differs")
    prep = read(checked(cold))
    jobs = checked(prep["jobs"])
    manifest = read(jobs)
    job, = manifest["jobs"]
    state = state.resolve()
    root = state.parent
    require(manifest["run_id"] == prep["run_id"] == root.name == RUN
            and state == Path(prep["deployment"]["path"]).resolve()
            and prep["mode"] == "source0" and prep["gpu_submitted"] is False,
            "Only the fixed prospective full source_0 package is authorized")
    prepared, _, fingerprint = api.prepare_job(job)
    require(prepared == read(checked(prep["metadata"])) and fingerprint == prep["source_fingerprint"]
            and job["account"] == "yasharrshahir" and job["profile"] == "personal"
            and prepared["is_private"] and not prepared["enable_internet"]
            and prepared["docker_image"] == DOCKER, "Exact cold notebook binding changed")
    lock = read(checked(prep["full_fixture_references"]["registration"]))
    input_weights = checked(lock["cases"]["4class"]["checkpoint"]).parent
    checked(lock["cases"]["4class"]["metadata"])
    mirror = ROOT.parent / "Multichoice_model" / "dist/kaggle_parallel_vision" / RUN / "jobs_manifest.json"
    record = root / "potential_controller.json"
    began = time.monotonic()
    value = dict(schema="goal43_K4_potential_exact_controller_v1", pid=os.getpid(), preparation=cold,
                 jobs=prep["jobs"], state=str(state), source=bind(__file__), status="starting",
                 human_outcomes_opened=False, held_outcomes_opened=False)

    def save(**changes):
        value.update(changes, updated_at=api.now(), wall_seconds=time.monotonic()-began)
        api.write_json(record, value)
        print(json.dumps({key: value[key] for key in ("status", "updated_at", "pid")}), flush=True)

    with api.state_lock(record):
        require(not record.exists() and not (root / "submission_intents").exists(), "Preserve prior submission intent")
        require(bind(state) == prep["deployment"], "Deployment must match the unsubmitted registered state")
        save()
        try:
            verify_command = [str(science.resolve()), "-B", "-X", "utf8", "-m",
                              "tools.review_goal43_k4_potential_feasibility", "--preparation",
                              str(preparation.resolve()), "--sha256", PREP_SHA]
            subprocess.run(verify_command, cwd=ROOT, check=True, timeout=60)
            require(not mirror.exists(), "A portal manifest for this immutable run already exists")
            mirror.parent.mkdir(parents=True, exist_ok=True)
            with mirror.open("xb") as stream:
                stream.write(jobs.read_bytes())
            portal_ref = bind(mirror)
            require(portal_ref["sha256"] == prep["jobs"]["sha256"], "Portal manifest is not byte-exact")
            with api.state_lock(state):
                deployment = read(state)
                saved = deployment["jobs"][job["job"]]
                saved["preflight"] = api.preflight_one(job, saved, state)
                require(saved["preflight"]["ok"] and saved["preflight"]["gpu_hours_remaining"] >= .25,
                        "Official quota does not cover the prepared extraction watchdog")
                with api.account_client(job, timeout=(10, 20)) as client:
                    require(api.get_existing(client, job) is None, "Ref already exists; reconcile without submitting")
                api.write_json(state, deployment)
                save(status="submitting_exact_once", portal_manifest=portal_ref)
                submitted = api.submit_one(job, saved, state)
                require(submitted["version_number"] == 1 and submitted["ref"] == job["kernel_slug"],
                        "Exact v1 submission could not be confirmed")
                saved.update(submitted)
                deployment["updated_at"] = api.now()
                api.write_json(state, deployment)
            save(status="monitoring", ref=saved["ref"], exact_version=1, exact_status=saved["status"])
            proof = root / "server_submission_validation_01.json"
            last_backup = -float("inf")
            last_official_check = -float("inf")
            verified = False
            while time.monotonic()-began < FRESH_WATCHDOG_SECONDS:
                if not verified and time.monotonic()-last_official_check >= 30:
                    last_official_check = time.monotonic()
                    try:
                        if not proof.exists():
                            official.verify(jobs, state, proof)
                        with api.account_client(job, timeout=(10, 20)) as client:
                            existing = api.get_existing(client, job)
                            require(existing is not None and existing.metadata.docker_image == prepared["docker_image"],
                                    "Official Docker image differs")
                        docker = save_new(root / "server_docker_pin_validation_01.json", dict(
                            status="verified_official_docker_and_source", ref=saved["ref"], version=1,
                            docker_image=prepared["docker_image"], source_fingerprint=fingerprint, checked_at=api.now()))
                        verified = True
                        save(status="monitoring", official_validation=bind(proof), docker_validation=docker)
                    except Exception as error:
                        save(status="official_proof_pending", official_error=api.error_info(error))
                with api.state_lock(state):
                    deployment = read(state)
                    saved = deployment["jobs"][job["job"]]
                    require(saved["version_number"] == 1 and saved["ref"] == job["kernel_slug"], "Exact version changed")
                    try:
                        saved.update(api.status_one(job, saved, state))
                    except Exception as error:
                        save(status="status_unavailable", transient_error=api.error_info(error))
                    deployment["updated_at"] = api.now()
                    api.write_json(state, deployment)
                status = saved["status"]
                save(status="preserving" if status in TERMINAL else "monitoring", exact_status=status)
                if time.monotonic()-last_backup >= (30 if status in TERMINAL else 150):
                    try:
                        result = backup.one(job, saved, root, input_weights_root=input_weights)
                    except Exception as error:
                        result = {"backup_error": api.error_info(error)}
                    last_backup = time.monotonic()
                    save(status="preserving" if status in TERMINAL else "monitoring",
                         artifacts={key: result.get(key) for key in
                                    ("available_files", "downloaded_files", "downloaded_bytes", "backup_complete",
                                     "backup_error")})
                if status in TERMINAL and inventories_ready([job], root):
                    save_new(root / "terminal_deployment_01.json", deployment)
                    if status != "COMPLETE":
                        save(status="terminal_failure_preserved")
                        return 2
                    if not verified:
                        save(status="terminal_artifacts_preserved_official_proof_pending")
                        return 2
                    subprocess.run([*verify_command, "--terminal", str(root / "terminal_deployment_01.json")],
                                   cwd=ROOT, check=True, timeout=120)
                    save(status="verified_target_free_bank", independent_review=bind(root / "independent_terminal_review_01.json"))
                    return 0
                time.sleep(20)
            save(status="monitor_watchdog", note="Existing exact remote job untouched")
            return 2
        except Exception as error:
            save(status="needs_review", error=api.error_info(error))
            return 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--science-python", required=True, type=Path)
    args = parser.parse_args()
    raise SystemExit(run(args.preparation, args.state, args.science_python))
