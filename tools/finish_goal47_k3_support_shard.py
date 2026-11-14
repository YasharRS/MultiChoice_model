"""Dispatch and preserve only the original missing K3 S1 extraction fixture."""

from argparse import ArgumentParser, Namespace
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
from shutil import disk_usage
from time import sleep

from tools import backup_vision_outputs as backup
from tools import kaggle_parallel_vision as api
from tools import monitor_goal47_k3_support_shard as prior
from tools.protected_kinetic_api import bind, read
from tools.verify_private_gpu_submission import verify


RUN = prior.RUN
PLAN = RUN / "k3_missing_shard_dispatch_01.json"
SOURCE = RUN / "jobs_k3_01.json"
ALTERNATE = RUN / "jobs_k3_capacity_alternate_01.json"
JOBS = RUN / "jobs_k3_missing_shard_01.json"
STATE = RUN / "deployment_k3_missing_shard_01.json"
OFFICIAL = RUN / "k3_missing_shard_official_01.json"
CONTROLLER = RUN / "k3_missing_shard_observation_01.json"
COMBINED = RUN / "jobs_k3_completed_01.json"
TERMINAL = RUN / "k3_both_shards_terminal_01.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fresh(path, value):
    require(not path.exists(), f"Preserve existing record: {path.name}")
    api.write_json(path, value)


def prepare():
    old = read(SOURCE)
    original = old["jobs"][0]
    alternate, = read(ALTERNATE)["jobs"]
    completed = read(prior.CONTROLLER)
    missing = read(RUN / "k3_shard2_preservation_review_01.json")
    require(completed["stage"] == "terminal_preserved" and completed["exact_status"] == "COMPLETE"
            and bind(prior.TERMINAL) == completed["terminal"] == missing["terminal"]
            and missing["images"] == 45 and missing["planned_images"] == 90
            and disk_usage(RUN).free >= 544 * 2**20, "Verified completed shard and storage are required")
    fixture = read(original["registered_fixture"]["path"])
    require(original["registered_fixture"] == alternate["registered_fixture"]
            and bind(original["registered_fixture"]["path"]) == original["registered_fixture"]
            and sorted(row["index"] for row in fixture["rows"]) == missing["remaining_indices"],
            "Require exactly the original missing images")
    absence = {}
    for job in original, alternate:
        with api.account_client(job, timeout=(10, 25)) as client:
            require(api.get_existing(client, job) is None, "A prior version exists. Reconcile before dispatch.")
        absence[job["kernel_slug"]] = api.now()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")
    slug = "vision-g47support-3c-s1-finish-" + stamp
    ref = "yshahir/" + slug
    metadata, text, _ = api.prepare_job(original)
    notebook = json.loads(text)
    code_cell, = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    code = code_cell["source"]
    require(code.count(repr(original["kernel_slug"])) == 1, "Expected one worker identity literal")
    candidate = code.replace(repr(original["kernel_slug"]), repr(ref), 1)
    require(candidate.replace(repr(ref), repr(original["kernel_slug"]), 1) == code, "Notebook body changed")
    ast.parse(candidate)
    code_cell["source"] = candidate
    directory = Path(original["directory"]).parent / "vision-g47support-3c-s1-finish"
    directory.mkdir()
    notebook_path = directory / metadata["code_file"]
    fresh(notebook_path, notebook)
    fresh(directory / "kernel-metadata.json", metadata | {"id": ref, "title": slug})
    job = original | dict(job="vision-g47support-3c-s1-finish", account="yshahir", profile="yshahir",
                          directory=str(directory), kernel_slug=ref, notebook_sha256=bind(notebook_path)["sha256"])
    job["planned_source_fingerprint"] = api.prepare_job(job)[2]
    fresh(JOBS, old | {"jobs": [job]})
    fresh(PLAN, dict(status="registered_after_exact_terminal_on_account", job=job["job"], ref=ref,
                     original=bind(SOURCE), alternate=bind(ALTERNATE), prepared=bind(JOBS),
                     completed=completed["terminal"], coverage=bind(RUN / "k3_shard2_preservation_review_01.json"),
                     exact_absence=absence, changed_worker_literal="remote ref only", raw_human_data_uploaded=False,
                     recorded_at=api.now()))
    return job


def dispatch():
    require(not any(path.exists() for path in (PLAN, JOBS, STATE, CONTROLLER, TERMINAL)), "Dispatch already prepared")
    job = prepare()
    for action in "preflight", "submit":
        with api.state_lock(STATE):
            code = api.execute(Namespace(jobs=JOBS, state=STATE, action=action))
        if code:
            entry = read(STATE)["jobs"][job["job"]]
            fresh(CONTROLLER, dict(stage="dispatch_rejected_or_needs_reconciliation", preparation=bind(PLAN),
                                   error=entry["last_error"], updated_at=api.now()))
            return code
    return 0


def observe():
    job, = read(JOBS)["jobs"]
    plan = read(PLAN)
    require(bind(JOBS) == plan["prepared"] and plan["ref"] == job["kernel_slug"]
            and bind(prior.TERMINAL) == plan["completed"], "Registered dispatch changed")
    with api.state_lock(CONTROLLER):
        if TERMINAL.exists():
            return 0
        saved = read(STATE)["jobs"][job["job"]]
        require(saved.get("version_number") == 1 and saved["ref"] == job["kernel_slug"],
                "An exact accepted version is required")
        while True:
            try:
                if not OFFICIAL.exists():
                    verify(JOBS, STATE, OFFICIAL)
                saved.update(api.status_one(job, saved, STATE))
                stage = dict(preparation=bind(PLAN), exact_status=saved["status"], updated_at=api.now())
                with api.state_lock(STATE):
                    state = read(STATE)
                    state["jobs"][job["job"]] = saved
                    api.write_json(STATE, state)
                if saved["status"] in api.TERMINAL:
                    report = backup.one(job, saved, RUN, input_weights_root=prior.WEIGHTS)
                    if not report.get("listing_stale") and (report.get("backup_complete") or
                            (saved["status"] != "COMPLETE" and report.get("log_backup")
                             and not report.get("currently_published_files"))):
                        stage.update(stage="terminal_preserved", inventory=bind(report["inventory_path"]))
                        if saved["status"] == "COMPLETE":
                            saved.update(backup_complete=True, official_submission=read(OFFICIAL)["jobs"][0])
                            existing, = read(prior.MANIFEST)["jobs"]
                            first = read(prior.TERMINAL)
                            if not COMBINED.exists():
                                fresh(COMBINED, read(JOBS) | {"jobs": [job, existing]})
                            require(read(COMBINED)["jobs"] == [job, existing], "Combined manifest changed")
                            fresh(TERMINAL, first | dict(jobs_manifest=str(COMBINED),
                                  jobs={job["job"]: saved, existing["job"]: first["jobs"][existing["job"]]},
                                  updated_at=api.now()))
                            stage["terminal"] = bind(TERMINAL)
                        api.write_json(CONTROLLER, stage)
                        print(json.dumps(stage), flush=True)
                        return 0 if saved["status"] == "COMPLETE" else 2
                    stage["stage"] = "terminal_backup_pending"
                else:
                    stage["stage"] = "observing_exact_version"
                api.write_json(CONTROLLER, stage)
                print(json.dumps(stage), flush=True)
            except Exception as error:
                api.write_json(CONTROLLER, dict(stage="observation_retry_pending", updated_at=api.now(),
                                               error=api.error_info(error)))
                print(json.dumps(api.error_info(error)), flush=True)
            sleep(45)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dispatch", "observe"))
    args = parser.parse_args()
    if args.action == "dispatch":
        with api.state_lock(PLAN):
            result = dispatch()
    else:
        result = observe()
    raise SystemExit(result)
