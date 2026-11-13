"""Run and preserve the exact private Conv3 spatial notebooks."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import sleep

from tools import kaggle_parallel_vision as api
from tools import private_artifact_archive as private
from tools.backup_vision_outputs import one as backup
from tools.protected_kinetic_api import bind, read


TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}


def checked(ref):
    path = Path(ref["path"]).resolve(strict=True)
    if bind(path) != ref:
        raise ValueError("Bound input changed: " + path.name)
    return path


def official(job):
    with api.account_client(job) as client:
        saved = api.get_existing(client, job)
    if saved is None:
        raise RuntimeError("The submitted notebook is not visible yet")
    metadata, _, expected = api.prepare_job(job)
    actual = saved.metadata
    if not (actual.current_version_number == 1 and actual.is_private and actual.enable_gpu
            and actual.machine_shape == metadata["machine_shape"] and actual.docker_image == metadata["docker_image"]
            and api.notebook_fingerprint(saved.blob.source) == expected == job["planned_source_fingerprint"]):
        raise ValueError("Official version, privacy, hardware request, runtime image or source differs")
    return dict(ref=job["kernel_slug"], version=1, private=True, source_fingerprint=expected,
                docker=actual.docker_image, machine_shape=actual.machine_shape, checked_at=api.now())


def prepare_portable(job, root):
    portable = job.get("portable_input")
    if not portable:
        return None
    plan = checked(portable["plan"])
    publication = root / "private_input_publication.json"
    verification = root / "private_input_verified.json"
    if not verification.exists():
        private.upload(plan, publication)
        for attempt in range(18):
            try:
                private.verify(plan, verification)
                break
            except Exception as error:
                if attempt == 17 or api.http_code(error) not in (403, 404):
                    raise
                sleep(5)
    proof = read(verification)
    if not (proof.get("all_files_verified") is True and proof.get("plan") == portable["plan"]
            and proof.get("remote", {}).get("dataset") == portable["ref"] and proof["remote"]["is_private"] is True):
        raise ValueError("Portable input failed exact private readback")
    return bind(verification)


def run(jobs_path, state_path, mode, selected):
    cold = read(state_path.parent / "cold_preflight.json")
    manifest = read(checked(cold["jobs"]))
    state = read(state_path)
    if (Path(cold["jobs"]["path"]) != jobs_path or manifest["run_id"] != state["run_id"]
            or {job["job"] for job in manifest["jobs"]} != set(state["jobs"])):
        raise ValueError("Use the original prepared notebook and matching deployment")
    # Fully initialize the SDK before concurrent account work. Its generated API
    # modules import one another and can deadlock on the first threaded import.
    import kagglesdk
    from kagglesdk.blobs.types import blob_api_service
    from kagglesdk.datasets.types import dataset_api_service
    from kagglesdk.kernels.types import kernels_api_service
    from kagglesdk.security.types import oauth_service

    jobs = [job for job in manifest["jobs"] if not selected or job["job"] in selected]
    if selected and len(jobs) != len(set(selected)):
        raise ValueError("Unknown shard")
    root = state_path.parent
    with api.state_lock(state_path):
        state = read(state_path)

        def stamp(job, values):
            state["jobs"][job["job"]].update(values)
            state["updated_at"] = api.now()
            api.write_json(state_path, state)
            row = state["jobs"][job["job"]]
            print(json.dumps(dict(job=job["job"], ref=row["ref"], version=row.get("version_number"),
                                  status=row["status"], error=row.get("error"),
                                  backed_up=row.get("backup_complete"))), flush=True)

        def submit(job):
            row = dict(state["jobs"][job["job"]])
            intent = root / "submission_intents" / (job["job"] + ".json")
            if row.get("version_number") == 1:
                return job, {}
            try:
                portable = prepare_portable(job, root)
                preflight = api.preflight_one(job, row, state_path)
                if not preflight["ok"] or not all(pin["is_private"] for pin in preflight["datasets"].values()):
                    raise ValueError("Exact private dataset access required")
                result = api.submit_one(job, row, state_path)
                if result["version_number"] != 1:
                    raise ValueError("Expected exact version 1")
                return job, dict(**result, preflight=preflight, verified_portable_input=portable, error=None)
            except Exception as error:
                return job, dict(status="SUBMISSION_NEEDS_RECONCILIATION" if intent.exists() else "PREFLIGHT_FAILED",
                                 error=api.error_info(error))

        if mode == "submit":
            from concurrent.futures import as_completed
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futures = [pool.submit(submit, job) for job in jobs]
                for done in as_completed(futures):
                    job, values = done.result()
                    stamp(job, values)
        active = [job for job in jobs if state["jobs"][job["job"]].get("version_number") == 1]
        if mode == "submit":
            return int(len(active) != len(jobs))
        if not active:
            return 1
        observed_empty = {}
        previous = {}

        def observe(job):
            row = dict(state["jobs"][job["job"]])
            try:
                row.update(api.status_one(job, row, state_path))
                proof_error = None
                if not row.get("official_submission"):
                    try:
                        row["official_submission"] = official(job)
                    except Exception as error:
                        proof_error = api.error_info(error)
                inv = backup(job, row, root)
                matching = inv["session_status"] == row["status"]
                if matching and row["status"] != "COMPLETE" and inv["status"] == "no_outputs" and not inv["listing_stale"]:
                    observed_empty[job["job"]] = observed_empty.get(job["job"], 0) + 1
                return job, dict(status=row["status"], failure_message=row.get("failure_message"),
                    checked_at=row.get("checked_at"), official_submission=row.get("official_submission"),
                    official_error=proof_error, backup_complete=bool(matching and inv["backup_complete"]),
                    files=inv.get("currently_published_files"), downloaded_files=inv.get("downloaded_files"),
                    empty_error_preserved=observed_empty.get(job["job"], 0) >= 2, observation_error=None)
            except Exception as error:
                return job, dict(observation_error=api.error_info(error))

        with ThreadPoolExecutor(max_workers=len(active)) as pool:
            while active:
                for job, value in pool.map(observe, active):
                    signature = tuple(value.get(key) for key in
                                      ("status", "backup_complete", "files", "downloaded_files", "observation_error"))
                    if previous.get(job["job"]) != signature:
                        stamp(job, value)
                        previous[job["job"]] = signature
                    else:
                        state["jobs"][job["job"]].update(value)
                state["updated_at"] = api.now()
                api.write_json(state_path, state)
                active = [j for j in active if not is_preserved(state["jobs"][j["job"]])]
                if active:
                    sleep(12)
        return int(not all(state["jobs"][j["job"]]["status"] == "COMPLETE"
                           and state["jobs"][j["job"]].get("official_submission") for j in jobs))


def is_preserved(row):
    if row["status"] == "COMPLETE":
        return row.get("backup_complete") and row.get("official_submission")
    return row["status"] in TERMINAL and (row.get("backup_complete") or row.get("empty_error_preserved"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("submit", "monitor"))
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--job", action="append")
    args = parser.parse_args()
    raise SystemExit(run(args.jobs.resolve(), args.state.resolve(), args.mode, args.job))

