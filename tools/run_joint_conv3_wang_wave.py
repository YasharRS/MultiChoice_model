"""Run one registered joint-fit wave, preserve exact versions and score locally."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

from tools.kaggle_parallel_vision import now, prepare_job, safe_message, state_lock, write_json
from tools.protected_kinetic_api import bind, read
from tools.run_goal37_temporal import complete_inventory
from tools.upload_private_wang_bundles import validate


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
SCHEMA = "parallel_conv3_wang_joint_fit_v1"
RECORD = WORK / "conv3_wang_joint_fit_20261113_01" / "execution.json"
PANEL = WORK / "pooled_human_fit_20261113_v47" / "panel_01.json"
NUMERICAL = WORK / "vision_runtime/Scripts/python.exe"
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"}
ACCOUNTS = {"yasharrs": "yasharrs", "yasharrshahir": "personal", "yshahir": "yshahir",
            "aahm18766": "aahm18766", "ibrainbytes": "ibrainbytes", "barekati77": "barekati77"}


def bound(reference):
    path = Path(reference["path"])
    if bind(path) != reference:
        raise ValueError(f"Bound input changed: {path.name}")
    return path


def prepare(path):
    prep = read(path)
    manifest = bound(prep["jobs_manifest"])
    state = Path(prep["state"]["path"]).resolve()
    jobs = read(manifest)
    job, = jobs["jobs"]
    review = read(state.with_name("offline_package_review_01.json"))
    if (prep["schema"] != "joint_conv3_wang_native_preparation_v1"
            or prep["status"] != "prepared_not_submitted" or prep["panel"] != bind(PANEL)
            or state.parent != (WORK / "kaggle_parallel_vision" / jobs["run_id"]).resolve()
            or state.name != "deployment.json" or job["account"] not in ACCOUNTS
            or ACCOUNTS[job["account"]] != job["profile"] or job["tasks"] != [prep["task"]]
            or job.get("human_data_uploaded") is not False or job.get("expected_version_number") != 1
            or review["schema"] != "joint_conv3_wang_native_package_review_v1" or review["status"] != "verified"
            or review["preparation"] != bind(path) or review["source_bundle"] != prep["source_bundle"]
            or review["native_data_paths"] != job["new_native_image_paths"]
            or review["same_seed_and_slot_verified"] is not True or review["raw_human_rows_included"] is not False):
        raise ValueError("Exact private preparation and panel required")
    bound(prep["portable_rates"])
    if prep.get("portable_events"):
        bound(prep["portable_events"])
    prepare_job(job)
    validate(job)
    return prep, manifest, state, job


def wait_for_predecessor(row):
    if not row:
        return
    state = Path(row["state"])
    controller = Path(row["controller"])
    end = time.monotonic() + 8 * 3600
    while time.monotonic() < end:
        saved = read(state)["jobs"][row["job"]]
        progress = read(controller) if controller.exists() else {}
        if (saved.get("version_number") == 1 and saved.get("status") in TERMINAL
                and progress.get("stage") in {"scored", "requires_review", "remote_failed_preserved"}):
            return
        if progress.get("stage") == "requires_review" and not saved.get("version_number"):
            raise RuntimeError("The assigned account's previous submission still needs reconciliation")
        time.sleep(20)
    raise RuntimeError("The assigned account has an outstanding exact version")


def retain_published_completion(state, terminal, job):
    inventory = state.parent / "artifact_inventory" / (job["job"] + ".json")
    if not inventory.exists():
        return False
    with state_lock(inventory), state_lock(state):
        value = read(inventory)
        evidence = value.get("completion_evidence", {})
        if (evidence.get("source") != "exact_version_published_joint_report"
                or evidence.get("report_name") != "human_outputs/report.json"
                or evidence.get("status") not in {"COMPLETE", "ERROR"}
                or not any(item["name"] == evidence["report_name"] and item.get("sha256") == evidence["sha256"]
                           for item in value["files"])):
            return False
        deployment = read(state)
        saved = deployment["jobs"][job["job"]]
        if saved.get("last_error", {}).get("http") != 429:
            return False
        finished = dict(saved, status=evidence["status"], completion_evidence=evidence,
                        checked_at=evidence["checked_at"], status_endpoint_error=saved["last_error"])
        finished.pop("last_error")
        if not complete_inventory(state.parent, job, finished):
            return False
        if finished["status"] == "ERROR":
            failure = next(item for item in value["files"] if item["name"] == "human_outputs/failure.txt")
            from tools.vision_artifacts import _io_path

            with _io_path(failure["local_path"]).open(encoding="utf-8", errors="replace") as stream:
                finished["failure_message"] = safe_message(stream.read(2048))
        deployment["jobs"][job["job"]] = finished
        write_json(state, deployment)
        write_json(terminal, deployment)
    return True


def worker(path, expected, wave_dir, predecessor=None, binned_input_replay=None):
    if bind(path) != expected:
        raise ValueError("Preparation changed between staging and launch")
    prep, manifest, state, job = prepare(path)
    journal = state.with_name("joint_conv3_wang_controller.json")
    logs = wave_dir / job["job"]
    if predecessor is not None and not journal.exists():
        write_json(journal, dict(preparation=expected, history=[], updated_at=now(),
                                stage="waiting_for_registered_gpu_slot"))
        print(f"{job['account']} {job['job']} waiting_for_registered_gpu_slot", flush=True)
    wait_for_predecessor(predecessor)
    # The project also uses an account-level lock for the active Goal47 Wang worker.
    with ExitStack() as stack:
        if not state.with_name("terminal_deployment_01.json").is_file():
            stack.enter_context(state_lock(WORK / "kaggle_parallel_vision" / ("goal47_native_" + job["account"])))
        stack.enter_context(state_lock(journal))
        current = read(journal) if journal.exists() else {"preparation": expected, "history": []}
        if current["preparation"] != expected:
            raise ValueError("Controller belongs to another preparation")
        if current.get("stage") in {"scored", "remote_failed_preserved", "superseded_before_submission"}:
            return current
        logs.mkdir(parents=True, exist_ok=True)

        def stamp(stage, **extra):
            if stage != "requires_review":
                current.pop("error", None)
            current.update(stage=stage, updated_at=now(), **extra)
            write_json(journal, current)
            print(f"{job['account']} {job['job']} {stage}", flush=True)

        def call(module, *arguments, executable=sys.executable):
            number = len(current["history"]) + 1
            log = logs / f"{number:03d}-{module}.log"
            entry = {"tool": module, "log": str(log), "started_at": now()}
            current["history"].append(entry)
            write_json(journal, current)
            start = time.monotonic()
            with log.open("x", encoding="utf-8") as stream:
                completed = subprocess.run([str(executable), "-B", "-X", "utf8", "-m", f"tools.{module}",
                                            *map(str, arguments)], cwd=ROOT, stdout=stream,
                                           stderr=subprocess.STDOUT, timeout=1200,
                                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            entry.update(code=completed.returncode, elapsed_seconds=time.monotonic() - start)
            write_json(journal, current)
            return completed.returncode == 0

        def required(module, *args, **kwargs):
            if not call(module, *args, **kwargs):
                raise RuntimeError(f"{module} failed. Inspect its preserved log.")

        args = ("--jobs", manifest, "--state", state)
        server = state.with_name("server_submission_validation_01.json")
        terminal = state.with_name("terminal_deployment_01.json")
        try:
            saved = read(state)["jobs"][job["job"]]
            if saved.get("version_number") is None:
                forecast = prep["remaining_forecast_bytes_including_512MiB_save_reserve"]
                if shutil.disk_usage(WORK).free < forecast:
                    raise OSError(f"Need {forecast} bytes to preserve this run's outputs")
                if (state.parent / "submission_intents" / (job["job"] + ".json")).exists():
                    # The existing submit action adopts only a source-identical exact version when an intent exists.
                    stamp("reconciling_submission")
                else:
                    stamp("uploading_private_stimulus_package")
                    required("upload_private_wang_bundles", "--jobs", manifest, "--state-root",
                             state.parent / "source_uploads")
                    required("kaggle_parallel_vision", *args, "--action", "preflight")
                    stamp("submitting_once")
                required("kaggle_parallel_vision", *args, "--action", "submit")
            saved = read(state)["jobs"][job["job"]]
            if saved.get("version_number") != 1 or saved.get("ref") != job["kernel_slug"]:
                raise ValueError("Version or owner differs from the prepared job")
            if not server.exists():
                required("verify_private_gpu_submission", *args, "--output", server)
            stamp("observing_remote", official=bind(server), exact_status=saved["status"])
            previous = saved["status"]
            end = time.monotonic() + 8 * 3600
            poll_seconds = 30
            publication_due = 0.

            def preserve_publication():
                return (call("backup_vision_outputs", *args, "--joint-publication")
                        and retain_published_completion(state, terminal, job))

            while not terminal.exists() and time.monotonic() < end:
                saved = read(state)["jobs"][job["job"]]
                last_error = saved.get("last_error", {})
                if last_error.get("http") == 429 and time.monotonic() >= publication_due:
                    if preserve_publication():
                        break
                    publication_due = time.monotonic() + 180
                if saved.get("completion_evidence") and complete_inventory(state.parent, job, saved):
                    # Recover after an interruption between writing the state and terminal receipt.
                    write_json(terminal, read(state))
                    break
                if previous not in TERMINAL:
                    if not call("kaggle_parallel_vision", *args, "--action", "status"):
                        error = read(state)["jobs"][job["job"]].get("last_error", {})
                        poll_seconds = min(180, 2 * poll_seconds) if error.get("http") == 429 else 30
                        time.sleep(poll_seconds)
                        continue
                    poll_seconds = 30
                    saved = read(state)["jobs"][job["job"]]
                    if saved["status"] != previous:
                        previous = saved["status"]
                        stamp("observing_remote", exact_status=previous)
                if previous in TERMINAL:
                    stamp("preserving_remote_artifacts", exact_status=previous)
                    for attempt in range(4):
                        if (call("backup_vision_outputs", *args) and complete_inventory(state.parent, job, saved)):
                            write_json(terminal, read(state))
                            break
                        # The status used by backup can be rate-limited after the controller saw COMPLETE.
                        inv_path = state.parent / "artifact_inventory" / (job["job"] + ".json")
                        if (inv_path.is_file() and read(inv_path).get("error", {}).get("http") == 429
                                and not call("kaggle_parallel_vision", *args, "--action", "status")
                                and read(state)["jobs"][job["job"]].get("last_error", {}).get("http") == 429):
                            if preserve_publication():
                                break
                            time.sleep(180)
                            continue
                        if attempt < 3:
                            time.sleep(20)
                    if not terminal.exists():
                        raise RuntimeError("Exact-version artifact backup remains incomplete")
                    break
                time.sleep(30)
            if not terminal.exists():
                raise RuntimeError("Remote version exists and still needs observation")
            saved = read(terminal)["jobs"][job["job"]]
            if saved["status"] != "COMPLETE":
                stamp("remote_failed_preserved", exact_status=saved["status"], terminal=bind(terminal))
                return current
            verified = state.with_name("verified_01")
            bank = verified / "comparison.json"
            if not bank.exists():
                stamp("verifying_native_paths", exact_status="COMPLETE", terminal=bind(terminal))
                replay_args = ("--binned-input-replay", binned_input_replay) if binned_input_replay else ()
                required("collect_joint_conv3_wang_native", "--preparation", path,
                         "--preparation-sha256", expected["sha256"], "--terminal", terminal,
                         "--server", server, "--output", verified, *replay_args, executable=NUMERICAL)
            output = logs / "joint_score.json"
            if not output.exists():
                stamp("scoring_five_endpoints", bank=bind(bank))
                required("score_joint_conv3_wang", "--panel", PANEL, "--bank", bank,
                         "--output", output, executable=NUMERICAL)
            stamp("scored", score=bind(output), bank=bind(bank))
        except Exception as exc:
            stamp("requires_review", error=safe_message(exc))
        return current


def launch(paths, record_path=RECORD, after=(), binned_input_replay=None):
    record_path = Path(record_path).resolve()
    if (record_path.parent != RECORD.parent or not record_path.name.startswith("execution")
            or record_path.suffix != ".json"):
        raise ValueError("Use a joint-fit execution record in the registered work directory")
    registrations = []
    for path in paths:
        _, manifest, state, job = prepare(path)
        registrations.append(dict(preparation=bind(path), manifest=bind(manifest), state=str(state),
                                  job=job["job"], account=job["account"], task=job["tasks"][0],
                                  controller=str(state.with_name("joint_conv3_wang_controller.json"))))
    if not registrations or len({item["account"] for item in registrations}) != len(registrations):
        raise ValueError("A wave needs one preparation per account")
    predecessors = {}
    for parent in after:
        parent = Path(parent).resolve(strict=True)
        if parent.parent != record_path.parent or parent == record_path:
            raise ValueError("Use a different registered execution in the joint-fit work directory")
        previous = read(parent)
        if previous.get("schema") != SCHEMA:
            raise ValueError("Invalid predecessor execution")
        for wave in previous["waves"]:
            for row in wave["jobs"]:
                predecessors[row["account"]] = row
    for row in registrations:
        if row["account"] in predecessors:
            row["predecessor"] = predecessors[row["account"]]
    record_path.parent.mkdir(parents=True, exist_ok=True)
    with state_lock(record_path):
        if record_path.exists():
            record = read(record_path)
            wave, = record["waves"]
            if record["schema"] != SCHEMA or wave["jobs"] != registrations:
                raise ValueError("This execution record already belongs to another wave")
        else:
            reserve = 512 * 2**20
            forecast = reserve + len(paths) * 104 * 2**20
            if shutil.disk_usage(WORK).free < forecast:
                raise OSError(f"Need {forecast} available bytes to preserve the wave's outputs")
            wave = dict(id=1, jobs=registrations, started_at=now())
            record = dict(schema=SCHEMA, waves=[wave], started_at=now())
        record.update(status="observing_wave", updated_at=now())
        write_json(record_path, record)
        destination = record_path.parent / record_path.stem.replace("execution", "wave")
        if record_path == RECORD:
            destination = record_path.parent / "wave_01"
        with ThreadPoolExecutor(max_workers=len(registrations)) as pool:
            futures = [pool.submit(worker, path, row["preparation"], destination, row.get("predecessor"), binned_input_replay)
                       for path, row in zip(paths, registrations, strict=True)]
            result = []
            for row, future in zip(registrations, futures, strict=True):
                try:
                    status = future.result()
                    result.append(dict(job=row["job"], stage=status["stage"], score=status.get("score")))
                except Exception as exc:
                    result.append(dict(job=row["job"], stage="requires_review", error=safe_message(exc)))
        wave.update(results=result, completed_at=now())
        record.update(status="wave_reviewed", updated_at=now(), human_fit_accepted=False)
        write_json(record_path, record)
        return int(not all(item["stage"] == "scored" for item in result))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("preparations", nargs="+", type=Path)
    parser.add_argument("--record", type=Path, default=RECORD)
    parser.add_argument("--after", type=Path, action="append", default=[])
    parser.add_argument("--binned-input-replay", type=Path)
    args = parser.parse_args()
    return launch(args.preparations, args.record, args.after, args.binned_input_replay)


if __name__ == "__main__":
    raise SystemExit(main())
