"""Dispatch and preserve the three sealed, private t11 confidence R10 shards."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from shutil import disk_usage
import subprocess
import sys
from threading import Lock
from time import monotonic, sleep

from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import (
    account_client, adopt_existing, get_existing, now, prepare_job, safe_message,
    state_lock, validate_batch, write_json,
)
from tools.protected_kinetic_api import bind, read, sha
from tools.run_goal37_temporal import complete_inventory
from tools.upload_private_wang_bundles import validate as validate_source
from tools.verify_private_gpu_submission import pinned_runtime


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent / "work/kaggle_parallel_vision"
DIST = ROOT / "dist/kaggle_parallel_vision"
WEIGHTS = RUNS / "20261031t201300z-current-r10-20261101t213001z/input_weights"
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
ACCOUNTS = {"yasharrs", "yshahir", "aahm18766"}
TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED", "FAILED"}
PREP_SCHEMA = "t11_confidence_r10_preparation_v1"
RECEIPT_SCHEMA = "t11_confidence_r10_controller_v1"
MIB = 2**20
SAVE_RESERVE = 512 * MIB
DEFAULT_OUTPUT_BYTES = 135 * MIB
POLL_SECONDS = 45
OBSERVATION_SECONDS = 24 * 3600
ACTION_SECONDS = 1800
SOURCES = (
    "tools/run_t11_confidence_r10.py",
    "tools/kaggle_parallel_vision.py",
    "tools/backup_vision_outputs.py",
    "tools/verify_private_gpu_submission.py",
    "tools/upload_private_wang_bundles.py",
    "tools/run_goal37_temporal.py",
    "tools/vision_artifacts.py",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(reference):
    path = Path(reference["path"]).resolve(strict=True)
    require(bind(path) == reference, "Bound input changed: " + path.name)
    return path


@dataclass(frozen=True)
class Shard:
    preparation: dict
    jobs: Path
    jobs_binding: dict
    state: Path
    initial_state: dict
    job: dict
    repeats: tuple
    forecast: int
    minimum_quota_hours: float
    fingerprint: str

    @property
    def work(self):
        return self.state.parent

    @property
    def receipt(self):
        return self.work / "t11_confidence_r10_controller.json"

    @property
    def intent(self):
        return self.work / "submission_intents" / (self.job["job"] + ".json")

    @property
    def inventory(self):
        return self.work / "artifact_inventory" / (self.job["job"] + ".json")

    def saved(self):
        state = read(self.state)
        require(state["run_id"] == self.job["run_id"], "Deployment run identity changed")
        saved = state["jobs"][self.job["job"]]
        require(all(saved.get(k) == v for k, v in (
            ("ref", self.job["kernel_slug"]), ("account", self.job["account"]), ("profile", self.job["profile"])
        )), "Saved assignment differs from the sealed shard")
        return saved


def load_shard(path, digest):
    path = path.resolve(strict=True)
    reference = bind(path)
    require(reference["sha256"] == digest and path.name == "preparation.json"
            and path.parent.parent == RUNS, "Expected an exact preparation in managed work")
    prep = read(path)
    require(prep.get("schema") == PREP_SCHEMA
            and prep.get("status") in ("prepared_offline_not_submitted", "prepared_not_submitted")
            and prep.get("run_id") == path.parent.name and prep.get("expected_version") == 1
            and prep.get("raw_human_data_uploaded") is False and prep.get("new_native_image_paths") == 1620,
            "Expected one sealed private t11 confidence shard")
    repeats = prep["repeat_ids"]
    require(isinstance(repeats, list) and len(repeats) == 3
            and all(type(value) is int and 1 <= value <= 9 for value in repeats)
            and len(set(repeats)) == 3, "Shard needs three different nonzero repeat IDs")
    forecast = prep.get("maximum_published_bytes", DEFAULT_OUTPUT_BYTES)
    require(type(forecast) is int and forecast > 0, "Require a positive published output forecast")
    quota = prep.get("estimated_GPU_hours", 0.)
    require(type(quota) in (int, float) and math.isfinite(quota) and quota >= 0,
            "Require a finite nonnegative GPU time forecast")
    state = Path(prep["deployment"]).resolve(strict=True)
    require(state == path.parent / "deployment.json"
            and state == Path(prep["initial_deployment"]["path"]), "Deployment path differs from the sealed shard")
    jobs = checked(prep["jobs_manifest"])
    require(jobs == DIST / prep["run_id"] / "jobs_manifest.json", "Expected canonical live-portal manifest")
    checked(prep["registration"])
    preflight = read(checked(prep["cold_source_preflight"]))
    require(preflight.get("status") in ("verified_offline_before_submission", "verified_offline_not_submitted")
            and all(preflight[name] == prep[key] for name, key in (
                ("jobs_manifest", "jobs_manifest"), ("registration", "registration"),
                ("packed_source", "source_bundle"), ("new_native_image_paths", "new_native_image_paths"),
            ) if name in preflight), "Cold source proof differs from this shard")
    bundle = checked(prep["source_bundle"])
    manifest, deployment = read(jobs), read(state)
    require(manifest.get("schema") == "parallel_vision_jobs_v1"
            and manifest["run_id"] == deployment["run_id"] == prep["run_id"]
            and len(manifest["jobs"]) == len(deployment["jobs"]) == 1,
            "Require one independently dispatched job per shard")
    validate_batch(manifest, deployment)
    job, = manifest["jobs"]
    require(job["run_id"] == prep["run_id"] and job["kernel_slug"] == prep["expected_ref"]
            and job["expected_version_number"] == 1 and job["tasks"] == ["3class"]
            and job["n_choices"] == 3 and job["required_GPU_workers"] == 2
            and job["account"] in ACCOUNTS and job["profile"] == job["account"]
            and job["new_native_image_paths"] == 1620 and tuple(job.get("repeat_ids", repeats)) == tuple(repeats)
            and job["snn_training"] is False and job["human_data_uploaded"] is False
            and job.get("human_fitting", False) is False and not job.get("raw_human_records_included", False),
            "Shard notebook scope, account, or repeat ownership differs")
    require(Path(job["directory"]).resolve().parent == jobs.parent
            and Path(job["bundle_path"]).resolve() == bundle
            and job["bundle_sha256"] == prep["source_bundle"]["sha256"]
            and bundle.parent == path.parent, "Shard source or notebook escaped its exact preparation")
    metadata, _, fingerprint = prepare_job(job)
    runtime = pinned_runtime(job)
    spec = job["bundle_input"]
    source_owner, source_name = spec["ref"].split("/")
    require(metadata.get("is_private") is True and metadata.get("enable_gpu") is True
            and metadata.get("machine_shape") == "NvidiaTeslaT4" and metadata.get("enable_tpu", False) is False
            and runtime.get("requested_docker_image") == IMAGE == metadata.get("docker_image")
            and runtime.get("required_nvcc_version") == "12.8.93"
            and metadata.get("docker_image_pinning_type") == "original"
            and metadata.get("dataset_sources") == [spec["ref"]]
            and not metadata.get("kernel_sources") and not metadata.get("competition_sources")
            and source_owner == job["account"]
            and job["expected_input_versions"] == {source_name: {"owner": source_owner, "version": 1}},
            "Require the own-account private pinned T4 kernel and its exact code-only input")
    verify_notebook_job(Path(job["directory"]) / metadata["code_file"], job)
    validate_source(job)
    shard = Shard(reference, jobs, prep["jobs_manifest"], state, prep["initial_deployment"], job,
                  tuple(repeats), forecast, float(quota), fingerprint)
    shard.saved()
    return shard


def load_wave(paths, hashes):
    require(len(paths) == len(hashes) == 3, "Supply exactly three preparations and SHA256 bindings")
    shards = [load_shard(path, digest) for path, digest in zip(paths, hashes, strict=True)]
    require({shard.job["account"] for shard in shards} == ACCOUNTS
            and sorted(r for shard in shards for r in shard.repeats) == list(range(1, 10)),
            "Require three distinct owners and exactly repeats 1 through 9")
    return shards


def storage(shards):
    remaining = 0
    for shard in shards:
        downloaded = 0
        if shard.inventory.is_file():
            value = read(shard.inventory)
            if value.get("ref") == shard.job["kernel_slug"] and value.get("version_number") == 1:
                if complete_inventory(shard.work, shard.job, shard.saved()):
                    continue
                downloaded = value.get("downloaded_bytes") or 0
                remaining += max(0, (value.get("available_bytes") or 0) - max(shard.forecast, downloaded))
        remaining += max(0, shard.forecast - downloaded)
    free = disk_usage(RUNS).free
    return dict(free_bytes=free, expected_remaining_output_bytes=remaining, save_reserve_bytes=SAVE_RESERVE,
                required_before_new_submission_bytes=remaining+SAVE_RESERVE, enough=free >= remaining+SAVE_RESERVE)


def local_check(shards):
    return dict(status="verified_local_packages", remote_actions=0, planned_new_native_paths=4860,
                protected_R0_reused=True, storage=storage(shards),
                shards=[dict(preparation=s.preparation, job=s.job["kernel_slug"], repeats=s.repeats,
                             saved_version=s.saved()["version_number"], saved_status=s.saved()["status"])
                        for s in shards])


class Controller:
    def __init__(self, shard):
        self.shard = shard
        self.hashes = {name: sha(ROOT / name) for name in SOURCES}
        if shard.receipt.exists():
            self.record = read(shard.receipt)
            require(self.record["schema"] == RECEIPT_SCHEMA and self.record["preparation"] == shard.preparation
                    and self.record["source_sha256"] == self.hashes
                    and self.record["jobs_manifest"] == shard.jobs_binding
                    and all(a["status"] == "terminal" for a in self.record["attempts"]),
                    "A previous shard action or source requires reconciliation")
        else:
            require(bind(shard.state) == shard.initial_state and not shard.intent.exists()
                    and shard.saved()["version_number"] is None, "Existing exact state or intent needs reconciliation")
            self.record = dict(schema=RECEIPT_SCHEMA, preparation=shard.preparation, jobs_manifest=shard.jobs_binding,
                               source_sha256=self.hashes, ref=shard.job["kernel_slug"], expected_version=1,
                               repeats=shard.repeats, attempts=[], submission_intent=False, started_at=now(),
                               planned_new_native_paths=1620, scientific_review_complete=False)

    def stamp(self, status, **fields):
        self.record.update(status=status, updated_at=now(), pid=os.getpid(), **fields)
        write_json(self.shard.receipt, self.record)
        print(json.dumps(dict(ref=self.record["ref"], status=status, **fields)), flush=True)

    def run_child(self, label, tool, *args):
        require(all(sha(ROOT / name) == expected for name, expected in self.hashes.items()),
                "A bound operational source changed")
        shard = self.shard
        log = shard.work / f"t11-confidence-ops-{len(self.record['attempts'])+1:04d}-{label}.log"
        attempt = dict(action=label, status="started", started_at=now(), log=str(log))
        self.record["attempts"].append(attempt)
        write_json(shard.receipt, self.record)
        started = monotonic()
        with log.open("x", encoding="utf-8") as stream:
            child = subprocess.Popen([sys.executable, "-B", "-X", "utf8", "-m", "tools."+tool, *map(str, args)],
                                     cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
            attempt["pid"] = child.pid
            write_json(shard.receipt, self.record)
            try:
                code = child.wait(timeout=ACTION_SECONDS)
            except subprocess.TimeoutExpired as exc:
                attempt.update(status="reconcile_child", wall_seconds=monotonic()-started)
                write_json(shard.receipt, self.record)
                raise RuntimeError("Exact child still requires reconciliation") from exc
        attempt.update(status="terminal", exit_code=code, finished_at=now(), wall_seconds=monotonic()-started)
        write_json(shard.receipt, self.record)
        return code

    def action(self, name):
        return self.run_child(name, "kaggle_parallel_vision", "--jobs", self.shard.jobs, "--state", self.shard.state,
                              "--action", name)

    def stage(self):
        shard = self.shard
        if self.record.get("submission_intent"):
            return
        self.stamp("checking_private_source")
        require(self.run_child("private_source", "upload_private_wang_bundles", "--jobs", shard.jobs,
                               "--state-root", shard.work/"source_publication") == 0,
                "Private source upload or reconciliation requires review")
        require(self.action("preflight") == 0, "Fresh isolated account preflight failed")
        preflight = shard.saved()["preflight"]
        hours = preflight.get("gpu_hours_remaining")
        require(preflight.get("ok") is True and type(hours) in (int, float) and math.isfinite(hours)
                and hours > 0 and hours >= shard.minimum_quota_hours, "Fresh official GPU quota is insufficient or unavailable")
        self.stamp("ready_for_exact_submit", gpu_hours_remaining=hours)

    def exact_saved(self):
        saved = self.shard.saved()
        require(saved.get("version_number") == 1 and saved.get("source_fingerprint") == self.shard.fingerprint,
                "Only the exact registered source and v1 may be monitored")
        return saved

    def submit_once(self):
        shard = self.shard
        if self.record.get("submission_intent"):
            if shard.saved()["version_number"] is None:
                with account_client(shard.job) as client:
                    existing = get_existing(client, shard.job)
                    require(existing is not None, "Prior save remains unresolved; reconcile without submitting again")
                    adopted = adopt_existing(client, shard.job, existing, shard.fingerprint)
                    require(adopted is not None and adopted["version_number"] == 1,
                            "Prior save did not resolve to the exact registered v1")
                with state_lock(shard.state):
                    data = read(shard.state)
                    data["jobs"][shard.job["job"]].update(adopted)
                    write_json(shard.state, data)
            return self.exact_saved()
        require(shard.saved()["version_number"] is None and not shard.intent.exists()
                and self.record["status"] == "ready_for_exact_submit", "Fresh shard submission requires an exact ready state")
        self.stamp("submitting_exact_v1", submission_intent=True)
        code = self.action("submit")
        if code:
            require(shard.saved()["version_number"] == 1, "Submission outcome requires exact reconciliation")
        return self.exact_saved()

    def audit(self):
        shard = self.shard
        path = shard.work / "server_submission_validation_01.json"
        if not path.exists():
            require(self.run_child("official_audit", "verify_private_gpu_submission", "--jobs", shard.jobs,
                                   "--state", shard.state, "--output", path) == 0,
                    "Official exact v1 private GPU audit requires review")
        evidence = read(path)
        row, = evidence["jobs"]
        require(evidence["status"] == "verified" and evidence["jobs_manifest_sha256"] == shard.jobs_binding["sha256"]
                and row == dict(ref=shard.job["kernel_slug"], version=1, is_private=True, enable_gpu=True,
                                requested_machine="NvidiaTeslaT4", source_fingerprint=shard.fingerprint,
                                runtime_CUDA_verified=False, **pinned_runtime(shard.job)),
                "Official exact-version source, privacy, or device request differs")
        self.stamp("official_private_v1_verified", official_server_audit=bind(path))

    def backup(self, lock):
        s = self.shard
        with lock:
            self.run_child("published_backup", "backup_vision_outputs", "--jobs", s.jobs, "--state", s.state,
                           "--input-weights-root", WEIGHTS)

    def monitor(self, backup_lock):
        shard = self.shard
        cutoff = monotonic() + OBSERVATION_SECONDS
        polls = 0
        terminal_backups = 0
        last = None
        while monotonic() < cutoff:
            code = self.action("status")
            saved = self.exact_saved()
            status = saved["status"]
            if code == 0 and status != last:
                self.stamp("monitoring_exact_version", version=1, exact_status=status)
                last = status
            if code == 0 and (status in TERMINAL or polls % 3 == 0):
                self.backup(backup_lock)
            if code == 0 and status in TERMINAL and complete_inventory(shard.work, shard.job, saved):
                terminal = shard.work / "terminal_deployment_01.json"
                if terminal.exists():
                    old = read(terminal)["jobs"][shard.job["job"]]
                    require(all(old[key] == saved[key] for key in ("ref", "version_number", "status", "source_fingerprint")),
                            "Existing exact terminal receipt differs")
                else:
                    write_json(terminal, read(shard.state))
                phase = "native_artifacts_preserved" if status == "COMPLETE" else "technical_failure_preserved"
                self.stamp(phase, version=1, exact_status=status, terminal=bind(terminal), inventory=bind(shard.inventory))
                return status == "COMPLETE"
            if code == 0 and status in TERMINAL:
                terminal_backups += 1
                if terminal_backups >= 4:
                    self.stamp("terminal_backup_incomplete", version=1, exact_status=status)
                    return False
            polls += 1
            sleep(POLL_SECONDS)
        self.stamp("observation_watchdog", version=1, exact_status=self.exact_saved()["status"])
        return False


def run(shards):
    require(WEIGHTS.is_dir(), "Expected frozen checkpoint backup directory is unavailable")
    archive_lock = Lock()

    def stage(controller):
        try:
            controller.stage()
            return True
        except Exception as exc:
            controller.stamp("preflight_requires_review", error=safe_message(str(exc)))
            return False

    def dispatch(controller, may_submit):
        try:
            if controller.record.get("status") in ("native_artifacts_preserved", "technical_failure_preserved"):
                checked(controller.record["terminal"])
                checked(controller.record["inventory"])
                return controller.record["status"] == "native_artifacts_preserved"
            if not controller.record["submission_intent"] and not may_submit:
                controller.stamp("awaiting_shared_storage", storage=storage(shards))
                return False
            controller.submit_once()
            controller.audit()
            return controller.monitor(archive_lock)
        except Exception as exc:
            controller.stamp("requires_exact_reconciliation", error=safe_message(str(exc)))
            return False

    with state_lock(RUNS / "t11_confidence_r10_dispatch"):
        controllers = [Controller(shard) for shard in shards]
        active_or_ready = []
        with ThreadPoolExecutor(max_workers=len(controllers)) as pool:
            initial_space = storage(shards)
            may_submit = initial_space["enough"]
            if may_submit:
                active_or_ready = [c for c, ok in zip(controllers, pool.map(stage, controllers), strict=True) if ok]
                may_submit = storage(shards)["enough"]
            else:
                active_or_ready = controllers
            results = list(pool.map(lambda c: dispatch(c, may_submit), active_or_ready))
    return 0 if len(results) == 3 and all(results) else 2


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", action="append", type=Path, required=True)
    parser.add_argument("--sha256", action="append", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify local prepared shards, with no remote actions")
    mode.add_argument("--run", action="store_true", help="Explicitly allow initial private dispatch and monitor exact versions")
    args = parser.parse_args()
    shards = load_wave(args.preparation, args.sha256)
    if args.run:
        raise SystemExit(run(shards))
    print(json.dumps(local_check(shards)))


if __name__ == "__main__":
    main()
