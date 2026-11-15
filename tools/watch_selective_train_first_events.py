"""Monitor and collect the two exact original-TRAIN extraction versions."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import os
import subprocess
import sys
import time

import selective_train_first_events as extraction


TERMINAL = {"COMPLETE", "ERROR", "CANCELED", "CANCELLED", "CANCEL_ACKNOWLEDGED", "FAILED"}


@dataclass(frozen=True)
class Job:
    task: str
    name: str
    slug: str
    version: int


def frozen_jobs(out):
    jobs = []
    for task in extraction.TASKS:
        spec, = extraction.read(out / task / "jobs.json")["jobs"]
        job = Job(task, spec["job"], spec["kernel_slug"], spec["expected_version_number"])
        deployment(out, job)
        jobs.append(job)
    return jobs


def deployment(out, job):
    entry = extraction.read(out / job.task / "deployment.json")["jobs"][job.name]
    if entry["ref"] != job.slug or entry["version_number"] != job.version:
        raise ValueError("Exact registered TRAIN GPU notebook version no longer matches")
    return entry


def call_remote(launcher, workspace, project, out, job, action):
    args = launcher + ["-B", "-X", "utf8", str(workspace / "tools/joint_fit_spatial_gpu.py"), action,
                       "--project", str(project), "--work", str(out), "--task", job.task]
    # Persist only the official sanitized deployment records. SDK output is
    # deliberately discarded because a provider failure can contain a URL.
    return subprocess.run(args, cwd=workspace, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          timeout=240, check=False).returncode == 0


def step(launcher, workspace, project, out, job):
    stage = out / job.task / "assembly.json"
    if stage.is_file():
        verified = extraction.read(stage)
        if (verified["status"] != "complete_verified" or verified["ref"] != job.slug
                or verified["version"] != job.version or verified["task"] != job.task
                or extraction.digest(verified["output"]) != verified["output_sha256"]):
            raise ValueError("Completed TRAIN extraction no longer matches its archive receipt")
        return dict(status="complete_verified", archive=verified["output"], sha256=verified["output_sha256"])

    entry = deployment(out, job)
    if entry["status"] not in TERMINAL:
        success = call_remote(launcher, workspace, project, out, job, "status")
        entry = deployment(out, job)
        if not success:
            return dict(status="retrying_read_only", http=entry.get("last_error", {}).get("http"))
    remote_status = entry["status"]
    if remote_status not in TERMINAL:
        return dict(status="watching", remote_status=remote_status)
    if entry.get("download_status") != "downloaded":
        success = call_remote(launcher, workspace, project, out, job, "download")
        entry = deployment(out, job)
        if not success or entry.get("download_status") != "downloaded":
            return dict(status="retrying_read_only", remote_status=remote_status,
                        http=entry.get("last_error", {}).get("http"))
    if remote_status != "COMPLETE":
        return dict(status="remote_failed", remote_status=remote_status)
    verified = extraction.collect(out, job.task)
    return dict(status="complete_verified", archive=verified["output"], sha256=verified["output_sha256"])


def watch(workspace, project, out, *, once=False):
    sys.path.insert(0, str(workspace / "tools"))
    from joint_fit_gpu import _sdk_python, configure

    configure(project)
    from tools import kaggle_parallel_vision as api

    state = out / "watch.json"
    launcher = _sdk_python()
    jobs = frozen_jobs(out)
    failures = {job.task: 0 for job in jobs}
    next_probe = {job.task: 0. for job in jobs}
    results = {}
    with api.state_lock(state):
        while True:
            for job in jobs:
                previous = results.get(job.task, {}).get("status")
                if previous in ("complete_verified", "remote_failed") or time.monotonic() < next_probe[job.task]:
                    continue
                try:
                    progress = step(launcher, workspace, project, out, job)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    progress = dict(status="retrying_read_only", error_kind=type(exc).__name__,
                                    error=api.safe_message(exc))
                retry = progress["status"] == "retrying_read_only"
                failures[job.task] = failures[job.task] + 1 if retry else 0
                pause = min(900, 120 * 2 ** min(3, max(failures[job.task] - 1, 0))) if retry else 90
                next_probe[job.task] = time.monotonic() + pause
                results[job.task] = dict(ref=job.slug, version=job.version, **progress)
                if previous != progress["status"]:
                    print(job.task, job.slug, job.version, progress["status"], flush=True)
                api.write_json(state, dict(jobs=results, checked_at=api.now(), pid=os.getpid()))
            statuses = {value["status"] for value in results.values()}
            if once or len(results) == len(jobs) and statuses <= {"complete_verified", "remote_failed"}:
                return int("remote_failed" in statuses)
            time.sleep(30)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    arguments = parser.parse_args()
    return watch(arguments.workspace.resolve(strict=True), arguments.project.resolve(strict=True),
                 arguments.out.resolve(strict=True), once=arguments.once)


if __name__ == "__main__":
    raise SystemExit(main())
