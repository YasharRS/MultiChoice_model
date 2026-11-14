"""Observe and preserve the single submitted Goal47 K3 local-support shard."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic, sleep

from tools import backup_vision_outputs as backup
from tools import kaggle_parallel_vision as api
from tools.protected_kinetic_api import bind, read
from tools.verify_private_gpu_submission import verify


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
RUN = WORK / "kaggle_parallel_vision/goal47-local-support-s1-20261113t121758z"
MANIFEST = RUN / "jobs_k3_shard2_01.json"
MANIFEST_SHA = "f73e29de4cb96001fc950e2ace1834b670105c1ed22bf2faf3300774268ee6c4"
STATE = RUN / "deployment_k3_02.json"
RECONCILIATION = RUN / "k3_alternate_reconciliation_01.json"
OFFICIAL = RUN / "k3_shard2_official_submission_01.json"
CONTROLLER = RUN / "k3_shard2_observation_01.json"
TERMINAL = RUN / "k3_shard2_terminal_01.json"
REF = "yshahir/vision-g47support-3c-s2-20261113t121758z"
WEIGHTS = WORK / "kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights"


def run(once):
    manifest_ref = bind(MANIFEST)
    if manifest_ref["sha256"] != MANIFEST_SHA:
        raise ValueError("Use the exact registered 45-image submitted shard")
    job, = read(MANIFEST)["jobs"]
    key = job["job"]
    reconcile = bind(RECONCILIATION)
    observed = read(RECONCILIATION)["jobs"]
    if (job["kernel_slug"] != REF or job["images"] != 45 or job["tasks"] != ["3class"]
            or not any(row["ref"] == REF and row["version"] == 1 for row in observed)):
        raise ValueError("Wrong exact submitted extraction")
    identity = dict(manifest=manifest_ref, reconciliation=reconcile, ref=REF, version=1)
    with api.state_lock(CONTROLLER):
        record = read(CONTROLLER) if CONTROLLER.is_file() else dict(
            schema="goal47_k3_support_shard2_observer_v1", identity=identity, history=[])
        if record["identity"] != identity:
            raise ValueError("Observer belongs to another remote version")
        if record.get("stage") in ("terminal_preserved", "terminal_log_preserved_no_files"):
            terminal = bind(record["terminal"]["path"])
            if terminal != record["terminal"]:
                raise ValueError("Terminal receipt changed")
            return 0
        if not OFFICIAL.exists():
            verify(MANIFEST, STATE, OFFICIAL)

        def save(stage, **fields):
            update = dict(stage=stage, at=api.now(), **fields)
            if not record["history"] or any(record["history"][-1].get(k) != v for k, v in update.items() if k != "at"):
                record["history"].append(update)
                print(json.dumps(update), flush=True)
            record.update(update, official=bind(OFFICIAL))
            api.write_json(CONTROLLER, record)

        deadline = monotonic() + 12 * 3600
        while monotonic() < deadline:
            delay = 45
            try:
                with api.state_lock(STATE):
                    state = read(STATE)
                    entry = state["jobs"][key]
                    if (entry["ref"], entry["version_number"]) != (REF, 1):
                        raise ValueError("Live state changed notebook identity")
                    status = api.status_one(job, entry, STATE)
                    entry.update(status)
                    state["updated_at"] = api.now()
                    api.write_json(STATE, state)
                remote = status["status"]
                if remote not in api.TERMINAL:
                    save("observing_exact_version", exact_status=remote)
                else:
                    report = backup.one(job, entry, RUN, input_weights_root=WEIGHTS)
                    if (report.get("backup_complete") and not report.get("listing_stale")
                            or remote != "COMPLETE" and not report.get("listing_stale")
                            and not report.get("currently_published_files") and report.get("log_backup")):
                        with api.state_lock(STATE):
                            state = read(STATE)
                            state["jobs"][key].update(official_submission=read(OFFICIAL)["jobs"][0],
                                                      backup_complete=bool(report.get("backup_complete")))
                            api.write_json(STATE, state)
                            if not TERMINAL.exists():
                                api.write_json(TERMINAL, state)
                        save("terminal_preserved" if report.get("backup_complete")
                             else "terminal_log_preserved_no_files", exact_status=remote,
                             terminal=bind(TERMINAL), inventory=bind(report["inventory_path"]),
                             files=report.get("downloaded_files", 0), bytes=report.get("downloaded_bytes", 0))
                        return 0
                    save("terminal_backup_pending", exact_status=remote,
                         files=report.get("downloaded_files", 0), inventory_status=report["status"])
                    delay = 60
            except Exception as error:
                save("observation_retry_pending", error=api.error_info(error))
                delay = 60
            if once:
                return 0
            sleep(min(delay, max(0., deadline-monotonic())))
        save("observation_window_elapsed")
        return 3


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    raise SystemExit(run(parser.parse_args().once))
