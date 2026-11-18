"""Preserve one exact intrinsic GP comparison; derived from the pinned shared watcher.

Only accepted request/observer schema names differ; backup, exact-version locks,
retained logs and terminal inventory checks keep their existing behavior.
"""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import time

from tools import deploy_wang_accuracy_dt as deploy


def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def observe_until_terminal(deployment, output):
    deployment = deployment.resolve()
    output = output.resolve()
    initial = pin(deployment)
    doc = deploy.checked(deploy.bind(deployment))
    request = doc["request"]
    job = doc["job"]
    version = deploy.exact_version(doc)
    preparation = deploy.checked(deploy.bind(deployment.with_name("local_preparation.json")))
    binding = preparation["execution_binding"]
    if (request["schema"] != "filtered_wang_intrinsic_native_requests_v1" or version != 1
            or binding["schema"] != "filtered_wang_intrinsic_execution_binding_v1"
            or binding["ref"] != job["kernel_slug"] or binding["version_number"] != version
            or binding["native_request_sha256"] != doc["request_content_sha256"]):
        raise ValueError("One exact submitted intrinsic comparison is required")
    output.mkdir(parents=True, exist_ok=True)
    controller = output / "controller.json"
    with deploy.kaggle.state_lock(controller), deploy.kaggle.state_lock(
            deployment.parent / "adaptive_observer_controller"):
        if controller.exists():
            raise FileExistsError("Preserve the prior exact watcher before recovery")
        state = dict(schema="intrinsic_GP_backup_observer_v1", pid=os.getpid(),
            deployment=initial, ref=job["kernel_slug"], version=version, accepted=False,
            started_at=deploy.kaggle.now(), submissions_performed=0, status="observing")
        deploy.kaggle.write_json(controller, state)
        deadline = time.monotonic() + 43200
        attempt = 0
        while time.monotonic() < deadline:
            if pin(deployment) != initial:
                raise ValueError("Exact submitted deployment changed")
            attempt += 1
            try:
                watch = deploy.observe(deployment)
            except Exception as error:
                state.update(checked_at=deploy.kaggle.now(), status="observation_retry_pending",
                    observation_attempts=attempt, error=deploy.kaggle.error_info(error))
                deploy.kaggle.write_json(controller, state)
                time.sleep(60)
                continue
            if watch["ref"] != job["kernel_slug"] or watch["version"] != version:
                raise ValueError("Watcher returned another exact run")
            state.update(status="observing", checked_at=watch["checked_at"], task_status=watch["status"],
                observation_attempts=attempt, available_files=watch["available_files"],
                downloaded_files=watch["downloaded_files"], backup_complete=watch["backup_complete"])
            state.pop("error", None)
            deploy.kaggle.write_json(controller, state)
            if watch["status"] in deploy.kaggle.TERMINAL and watch["backup_complete"]:
                inventory_path = Path(watch["inventory"]).resolve()
                if inventory_path.parent != deployment.parent / "artifact_inventory":
                    raise ValueError("Terminal inventory does not belong to this job")
                raw = inventory_path.read_bytes()
                inventory = json.loads(raw.decode("utf-8-sig"))
                if (inventory["ref"] != job["kernel_slug"] or inventory["version_number"] != version
                        or inventory.get("status") != "backed_up" or inventory.get("listing_stale") is not False
                        or inventory["session_status"] != watch["status"]
                        or not inventory["backup_complete"]
                        or inventory["available_files"] != inventory["downloaded_files"]):
                    raise ValueError("Terminal backup inventory is incomplete or foreign")
                frozen = output / "terminal_inventory.json"
                with frozen.open("xb") as stream:
                    stream.write(raw)
                deploy.kaggle.write_json(output / "terminal_watch.json", watch)
                state.update(status="terminal_backup_ready_for_independent_review",
                             terminal_inventory=pin(frozen), finished_at=deploy.kaggle.now())
                deploy.kaggle.write_json(controller, state)
                return
            time.sleep(60)
        state.update(status="operational_wait_ended", finished_at=deploy.kaggle.now())
        deploy.kaggle.write_json(controller, state)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    observe_until_terminal(args.deployment, args.output)


if __name__ == "__main__":
    main()
