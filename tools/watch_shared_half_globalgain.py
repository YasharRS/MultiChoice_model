"""Preserve one submitted private shared-connector comparison until a terminal backup."""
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


def sparse_observe(deployment):
    from types import SimpleNamespace
    doc=json.loads(Path(deployment).read_bytes());job=doc["job"];version=deploy.exact_version(doc)
    with deploy.kaggle.account_client(job,timeout=(10,30)) as client:
        status=deploy.kaggle.status_request(client,job,version)
    if status["status"]!="QUEUED":return deploy.observe(deployment)
    path=Path(deployment).with_name("watch.json");previous=json.loads(path.read_bytes()) if path.exists() else {}
    if previous and (previous["ref"]!=job["kernel_slug"] or previous["version"]!=version):raise ValueError("Foreign previous watch")
    watch=dict(previous,ref=job["kernel_slug"],version=version,task=doc["task"],status="QUEUED",checked_at=status["checked_at"],
        inventory=previous.get("inventory",str(Path(deployment).parent/"artifact_inventory"/(job["job"]+".json"))),
        available_files=previous.get("available_files"),downloaded_files=previous.get("downloaded_files"),backup_complete=False,
        observation_mode="exact_status_only_while_queued",last_published_inventory_retained=True)
    deploy.kaggle.write_json(path,watch);return watch


def observe_until_terminal(deployment, output):
    deployment = deployment.resolve()
    output = output.resolve()
    initial = pin(deployment)
    doc = deploy.checked(deploy.bind(deployment))
    request = doc["request"]
    job = doc["job"]
    version = deploy.exact_version(doc)
    if (request["schema"] != "fixed_half_K3_globalgain_native_request_v1" or version != 1
            or request.get("ref") != job["kernel_slug"] or request.get("version_number") != version
            or request.get("accepted") is not False):
        raise ValueError("One exact submitted shared-connector comparison is required")
    output.mkdir(parents=True, exist_ok=True)
    controller = output / "controller.json"
    with deploy.kaggle.state_lock(controller), deploy.kaggle.state_lock(
            deployment.parent / "adaptive_observer_controller"):
        if controller.exists():
            raise FileExistsError("Preserve the prior exact watcher before recovery")
        state = dict(schema="fixed_half_globalgain_backup_observer_v1", pid=os.getpid(),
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
                watch = sparse_observe(deployment)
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
            time.sleep(180 if watch["status"]=="QUEUED" else 300)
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
