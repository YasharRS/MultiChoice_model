"""Collect one exact rank-one run once its existing observer preserves all files."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import state_lock, write_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def pin(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest, bytes=path.stat().st_size)


def terminal_inventory(state, deployment):
    """Require the same observer, version, terminal state and completed backup."""
    doc = read(deployment)
    exact = pin(deployment)
    if (state.get("schema") != "shared_K3_connector_backup_observer_v1"
            or state.get("deployment") != exact
            or state.get("ref") != doc["job"]["kernel_slug"]
            or type(state.get("version")) is not int or state["version"] != 1):
        raise ValueError("Observer does not track this exact submitted comparison")
    if state.get("status") != "terminal_backup_ready_for_independent_review":
        return None
    receipt = state["terminal_inventory"]
    if pin(receipt["path"]) != receipt:
        raise ValueError("Frozen terminal inventory changed")
    inventory = read(receipt["path"])
    if (inventory.get("ref") != state["ref"]
            or type(inventory.get("version_number")) is not int or inventory["version_number"] != 1
            or inventory.get("session_status") != "COMPLETE" or state.get("task_status") != "COMPLETE"
            or not inventory.get("backup_complete") or inventory.get("listing_stale") is not False
            or inventory.get("status") != "backed_up"
            or not state.get("backup_complete")
            or inventory.get("available_files", 0) == 0
            or inventory["available_files"] != inventory["downloaded_files"]):
        raise ValueError("Native run did not finish with a complete exact backup")
    return receipt


def run(args):
    args.output = args.output.resolve()
    args.deployment = args.deployment.resolve()
    args.observer = args.observer.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    state_path = args.output / "finalizer.json"
    collector = ROOT / "tools/collect_shared_rank_one_wang.py"
    dependencies = [args.deployment, collector,
        ROOT / "tools/review_shared_rank_one_wang_native.py",
        ROOT / "tools/shared_rank_one_wang_native.py",
        ROOT / "tools/shared_rank_one_wang_hosted_entry.py",
        ROOT / "tools/export_shared_K3_connector_native_input.py",
        Path(__file__).resolve()]
    bindings = [pin(path) for path in dependencies]
    state = dict(schema="shared_K3_connector_terminal_finalizer_v1", pid=os.getpid(),
        started_at=datetime.now(timezone.utc).isoformat(), status="waiting_for_existing_exact_backup",
        observer=str(args.observer), deployment=bindings[0], bindings=bindings,
        native_jobs_submitted=0, accepted=False)
    with state_lock(args.output / "finalizer"):
        write_json(state_path, state)
        deadline = time.monotonic() + args.max_seconds
        while time.monotonic() < deadline:
            if any(pin(receipt["path"]) != receipt for receipt in bindings):
                raise ValueError("A bound finalization source or submitted identity changed")
            observer = read(args.observer)
            state.update(checked_at=datetime.now(timezone.utc).isoformat(),
                         observer_status=observer.get("status"), native_status=observer.get("task_status"))
            if observer.get("status") in {"operational_wait_ended", "observation_retry_pending"}:
                state["status"] = "waiting_for_existing_exact_backup"
            try:
                inventory = terminal_inventory(observer, args.deployment)
            except ValueError as error:
                state.update(status="terminal_review_required", error=str(error))
                write_json(state_path, state)
                return 1
            write_json(state_path, state)
            if inventory is not None:
                result = args.output / "verified_01"
                state.update(status="collecting_complete_native_bank", terminal_inventory=inventory)
                write_json(state_path, state)
                command = [str(args.numerical_python), "-B", str(collector),
                    "--base-repo", str(args.base_repo), "--deployment", str(args.deployment),
                    "--inventory", inventory["path"], "--output", str(result)]
                with (args.output / "collection_01.log").open("x", encoding="utf-8") as stream:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                    state.update(collector_pid=process.pid, collector_command=command)
                    write_json(state_path, state)
                    try:
                        state["collector_exit_code"] = process.wait(timeout=1800)
                    except subprocess.TimeoutExpired:
                        state["collector_exit_code"] = None
                        state["status"] = "collector_liveness_unresolved"
                        write_json(state_path, state)
                        return 1
                bank_path = result / "verified_bank.json"
                if state["collector_exit_code"] == 0 and bank_path.is_file():
                    bank = read(bank_path)
                    bank_inventory = bank.get("inventory", {})
                    if (bank.get("schema") != "shared_K3_connector_verified_native_bank_v1"
                            or bank.get("deployment") != bindings[0]
                            or bank_inventory.get("sha256") != inventory["sha256"]
                            or Path(bank_inventory.get("path", "")).resolve() != Path(inventory["path"]).resolve()
                            or bank.get("accepted") is not False):
                        raise ValueError("Collector returned a foreign or unaccepted identity record")
                    state.update(status="native_bank_collected", bank=pin(bank_path))
                else:
                    state["status"] = "collector_failure_preserved_requires_review"
                state["finished_at"] = datetime.now(timezone.utc).isoformat()
                write_json(state_path, state)
                return 0 if state["status"] == "native_bank_collected" else 1
            time.sleep(60)
        state.update(status="operational_wait_ended", finished_at=datetime.now(timezone.utc).isoformat())
        write_json(state_path, state)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deployment", "observer", "output", "base-repo", "numerical-python"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=43200)
    args = parser.parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
