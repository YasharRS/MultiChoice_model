"""Observe and preserve one explicitly pinned private sized Wang notebook version."""

from argparse import ArgumentParser
from datetime import timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

from tools.kaggle_parallel_vision import TERMINAL, error_info, notebook_fingerprint, safe_message, state_lock, write_json
from tools.vision_artifacts import _io_path
from tools.watch_continuous_wang_hosted import REF, bind, now, parse_time, read, read_log_signals, require
from tools.watch_kaggle_vision import hosted_wang_cost


MANIFEST_SCHEMA = "sized_wang_hosted_exact_pins_v1"
STATUS_SCHEMA = "sized_wang_hosted_watch_v1"
TERMINAL_SCHEMA = "sized_wang_hosted_terminal_preservation_v1"
TASKS = {"3class": 3000, "4class": 4000}
HEX = re.compile(r"[0-9a-f]{64}")
RETRY_SECONDS = 180
POLL_SECONDS = 45
PRIORITY_NAMES = (
    "wang_fit/source_identity.json", "wang_fit/progress.json", "wang_fit/optimization/checkpoint.json",
    "wang_fit/center_reference.json", "wang_fit/center_refusal.json", "wang_fit/paused_checkpoint.json",
    "wang_fit/final_result.json", "wang_fit/release_sha256.json", "wang_fit/optimized_wang_parameters.json",
)


def one(*args, **kwargs):
    from tools.backup_vision_outputs import one as backup

    return backup(*args, **kwargs)


def bound(receipt):
    require(bind(receipt["path"]) == receipt, "A sealed observer input changed")
    return read(receipt["path"])


def load_pin(manifest_path, task):
    manifest = bind(manifest_path)
    document = bound(manifest)
    require(document["schema"] == MANIFEST_SCHEMA and document["pins"].keys() <= TASKS.keys()
            and task in document["pins"], "Use an explicit exact pin for this sized task")
    handoff_ref = document["handoff"]
    handoff = bound(handoff_ref)
    require(handoff["schema"] == "sized_wang_full_fit_handoff_v1", "Use the sealed sized notebook handoff")
    item = handoff["tasks"][task]
    geometry = item["geometry"]
    entry = document["pins"][task]
    ref, owner, profile = (entry[name] for name in ("ref", "owner", "profile"))
    dataset_record = entry["dataset"]
    require(isinstance(dataset_record, dict) and dataset_record.get("version") == 1
            and dataset_record.get("is_private") is True, "The exact pinned input dataset must be private v1")
    dataset = dataset_record["ref"]
    assigned_profile = "personal" if owner == "yasharrshahir" else owner
    require(REF.fullmatch(ref) and ref.split("/")[0] == owner and profile == assigned_profile
            and type(entry["version"]) is int and entry["version"] > 0 and entry["private_gpu"] is True
            and REF.fullmatch(dataset), "The saved notebook must bind its private exact version and isolated account")
    physical = dict(geometry)
    fingerprint = physical.pop("geometry_sha256")
    require(geometry["schema"] == "sized_wang_native_geometry_v1" and geometry["task"] == task
            and geometry["total_neurons"] == TASKS[task]
            and sha256(json.dumps(physical, sort_keys=True, allow_nan=False).encode()).hexdigest() == fingerprint,
            "Handoff does not bind the exact sized geometry")
    notebook, capsule = item["notebook"], item["input_capsule"]
    require(bind(notebook["path"]) == notebook and bind(capsule["path"]) == capsule
            and notebook_fingerprint(Path(notebook["path"]).read_text(encoding="utf-8")) == entry["source_fingerprint"],
            "The pin does not attest the same sized notebook source")
    require(item["input_dataset"]["is_private"] is True and item["input_dataset"]["version"] == 1,
            "Original sized source must use its exact private input")
    copied_input = None
    if dataset != item["input_dataset"]["ref"]:
        copied_input = bind(Path(manifest["path"]).with_name(f"input_{task}.json"))
        staged = bound(copied_input)
        plan = staged["plan"]
        remote = staged["remote"]
        require(staged["schema"] == "continuous_wang_hosted_input_stage_v1" and staged["status"] == "verified_private_v1"
                and plan["task"] == task and plan["account"] == owner and plan["profile"] == profile
                and plan["handoff"] == handoff_ref and plan["source"] == capsule and plan["private"] is True
                and plan["dataset"] == remote["dataset"] == dataset and remote["version"] == 1
                and remote["is_private"] is True and remote["files"] == 1
                and plan["file"] == staged["readback"] and staged["readback"]["sha256"] == capsule["sha256"],
                "The isolated dataset copy does not match the exact frozen capsule")
    objective = handoff["objective"]
    require(all(HEX.fullmatch(value) for value in (item["incarnation"], objective["sha256"], capsule["sha256"])),
            "Sized task has no immutable package and objective identity")
    return dict(schema=MANIFEST_SCHEMA, manifest=manifest, handoff=handoff_ref, task=task, owner=owner, profile=profile,
                ref=ref, version=entry["version"], dataset=dataset, source_fingerprint=entry["source_fingerprint"],
                input_capsule_sha256=capsule["sha256"], private_gpu=True, package_sha256=item["incarnation"],
                objective=objective["sha256"], total_neurons=geometry["total_neurons"], geometry_sha256=fingerprint,
                copied_input_receipt=copied_input)


def inventory_identity(inventory, pin):
    require(inventory["schema"] == "vision_artifact_inventory_v1" and inventory["job"] == f"sized-{pin['task']}"
            and inventory["account"] == pin["owner"] and inventory["ref"] == pin["ref"]
            and inventory["version_number"] == pin["version"]
            and inventory["listing_source"] == "exact_version_session_outputs",
            "Observation tried to mix two different notebook identities")


def scoped_receipt(path, output):
    path = Path(path).resolve(strict=True)
    require(path.is_relative_to(output), "Watched artifact escaped this exact-version directory")
    return bind(path)


def log_signals(inventory, output, pin):
    gpu, _ = read_log_signals(inventory, output, pin["task"], pin["ref"], pin["version"])
    live = inventory.get("live_log_backup", {})
    manifest = live.get("manifest_path")
    if not manifest:
        return gpu, [], None
    value = bound(scoped_receipt(manifest, output))
    if (value.get("schema") != "vision_live_log_backup_v1" or value.get("source") != "kaggle_exact_version_log_stream"
            or value.get("ref") != pin["ref"] or value.get("version_number") != pin["version"]
            or len(value["events"]) != live.get("events")):
        return [], [], None
    scores, center = [], None
    for event in value["events"]:
        for line in event["data"].splitlines():
            if not line.startswith("{") or len(line) > 2048:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if (not isinstance(row, dict) or row.get("task") != pin["task"]
                    or type(row.get("total_neurons")) is not int or row["total_neurons"] != pin["total_neurons"]):
                continue
            if (row.get("status") == "sized_center_R10_measured" and type(row.get("J")) in (int, float)
                    and math.isfinite(row["J"]) and row["J"] >= 0.):
                center = {"J": row["J"], "repeats": 10, "independent_review": False}
            elif (measured := hosted_wang_cost({key: item for key, item in row.items()
                                                if key != "total_neurons"})) is not None:
                if measured not in scores:
                    scores.append(measured)
    return gpu, scores[-40:], center


def local_receipt(entry, output):
    # The lower-level inventory uses the Windows long-path adapter for retained bytes.
    path = Path(entry["local_path"]).resolve()
    require(path.is_relative_to(output)
            and entry["backup_status"] in ("downloaded", "verified"), "Missing scoped backup artifact")
    physical = _io_path(path)
    with physical.open("rb") as stream:
        from hashlib import file_digest
        digest = file_digest(stream, "sha256").hexdigest()
    require(digest == entry["sha256"] and physical.stat().st_size == entry["downloaded_bytes"],
            "Published checkpoint file differs from its verified backup")
    return dict(path=str(path), sha256=digest)


def checkpoint_artifacts(inventory, output, pin):
    files = {item["name"]: item for item in inventory["files"] if item["currently_published"]}
    require(len(files) == len(inventory["files"]), "Terminal archive contains noncanonical or duplicate entries")
    name = "wang_fit/source_identity.json"
    if name not in files:
        return dict(identity=None, optimizer=None, sized_center=None, native_progress_present=False)
    source = local_receipt(files[name], output)
    code = read(_io_path(Path(source["path"])))
    keys = ("task", "total_neurons", "geometry_sha256", "package_sha256", "objective")
    require(all(code.get(key) == pin[key] for key in keys),
            "Published scientific checkpoint has a different geometry or capsule")
    references = {}
    for label, name in (("optimizer", "wang_fit/optimization/checkpoint.json"),
                        ("sized_center", "wang_fit/center_reference.json")):
        references[label] = local_receipt(files[name], output) if name in files else None
    if references["optimizer"]:
        checkpoint = read(_io_path(Path(references["optimizer"]["path"])))
        require(checkpoint["schema"] == "final_wang_hosted_continuous_v1" and checkpoint["task"] == pin["task"]
                and checkpoint["incarnation"] == pin["package_sha256"], "Optimizer checkpoint belongs to another task")
    if references["sized_center"]:
        center = read(_io_path(Path(references["sized_center"]["path"])))
        require(center["schema"] == "sized_wang_measured_reference_v1" and center["identity"] == code,
                "Sized center checkpoint does not bind the exact input")
    has_native = any(name.startswith("wang_fit/native/trials/") for name in files)
    return dict(identity=source, **references, native_progress_present=has_native)


def log_receipts(inventory, output, pin):
    result = {}
    for label, item in (("live", inventory.get("live_log_backup", {})), ("published", inventory.get("log_backup", {}))):
        if not item.get("local_path"):
            continue
        receipt = scoped_receipt(item["local_path"], output)
        require(item["sha256"] == receipt["sha256"], "Preserved kernel log changed")
        result[label] = receipt
    live = inventory.get("live_log_backup", {})
    if live.get("manifest_path"):
        receipt = scoped_receipt(live["manifest_path"], output)
        events = bound(receipt)
        require(events["source"] == "kaggle_exact_version_log_stream" and events["ref"] == pin["ref"]
                and events["version_number"] == pin["version"], "Live log proof changed its notebook version")
        result["live_manifest"] = receipt
    return result


def seal_terminal(pin, output, inventory):
    state = inventory["session_status"]
    preserved = inventory["backup_complete"] is True and inventory["downloaded_files"] == inventory["available_files"] > 0
    empty_cancel = (state == "CANCEL_ACKNOWLEDGED" and inventory["status"] == "no_outputs"
                    and inventory["available_files"] == inventory["downloaded_files"] == 0)
    if state not in TERMINAL or inventory["listing_stale"] is not False or not (preserved or empty_cancel):
        return None
    path = Path(inventory["inventory_path"]).resolve(strict=True)
    require(path.is_relative_to(output), "Exact-version inventory escaped its watch directory")
    raw = path.read_bytes()
    require(json.loads(raw) == inventory, "Exact terminal inventory changed during sealing")
    destination = output / f"terminal_inventory_{sha256(raw).hexdigest()}.json"
    if destination.exists():
        require(destination.read_bytes() == raw, "A sealed inventory changed")
    else:
        with destination.open("xb") as stream:
            stream.write(raw)
    checkpoint = checkpoint_artifacts(inventory, output, pin) if preserved else None
    terminal = output / "terminal_receipt.json"
    document = dict(schema=TERMINAL_SCHEMA, pin=pin, remote_terminal_status=state,
                    inventory=bind(destination), artifacts_complete=preserved, file_count=inventory["downloaded_files"],
                    logs=log_receipts(inventory, output, pin), checkpoint=checkpoint,
                    scientific_acceptance_verified=False, checkpoint_independently_verified=False)
    write_json(terminal, document)
    return bind(terminal)


def terminal_snapshot(path, pin):
    fingerprint = bind(path)
    row = bound(fingerprint)
    require(row["schema"] == TERMINAL_SCHEMA and row["pin"] == pin, "Saved terminal proof belongs to another run")
    inventory_identity(bound(row["inventory"]), pin)
    for record in row["logs"].values():
        require(bind(record["path"]) == record, "A saved terminal log no longer verifies")
    return row, fingerprint


def record_status(output, pin):
    path = output / "status.json"
    previous = read(path) if path.is_file() else {}
    require(not previous or previous["schema"] == STATUS_SCHEMA and previous["pin"] == pin,
            "Use a fresh watch directory for another exact version")
    terminal = output / "terminal_receipt.json"
    if terminal.is_file():
        done, fingerprint = terminal_snapshot(terminal, pin)
        state = dict(previous, schema=STATUS_SCHEMA, pin=pin, status=done["remote_terminal_status"], gpu_fresh=False,
                     terminal=fingerprint, retry_not_before=None)
        write_json(path, state)
        return state
    retry_at = parse_time(previous.get("retry_not_before"))
    if retry_at is not None and now() < retry_at:
        return previous
    job = dict(job=f"sized-{pin['task']}", task=pin["task"], account=pin["owner"], profile=pin["profile"],
               kernel_slug=pin["ref"], expected_version_number=pin["version"])
    remote = dict(ref=pin["ref"], version_number=pin["version"])
    state = dict(schema=STATUS_SCHEMA, pin=pin, observed_at=now().isoformat(), status="observation_blocked",
                 gpu_samples=[], gpu_fresh=False, provisional_scores=[], provisional_center=None, terminal=None,
                 actor={key: pin[key] for key in ("ref", "version", "owner", "profile", "task", "total_neurons")},
                 scientific_acceptance_verified=False)
    try:
        inventory = one(job, remote, output, canonical_outputs_only=True, priority_names=PRIORITY_NAMES)
        inventory_identity(inventory, pin)
        gpu, scores, center = log_signals(inventory, output, pin)
        status = "READ_ERROR" if inventory["status"] == "read_error" else inventory["session_status"]
        timestamp = parse_time(gpu[-1]["measured_at"]) if gpu else None
        state.update(status=status, observed_at=inventory["checked_at"], gpu_samples=gpu, provisional_scores=scores,
                     provisional_center=center, gpu_fresh=bool(status == "RUNNING" and timestamp
                         and 0 <= (now() - timestamp).total_seconds() <= 90),
                     artifact_inventory={key: inventory.get(key) for key in
                         ("session_status", "status", "available_files", "downloaded_files", "downloaded_bytes",
                          "backup_complete", "listing_stale")},
                     terminal=seal_terminal(pin, output, inventory), observation_error=inventory.get("error"))
    except Exception as exc:
        state["observation_error"] = error_info(exc)
    error = state.get("observation_error") or {}
    if error.get("http") == 429:
        wait = error.get("retry_after_seconds", RETRY_SECONDS)
        if type(wait) is not int or wait < 0:
            wait = RETRY_SECONDS
        state["retry_not_before"] = (now() + timedelta(seconds=max(wait, POLL_SECONDS))).isoformat()
    else:
        state["retry_not_before"] = None
    if error.get("message"):
        error["message"] = safe_message(error["message"])
    write_json(path, state)
    return state


def run(manifest, task, output, *, watch=False):
    pin = load_pin(manifest, task)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = sha256(f"{pin['ref']}@v{pin['version']}".encode()).hexdigest()[:20]
    with state_lock(Path(pin["handoff"]["path"]).parent / "sized_watch_locks" / lock), state_lock(output / "status.json"):
        last = None
        while True:
            state = record_status(output, pin)
            key = (state["status"], state.get("artifact_inventory"), state.get("gpu_samples"),
                   state.get("provisional_center"), state.get("provisional_scores"), state.get("terminal"))
            if key != last:
                print(json.dumps(state, ensure_ascii=False), flush=True)
            if not watch or state["terminal"] is not None:
                return state
            last = key
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    run(**vars(parser.parse_args()))
