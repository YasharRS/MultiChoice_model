"""Exact intrinsic observer: retry demonstrated transient or HTTP429 stale live-log snapshots.

Only an append-only log advance during a typed transient listing failure loses
telemetry for that observation. Scientific admission, terminal preservation,
source bindings and the native job are unchanged. Use --family K3/W0 plus the
reviewed observer arguments; start in a fresh controller output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
BASE_SOURCE = ROOT/"tools/monitor_joint_intrinsic_wang_cross_stage_runtime.py"
BASE_SHA256 = "7f6761784da68f7e0ce31a2981a5c37cea40eb5216883341fefcc03fbd463638"
CONFIGURED_PIN_ROOTS = ()
TRANSIENT_TYPES = {"ReadTimeout", "ConnectTimeout", "Timeout", "ConnectionError"}
IDENTITY_ERROR = "Retained exact-version log identity changed"


def verify_source():
    if hashlib.sha256(BASE_SOURCE.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("Reviewed cross-stage observer runtime changed")


verify_source()
_spec = importlib.util.spec_from_file_location("_throttled_snapshot_cross_stage_runtime", BASE_SOURCE)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
require, read_bytes, sha = base.require, base.read_bytes, base.sha
load_plan = base.load_plan
_ORIGINAL_RETAINED_SIGNALS = base.base._budget._legacy.retained_signals


def _read(path):
    return json.loads(read_bytes(path).decode("utf-8-sig"))


def _stale_snapshot(watch, deployment):
    """A stale counter is allowed only when the original text prefix is exact."""
    deployment = Path(deployment).resolve()
    doc = _read(deployment)
    job, submission = doc["job"], doc["submission"]
    ref = job["kernel_slug"]
    require(doc["status"] == "exact_private_v1" and ref == submission["ref"] == watch["ref"]
            and type(submission["version_number"]) is int and submission["version_number"] == 1
            and type(watch["version"]) is int and watch["version"] == 1
            and watch["status"] == "RUNNING" and watch["backup_complete"] is False
            and watch["inventory_status"] == "read_error",
            "Stale telemetry retry requires the same running unfinished exact private v1")
    inventory_path = Path(watch["inventory"]).resolve()
    require(inventory_path == deployment.parent/"artifact_inventory"/(job["job"]+".json"),
            "Telemetry inventory escaped the exact submitted job")
    inventory = _read(inventory_path)
    error = inventory.get("error", {})
    require(inventory["schema"] == "vision_artifact_inventory_v1"
            and inventory["ref"] == ref and inventory["account"] == job["account"]
            and type(inventory["version_number"]) is int and inventory["version_number"] == 1
            and inventory["session_status"] == "RUNNING" and inventory["status"] == "read_error"
            and inventory["backup_complete"] is False and inventory["listing_stale"] is True
            and ((error.get("type") in TRANSIENT_TYPES and error.get("http") is None)
                 or (error.get("type") == "HTTPError" and error.get("http") == 429
                     and type(error.get("retry_after_seconds")) is int
                     and 0 <= error["retry_after_seconds"] <= 3600))
            and watch.get("backup_error") == error,
            "Only a typed transient stale unfinished listing can omit telemetry")
    entry = inventory["live_log_backup"]
    manifest_path, text_path = Path(entry["manifest_path"]).resolve(), Path(entry["local_path"]).resolve()
    require(manifest_path.is_relative_to(deployment.parent) and manifest_path.name == "live-log.json"
            and text_path == manifest_path.with_name("live-kernel.log")
            and entry["source"] == "kaggle_exact_version_log_stream" and entry["status"] == "captured",
            "Retained exact log paths/source differ")
    manifest_bytes = read_bytes(manifest_path)
    logs = json.loads(manifest_bytes.decode("utf-8-sig"))
    events, count = logs["events"], entry["events"]
    require(logs["schema"] == "vision_live_log_backup_v1"
            and logs["source"] == "kaggle_exact_version_log_stream" and logs["ref"] == ref
            and type(logs["version_number"]) is int and logs["version_number"] == 1
            and logs["status"] == "captured" and type(count) is int and count > 0
            and isinstance(events, list) and count < len(events) <= entry["max_events"] == logs["max_events"]
            and all(isinstance(e, dict) and isinstance(e.get("data"), str)
                    and e.get("stream_name") in {"stdout", "stderr"} for e in events),
            "Retained exact log must have only advanced by appending events")
    def text_bytes(rows):
        text = "\n".join(("[stderr] " if e["stream_name"] == "stderr" else "")+e["data"] for e in rows)+"\n"
        return text.replace("\n", os.linesep).encode("utf-8")
    prefix = text_bytes(events[:count])
    require(type(entry["bytes"]) is int and len(prefix) == entry["bytes"]
            and hashlib.sha256(prefix).hexdigest() == entry["sha256"]
            and read_bytes(text_path) == text_bytes(events),
            "Stale log prefix/text bytes do not match their retained hashes")
    return dict(gpu_fresh=False, gpu_telemetry=None, native_progress=None,
        telemetry_unavailable=dict(reason="append_only_log_advance_during_transient_listing_read_error",
            ref=ref, version=1, error_type=error["type"], inventory_events=count, retained_events=len(events),
            inventory_sha256=sha(inventory_path), manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            old_log_prefix_sha256=entry["sha256"], old_log_prefix_verified=True,
            no_data_or_technical_eligibility_or_cost_credit=True))


def retained_signals(watch, deployment):
    try:
        return _ORIGINAL_RETAINED_SIGNALS(watch, deployment)
    except ValueError as error:
        if str(error) != IDENTITY_ERROR:
            raise
        return _stale_snapshot(watch, deployment)


def source_paths(base_repo):
    return sorted({*map(Path, base.source_paths(base_repo)), Path(__file__).resolve()}, key=str)


def bindings(args, jobs):
    verify_source()
    namespace = dict(vars(base), source_paths=source_paths, CONFIGURED_PIN_ROOTS=CONFIGURED_PIN_ROOTS)
    function = FunctionType(base.bindings.__code__, namespace, "log_snapshot_bindings")
    namespace["bindings"] = function
    result = function(args, jobs)
    bindings.last_resolution = dict(function.last_resolution,
        transient_log_snapshot_runtime=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        all_scientific_and_current_inventory_bindings_unchanged=True)
    return result


def __getattr__(name):
    return getattr(base, name)


def main():
    global CONFIGURED_PIN_ROOTS
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--family", choices=("K3", "W0"), required=True)
    parser.add_argument("--pin-root", action="append", type=Path, default=[])
    extra, remaining = parser.parse_known_args()
    pipeline = base.base._pipeline(extra.family)
    previous = pipeline.bindings, pipeline.retained_signals, sys.argv, CONFIGURED_PIN_ROOTS
    try:
        pipeline.bindings, pipeline.retained_signals = bindings, retained_signals
        CONFIGURED_PIN_ROOTS = tuple(extra.pin_root)
        sys.argv = [sys.argv[0], *remaining]
        return pipeline.main()
    finally:
        pipeline.bindings, pipeline.retained_signals, sys.argv, CONFIGURED_PIN_ROOTS = previous


if __name__ == "__main__":
    main()
