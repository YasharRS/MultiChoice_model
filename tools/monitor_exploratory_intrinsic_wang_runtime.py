"""Observer-only view of historical active-job storage inventory snapshots.

The complete immutable exploratory preparation bytes remain SHA-bound. Only
storage.active_jobs[*].inventories records a point-in-time budget observation
of OTHER jobs; its live observer may legitimately update that inventory. All
other preparation fields, scientific pins and executable sources stay strict.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
LEGACY_SOURCE = ROOT/"tools/monitor_exploratory_intrinsic_wang.py"
LEGACY_SHA256 = "7f81e6ab8cf45a310c24cf72b47e4ba9582b099e1c549cc08f94fd46f636662f"
RUNTIME_SHA256 = "91c9f1cbb170581a1fc7db0b514e620e042f59473476965f4761b60d80ae9352"
PREPARATION_SCHEMA = "exploratory_filtered_wang_local_preparation_v1"
CONFIGURED_PIN_ROOTS = ()


class StorageSnapshotAdmissionError(RuntimeError):
    """Fail outside the legacy parser's non-JSON ValueError fallback."""


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


if _sha_bytes(LEGACY_SOURCE.read_bytes()) != LEGACY_SHA256:
    raise ValueError("Sealed exploratory observer changed")
_spec = importlib.util.spec_from_file_location("_exploratory_runtime_sealed_observer", LEGACY_SOURCE)
_legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_legacy)
_runtime = _legacy._runtime
require = _legacy.require
load_plan = _legacy.load_plan
read_bytes, sha = _runtime.read_bytes, _runtime.sha


def _pin_shape(receipt):
    require(isinstance(receipt, dict) and isinstance(receipt.get("path"), str)
            and isinstance(receipt.get("sha256"), str) and re.fullmatch(r"[a-f0-9]{64}", receipt["sha256"])
            and set(receipt) <= {"path", "sha256", "bytes"}, "Exact operational inventory pin required")
    require(Path(receipt["path"]).is_absolute(), "Operational snapshot pins must identify explicit absolute files")


def _preparation_view(path, data, expected, current_deployments):
    """Return a walk-only view; the resolver hashes original bytes separately."""
    require(_sha_bytes(data) == expected["sha256"], "Immutable exploratory preparation changed")
    value = json.loads(data.decode("utf-8-sig"))
    require(value.get("schema") == PREPARATION_SCHEMA, "Storage snapshot exception is exploratory-preparation-only")
    result = deepcopy(value)
    storage = result.get("storage")
    require(isinstance(storage, dict) and isinstance(storage.get("active_jobs", []), list), "Registered storage budget structure required")
    provenance = []
    for index, active in enumerate(storage.get("active_jobs", [])):
        require(isinstance(active, dict), "Registered active-job budget row required")
        receipts = active.get("inventories", [])
        require(isinstance(receipts, list), "Active-job budget inventory snapshots must be a list")
        if not receipts:
            continue
        deployment = active["deployment"]
        _pin_shape(deployment)
        deployment_path = Path(deployment["path"]).resolve()
        require(deployment_path not in current_deployments,
                "Current observed job inventories are scientific/backup dependencies, not historical OTHER-job snapshots")
        deployment_bytes = read_bytes(deployment_path)
        require(_sha_bytes(deployment_bytes) == deployment["sha256"], "Historical active deployment identity changed")
        doc = json.loads(deployment_bytes.decode("utf-8-sig"))
        require(doc.get("schema") == "wang_accuracy_dt_private_deployment_v1"
                and isinstance(doc.get("job", {}).get("kernel_slug"), str), "A known exact active deployment is required")
        slug = doc["job"]["kernel_slug"].split("/")[-1]
        require(slug and slug not in (".", "..") and "/" not in slug and "\\" not in slug,
                "A concrete active notebook slug is required")
        inventory_path = deployment_path.parent/"artifact_inventory"/(slug+".json")
        for receipt in receipts:
            _pin_shape(receipt)
            require(Path(receipt["path"]).resolve() == inventory_path.resolve(),
                    "Only the exact OTHER-job operational artifact inventory may be a storage snapshot")
        provenance.append(dict(preparation=dict(path=str(Path(path).resolve()), sha256=expected["sha256"]),
            field=f"storage.active_jobs[{index}].inventories", original_snapshot_pins=deepcopy(receipts),
            active_deployment=deepcopy(deployment),
            meaning="Historical budget observation; live inventory updates are expected. Not a current scientific, cache, validation or cost dependency.",
            immutable_preparation_bytes_still_bound=True, active_deployment_and_other_fields_still_traversed=True))
        active["inventories"] = []
    return json.dumps(result, ensure_ascii=False, allow_nan=False).encode(), provenance


def source_paths(base_repo):
    return sorted({*map(Path, _legacy.source_paths(base_repo)), Path(__file__).resolve()}, key=str)


def bindings(args, jobs):
    require(sha(LEGACY_SOURCE) == LEGACY_SHA256
            and sha(ROOT/"tools/monitor_intrinsic_filtered_wang_runtime.py") == RUNTIME_SHA256,
            "Reviewed observer/runtime sources changed")
    if not hasattr(args, "pin_roots"):
        args.pin_roots = CONFIGURED_PIN_ROOTS
    preparations = {Path(job["local_preparation"]["path"]).resolve():job["local_preparation"] for job in jobs}
    current_deployments = {Path(job["deployment"]["path"]).resolve() for job in jobs}
    snapshots = []
    def walk_bytes(path):
        data = read_bytes(path)
        path = Path(path).resolve()
        if path not in preparations:
            return data
        try:
            view, provenance = _preparation_view(path, data, preparations[path], current_deployments)
        except (ValueError, UnicodeError, KeyError, TypeError) as error:
            # The sealed walker treats ValueError as an opaque non-JSON file.
            # Admission failures must instead stop before any scientific walk.
            raise StorageSnapshotAdmissionError(str(error)) from error
        snapshots.extend(provenance)
        return view
    namespace = dict(vars(_runtime), source_paths=source_paths, read_bytes=walk_bytes)
    resolver = FunctionType(_runtime.bindings.__code__, namespace, "exploratory_operational_snapshot_bindings")
    namespace["bindings"] = resolver
    transport = [dict(job, bridge_lock=job["working_reference"]) for job in jobs]
    result = resolver(args, transport)
    for path, expected in preparations.items():
        require(result[str(path)] == expected["sha256"], "Complete original preparation bytes must remain bound")
    bindings.last_resolution = dict(resolver.last_resolution,
        observer_runtime_adapter=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        operational_storage_snapshot_boundaries=snapshots,
        exact_excluded_field="exploratory preparation.storage.active_jobs[*].inventories only",
        numerical_admission_and_collector_and_optimizer_unchanged=True)
    return result


def run(args):
    _legacy.bindings = bindings
    return _legacy.run(args)


def __getattr__(name):
    return getattr(_legacy, name)


def main():
    global CONFIGURED_PIN_ROOTS
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pin-root", action="append", type=Path, default=[])
    extra, remaining = parser.parse_known_args()
    CONFIGURED_PIN_ROOTS = tuple(extra.pin_root)
    sys.argv = [sys.argv[0], *remaining]
    _legacy.bindings = bindings
    _legacy.main()


if __name__ == "__main__":
    main()
