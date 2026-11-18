"""Reviewed joint observer plus OTHER adaptive-job storage snapshots only.

Use --family K3/W0 and the unchanged monitor arguments. The original preparation
bytes remain bound; only historical storage.active_inventory_receipts cease to
be scientific ancestry. Current-job inventories and every other pin stay strict.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BASE_SOURCE = ROOT/"tools/monitor_joint_intrinsic_wang_budget_runtime.py"
BASE_SHA256 = "5c539c95681d7058a0e53c3a8f11c8c0785dfed763d177d9738987407d7c7418"
ADAPTIVE_SCHEMA = "adaptive_filtered_wang_local_preparation_v1"
CONFIGURED_PIN_ROOTS = ()


def verify_source():
    if hashlib.sha256(BASE_SOURCE.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("Reviewed joint observer runtime changed")


verify_source()
_spec = importlib.util.spec_from_file_location("_cross_stage_sealed_joint_runtime", BASE_SOURCE)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
require, read_bytes, sha = base.require, base._runtime.read_bytes, base.sha
_pin_shape = base._budget._budget._pin_shape
load_plan = base.load_plan


def _other_deployment(path, current_deployments):
    path = Path(path).resolve()
    require(path not in current_deployments, "Current observed job inventories cannot become historical snapshots")
    raw = read_bytes(path)
    doc = json.loads(raw.decode("utf-8-sig"))
    job, submission = doc.get("job", {}), doc.get("submission", {})
    ref = job.get("kernel_slug", "")
    require(doc.get("schema") == "wang_accuracy_dt_private_deployment_v1" and doc.get("status") == "exact_private_v1"
            and isinstance(ref, str) and ref.count("/") == 1
            and ref.split("/")[0] == job.get("account") and ref.split("/")[1] == job.get("job")
            and type(submission.get("version_number")) is int and submission["version_number"] == 1
            and job.get("expected_version_number") == 1 and submission.get("ref") == ref,
            "Snapshot must belong to a concrete OTHER exact private v1 deployment")
    return doc, dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())


def _adaptive_preparation_view(path, data, expected, current_deployments):
    require(hashlib.sha256(data).hexdigest() == expected["sha256"]
            and ("bytes" not in expected or len(data) == expected["bytes"]),
            "Immutable OTHER adaptive preparation changed")
    path = Path(path).resolve()
    value = json.loads(data.decode("utf-8-sig"))
    require(path.name == "local_preparation.json" and value.get("schema") == ADAPTIVE_SCHEMA,
            "Only exact OTHER adaptive local preparations have this storage boundary")
    owner_doc, owner_pin = _other_deployment(path.with_name("deployment.json"), current_deployments)
    binding = value.get("execution_binding", {})
    require(binding.get("schema") == "adaptive_filtered_wang_execution_binding_v1"
            and binding.get("ref") == owner_doc["job"]["kernel_slug"] and binding.get("version_number") == 1
            and binding.get("native_request_sha256") == owner_doc.get("request_content_sha256"),
            "OTHER adaptive preparation must match its exact private deployment")
    result = deepcopy(value)
    storage = result.get("storage")
    require(isinstance(storage, dict) and isinstance(storage.get("active_inventory_receipts", []), list),
            "Adaptive storage inventory receipts must be a list")
    receipts = storage.get("active_inventory_receipts", [])
    deployments = {owner_pin["path"]: owner_pin}
    for receipt in receipts:
        _pin_shape(receipt)
        inventory_path = Path(receipt["path"]).resolve()
        require(inventory_path.parent.name == "artifact_inventory" and inventory_path.suffix == ".json",
                "Only exact OTHER-job operational artifact inventories may be snapshots")
        deployment_path = inventory_path.parent.parent/"deployment.json"
        doc, deployment_pin = _other_deployment(deployment_path, current_deployments)
        job, ref = doc["job"], doc["job"]["kernel_slug"]
        require(inventory_path.name == ref.split("/")[1]+".json", "Exact OTHER inventory filename required")
        inventory = json.loads(read_bytes(inventory_path).decode("utf-8-sig"))
        require(inventory.get("schema") == "vision_artifact_inventory_v1" and inventory.get("ref") == ref
                and inventory.get("account") == job["account"]
                and type(inventory.get("version_number")) is int and inventory["version_number"] == 1,
                "Current inventory identity differs from its OTHER job")
        deployments[deployment_pin["path"]] = deployment_pin
    storage["active_inventory_receipts"] = []
    provenance = [] if not receipts else [dict(preparation=dict(path=str(path), sha256=expected["sha256"]),
        schema=ADAPTIVE_SCHEMA, field="storage.active_inventory_receipts",
        original_snapshot_pins=deepcopy(receipts), guard_deployments=list(deployments.values()),
        immutable_preparation_bytes_still_bound=True, all_other_fields_still_traversed=True,
        meaning="Historical OTHER-job disk budget observations only; recorded snapshot hashes remain in the bound raw preparation. Current-job, science, validation, cache and cost dependencies are unchanged.")]
    return json.dumps(result, ensure_ascii=False, allow_nan=False).encode(), provenance


INSERTION = '''        if isinstance(value, dict) and value.get("schema") == ADAPTIVE_SCHEMA:
            try:
                require(path in expected and path.name == "local_preparation.json",
                        "An explicit original adaptive preparation pin is required")
                view, provenance = _adaptive_preparation_view(path, data, expected[path], current_deployments)
            except (ValueError, UnicodeError, KeyError, TypeError, OSError) as error:
                raise StorageSnapshotAdmissionError(str(error)) from error
            snapshots.extend(provenance)
            return view
'''


def budget_bindings_source(source=None):
    source = inspect.getsource(base._budget.bindings) if source is None else source
    marker = '        if not isinstance(value,dict) or value.get("schema") not in PREPARATION_SCHEMAS:\n'
    require(source.count(marker) == 1, "Reviewed typed-budget parse boundary changed")
    return source.replace(marker, INSERTION+marker, 1)


def source_paths(base_repo):
    return sorted({*map(Path, base.source_paths(base_repo)), Path(__file__).resolve()}, key=str)


def bindings(args, jobs):
    verify_source()
    namespace = dict(vars(base._budget), ADAPTIVE_SCHEMA=ADAPTIVE_SCHEMA,
                     _adaptive_preparation_view=_adaptive_preparation_view)
    exec(compile(budget_bindings_source(), __file__+"::OTHER_adaptive_budget", "exec"), namespace)
    proxy = SimpleNamespace(**vars(base._budget))
    proxy.bindings = namespace["bindings"]
    proxy.ADAPTIVE_SCHEMA = ADAPTIVE_SCHEMA
    proxy._adaptive_preparation_view = _adaptive_preparation_view
    joint_namespace = dict(vars(base), _budget=proxy, source_paths=source_paths,
                           CONFIGURED_PIN_ROOTS=CONFIGURED_PIN_ROOTS)
    function = FunctionType(base.bindings.__code__, joint_namespace, "cross_stage_joint_bindings")
    joint_namespace["bindings"] = function
    result = function(args, jobs)
    boundaries = function.last_resolution["operational_storage_snapshot_boundaries"]
    # Guard metadata read by the new boundary is itself frozen. These hashes
    # cannot suppress recursion if the same file is positive ancestry elsewhere.
    for boundary in boundaries:
        for receipt in boundary.get("guard_deployments", []):
            actual = sha(receipt["path"])
            require(actual == receipt["sha256"] and result.get(receipt["path"], actual) == actual,
                    "OTHER deployment changed during snapshot admission")
            result[receipt["path"]] = actual
    bindings.last_resolution = dict(function.last_resolution,
        cross_stage_runtime_adapter=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        additional_exact_excluded_field="OTHER adaptive local_preparation.storage.active_inventory_receipts",
        scientific_and_current_inventory_bindings_unchanged=True)
    return result


def __getattr__(name):
    return getattr(base, name)


def main():
    global CONFIGURED_PIN_ROOTS
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--family", choices=("K3", "W0"), required=True)
    parser.add_argument("--pin-root", action="append", type=Path, default=[])
    extra, remaining = parser.parse_known_args()
    pipeline = base._pipeline(extra.family)
    original = pipeline.bindings, sys.argv, CONFIGURED_PIN_ROOTS
    try:
        pipeline.bindings = bindings
        CONFIGURED_PIN_ROOTS = tuple(extra.pin_root)
        sys.argv = [sys.argv[0], *remaining]
        pipeline.main()
    finally:
        pipeline.bindings, sys.argv, CONFIGURED_PIN_ROOTS = original


if __name__ == "__main__":
    main()
