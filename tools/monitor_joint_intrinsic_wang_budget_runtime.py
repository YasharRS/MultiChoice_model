"""Observe one submitted joint R1 with the sealed K3/W0 numerical pipeline.

Use --family K3 or W0 plus the unchanged monitor arguments. Only reconciliation
execution-scan witnesses become opaque exact-byte pins; scientific ancestry and
the reviewed historical storage boundary remain unchanged. No submission API.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    "monitor_intrinsic_filtered_wang_budget_runtime.py": "70328423a32f2aaac1abf9c084e478dcc72be1c4195812e323775f05a401ce78",
    "monitor_exploratory_intrinsic_wang_budget_runtime.py": "368b70c3db8504ef479b570f92237fff9e95e44e257f87631aa77d549ceab096",
}
RECONCILIATION_SCHEMA = "joint_intrinsic_terminal_reconciliation_v1"
CONFIGURED_PIN_ROOTS = ()


def verify_sources():
    for name, expected in FROZEN.items():
        if hashlib.sha256((ROOT/"tools"/name).read_bytes()).hexdigest() != expected:
            raise ValueError("Reviewed observer dependency changed: "+name)


def _load(name):
    path = ROOT/"tools"/name
    spec = importlib.util.spec_from_file_location("_joint_observer_"+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_sources()
_budget = _load("monitor_intrinsic_filtered_wang_budget_runtime.py")
_exploratory = _load("monitor_exploratory_intrinsic_wang_budget_runtime.py")
_runtime = _budget._runtime
require, sha = _budget.require, _budget.sha

BOUNDARY = '''        if isinstance(value, dict) and value.get("schema") == RECONCILIATION_SCHEMA:
            scan = value.get("execution_scan")
            _legacy.require(isinstance(scan, dict) and isinstance(scan.get("files"), list),
                "Joint reconciliation requires an explicit execution-scan witness list")
            witnesses = []
            for receipt in scan["files"]:
                _legacy.require(isinstance(receipt, dict) and set(receipt) <= {"path", "sha256", "bytes"},
                    "Execution-scan witnesses must be exact path/SHA pins only")
                for resolved in resolve_pin(receipt, path, roots):
                    add(resolved, receipt["sha256"], recurse=False)
                    witnesses.append(dict(path=str(resolved), sha256=receipt["sha256"]))
            boundaries.append(dict(path=key, sha256=actual, schema=value["schema"],
                field="execution_scan.files", witness_pins=witnesses,
                reason="Scoped submission-search witnesses are byte evidence, including deliberately invalid test fixtures; they are not scientific ancestry. Any independent positive path still recurses normally.",
                container_bytes_frozen=True, witness_bytes_frozen=True,
                all_other_reconciliation_fields_recurse=True))
            value = dict(value, execution_scan={name: child for name, child in scan.items() if name != "files"})
'''


def runtime_bindings_source(source=None):
    """Exactly one additive boundary; preserve every original walk/guard byte."""
    source = inspect.getsource(_runtime.bindings) if source is None else source
    marker = "        def walk(item):\n"
    require(source.count(marker) == 1, "Reviewed exact dependency-walk boundary changed")
    return source.replace(marker, BOUNDARY+marker, 1)


def source_paths(base_repo):
    return sorted({*map(Path, _budget.source_paths(base_repo)),
        *map(Path, _exploratory.source_paths(base_repo)), Path(__file__).resolve()}, key=str)


def bindings(args, jobs):
    verify_sources()
    if not hasattr(args, "pin_roots"):
        args.pin_roots = CONFIGURED_PIN_ROOTS
    tasks = {job.get("task") for job in jobs}
    require(tasks in ({"3class"}, {"4class"}), "One exact submitted K3 or W0 family per controller")
    source = runtime_bindings_source()
    namespace = dict(vars(_runtime), RECONCILIATION_SCHEMA=RECONCILIATION_SCHEMA)
    exec(compile(source, __file__+"::exact_witness_boundary", "exec"), namespace)
    # The reviewed budget resolver copies this function's code into its own
    # isolated transport namespace. It receives the extra schema constant there.
    proxy = SimpleNamespace(**vars(_runtime))
    proxy.bindings = namespace["bindings"]
    proxy.RECONCILIATION_SCHEMA = RECONCILIATION_SCHEMA
    budget_namespace = dict(vars(_budget), _runtime=proxy, source_paths=source_paths)
    function = FunctionType(_budget.bindings.__code__, budget_namespace, "joint_typed_budget_bindings")
    budget_namespace["bindings"] = function
    transport = [dict(job, bridge_lock=job["working_reference"]) for job in jobs] if tasks == {"3class"} else jobs
    result = function(args, transport)
    bindings.last_resolution = dict(function.last_resolution,
        joint_reconciliation_runtime_adapter=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        exact_witness_boundary="joint_intrinsic_terminal_reconciliation_v1.execution_scan.files",
        witness_bytes_pinned_without_transitive_parse=True,
        numerical_admission_and_collector_and_optimizer_unchanged=True)
    return result


def _pipeline(family):
    require(family in ("K3", "W0"), "Choose the exact K3 or W0 family")
    return _exploratory._pipeline if family == "K3" else _budget._legacy


def load_plan(plan_path, prepared_path):
    value = _runtime.json.loads(_runtime.read_bytes(plan_path).decode("utf-8-sig"))
    family = {"exploratory_intrinsic_wang_monitor_plan_v1": "K3",
              "intrinsic_filtered_wang_monitor_plan_v1": "W0"}.get(value.get("schema"))
    return _pipeline(family).load_plan(plan_path, prepared_path)


def __getattr__(name):
    return getattr(_budget._legacy, name)


def main():
    global CONFIGURED_PIN_ROOTS
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--family", choices=("K3", "W0"), required=True)
    parser.add_argument("--pin-root", action="append", type=Path, default=[])
    extra, remaining = parser.parse_known_args()
    pipeline = _pipeline(extra.family)
    previous_bindings, previous_argv, previous_roots = pipeline.bindings, sys.argv, CONFIGURED_PIN_ROOTS
    try:
        CONFIGURED_PIN_ROOTS = tuple(extra.pin_root)
        pipeline.bindings = bindings
        sys.argv = [sys.argv[0], *remaining]
        pipeline.main()
    finally:
        pipeline.bindings, sys.argv, CONFIGURED_PIN_ROOTS = previous_bindings, previous_argv, previous_roots


if __name__ == "__main__":
    main()
