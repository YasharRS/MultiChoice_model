"""W0 observer-only repair for typed historical active-job inventory budgets.

Original preparation bytes remain pinned. Only the already reviewed OTHER-job
storage inventory boundary is applied to the two exact preparation schemas,
including historical preparations reached recursively. No numerical changes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
LEGACY_SOURCE = ROOT/"tools/monitor_intrinsic_filtered_wang_runtime.py"
LEGACY_SHA256 = "91c9f1cbb170581a1fc7db0b514e620e042f59473476965f4761b60d80ae9352"
RUNTIME_SHA256 = LEGACY_SHA256
BUDGET_SOURCE = ROOT/"tools/monitor_exploratory_intrinsic_wang_runtime.py"
BUDGET_SHA256 = "6fc02ffea593065940adada51a6086ac66d7d2a442e787420f8b836ecca4b9bc"
PREPARATION_SCHEMA = "intrinsic_filtered_wang_local_preparation_v1"
PREPARATION_SCHEMAS = {PREPARATION_SCHEMA,"exploratory_filtered_wang_local_preparation_v1"}
CONFIGURED_PIN_ROOTS = ()


def _load(name,path,expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("Reviewed observer-only dependency changed: "+str(path))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_runtime=_load("_intrinsic_budget_runtime",LEGACY_SOURCE,LEGACY_SHA256)
_budget=_load("_intrinsic_budget_typed_helper",BUDGET_SOURCE,BUDGET_SHA256)
_legacy=_runtime._legacy
read_bytes,sha,require=_runtime.read_bytes,_runtime.sha,_legacy.require
load_plan=_runtime.load_plan
StorageSnapshotAdmissionError=_budget.StorageSnapshotAdmissionError


def _preparation_view(path,data,expected,current_deployments):
    value=json.loads(data.decode("utf-8-sig"))
    schema=value.get("schema") if isinstance(value,dict) else None
    require(schema in PREPARATION_SCHEMAS,"Only exact intrinsic/exploratory preparation schemas have the typed storage boundary")
    namespace=dict(vars(_budget),PREPARATION_SCHEMA=schema,read_bytes=read_bytes)
    helper=FunctionType(_budget._preparation_view.__code__,namespace,"typed_preparation_budget_view")
    return helper(path,data,expected,current_deployments)


def source_paths(base_repo):
    return sorted({*map(Path,_runtime.source_paths(base_repo)),*map(Path,_budget.source_paths(base_repo)),Path(__file__).resolve()},key=str)


def bindings(args,jobs):
    require(sha(LEGACY_SOURCE)==LEGACY_SHA256 and sha(BUDGET_SOURCE)==BUDGET_SHA256,
            "Reviewed runtime or typed storage helper changed")
    if not hasattr(args,"pin_roots"):
        args.pin_roots=CONFIGURED_PIN_ROOTS
    expected={Path(job["local_preparation"]["path"]).resolve():job["local_preparation"] for job in jobs}
    current_deployments={Path(job["deployment"]["path"]).resolve() for job in jobs}
    snapshots=[]
    def resolve(receipt,containing,roots):
        resolved=_runtime.resolve_pin(receipt,containing,roots)
        for path in resolved:
            path=Path(path).resolve()
            require(path not in expected or expected[path]["sha256"]==receipt["sha256"],"Conflicting pinned preparation ancestry")
            expected[path]=receipt
        return resolved
    def walk_bytes(path):
        data=read_bytes(path)
        path=Path(path).resolve()
        try:
            value=json.loads(data.decode("utf-8-sig"))
        except (ValueError,UnicodeError):
            return data
        if not isinstance(value,dict) or value.get("schema") not in PREPARATION_SCHEMAS:
            return data
        try:
            require(path in expected and path.name=="local_preparation.json",
                    "Typed preparation views require an explicit original immutable preparation pin")
            view,provenance=_preparation_view(path,data,expected[path],current_deployments)
        except (ValueError,UnicodeError,KeyError,TypeError) as error:
            raise StorageSnapshotAdmissionError(str(error)) from error
        snapshots.extend(provenance)
        return view
    namespace=dict(vars(_runtime),source_paths=source_paths,read_bytes=walk_bytes,resolve_pin=resolve)
    resolver=FunctionType(_runtime.bindings.__code__,namespace,"intrinsic_historical_budget_bindings")
    namespace["bindings"]=resolver
    result=resolver(args,jobs)
    for boundary in snapshots:
        receipt=boundary["preparation"]
        require(result[receipt["path"]]==receipt["sha256"],"Complete original preparation bytes must remain bound")
    bindings.last_resolution=dict(resolver.last_resolution,
        observer_runtime_adapter=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        typed_storage_helper=dict(path=str(BUDGET_SOURCE),sha256=BUDGET_SHA256),
        operational_storage_snapshot_boundaries=snapshots,
        exact_excluded_field="Only intrinsic/exploratory local_preparation.storage.active_jobs[*].inventories of OTHER jobs",
        numerical_admission_and_collector_and_optimizer_unchanged=True)
    return result


def run(args):
    _legacy.bindings=bindings
    return _legacy.run(args)


def __getattr__(name):
    return getattr(_legacy,name)


def main():
    global CONFIGURED_PIN_ROOTS
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pin-root",action="append",type=Path,default=[])
    extra,remaining=parser.parse_known_args()
    CONFIGURED_PIN_ROOTS=tuple(extra.pin_root)
    sys.argv=[sys.argv[0],*remaining]
    _legacy.bindings=bindings
    _legacy.main()


if __name__=="__main__":
    main()
