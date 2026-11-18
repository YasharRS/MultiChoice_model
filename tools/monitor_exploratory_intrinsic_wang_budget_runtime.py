"""Exploratory observer using the reviewed recursive typed-budget resolver.

Pipeline/admission remain the sealed K3 exploratory implementation. The only
transport alias lets the shared observer-only resolver inventory job pins; no
artifact, scientific mode, qualification flag or numerical source is converted.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import FunctionType

ROOT=Path(__file__).resolve().parents[1]
PIPELINE_SOURCE=ROOT/"tools/monitor_exploratory_intrinsic_wang.py"
PIPELINE_SHA256="7f81e6ab8cf45a310c24cf72b47e4ba9582b099e1c549cc08f94fd46f636662f"
RESOLVER_SOURCE=ROOT/"tools/monitor_intrinsic_filtered_wang_budget_runtime.py"
RESOLVER_SHA256="70328423a32f2aaac1abf9c084e478dcc72be1c4195812e323775f05a401ce78"
CONFIGURED_PIN_ROOTS=()


def _load(name,path,expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("Reviewed exploratory observer dependency changed: "+str(path))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


_pipeline=_load("_recursive_exploratory_pipeline",PIPELINE_SOURCE,PIPELINE_SHA256)
_resolver=_load("_recursive_exploratory_budget",RESOLVER_SOURCE,RESOLVER_SHA256)
sha,require=_resolver.sha,_resolver.require
load_plan=_pipeline.load_plan


def source_paths(base_repo):
    return sorted({*map(Path,_resolver.source_paths(base_repo)),*map(Path,_pipeline.source_paths(base_repo)),Path(__file__).resolve()},key=str)


def bindings(args,jobs):
    require(sha(PIPELINE_SOURCE)==PIPELINE_SHA256 and sha(RESOLVER_SOURCE)==RESOLVER_SHA256,
            "Sealed exploratory pipeline or recursive budget resolver changed")
    if not hasattr(args,"pin_roots"):
        args.pin_roots=CONFIGURED_PIN_ROOTS
    namespace=dict(vars(_resolver),source_paths=source_paths)
    function=FunctionType(_resolver.bindings.__code__,namespace,"exploratory_recursive_budget_bindings")
    namespace["bindings"]=function
    transport=[dict(job,bridge_lock=job["working_reference"]) for job in jobs]
    result=function(args,transport)
    bindings.last_resolution=dict(function.last_resolution,
        exploratory_pipeline=dict(path=str(PIPELINE_SOURCE),sha256=PIPELINE_SHA256),
        recursive_budget_resolver=dict(path=str(RESOLVER_SOURCE),sha256=RESOLVER_SHA256),
        exploratory_observer_runtime_adapter=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        transport_alias_only=True,exploratory_numerical_admission_unchanged=True)
    return result


def run(args):
    _pipeline.bindings=bindings
    return _pipeline.run(args)


def __getattr__(name):
    return getattr(_pipeline,name)


def main():
    global CONFIGURED_PIN_ROOTS
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pin-root",action="append",type=Path,default=[])
    extra,remaining=parser.parse_known_args()
    CONFIGURED_PIN_ROOTS=tuple(extra.pin_root)
    sys.argv=[sys.argv[0],*remaining]
    _pipeline.bindings=bindings
    _pipeline.main()


if __name__=="__main__":
    main()
