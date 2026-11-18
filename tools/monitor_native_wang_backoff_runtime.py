"""Exact existing native pipeline with coordinated API subprocess backoff only."""
import argparse
import hashlib
from pathlib import Path
import sys
from types import FunctionType
from tools import monitor_joint_intrinsic_wang_throttled_snapshot_runtime as base

ROOT=Path(__file__).resolve().parents[1]
GATE_SOURCE=ROOT/'tools/native_api_backoff.py'
ORIGINAL_BINDINGS=base.bindings
ORIGINAL_SOURCE_PATHS=base.source_paths


def source_paths(base_repo):
    return sorted({*ORIGINAL_SOURCE_PATHS(base_repo),Path(__file__).resolve(),GATE_SOURCE},key=str)


def bindings(args,jobs):
    namespace=dict(vars(base),source_paths=source_paths)
    function=FunctionType(ORIGINAL_BINDINGS.__code__,namespace)
    namespace['bindings']=function
    result=function(args,jobs);bindings.last_resolution=function.last_resolution
    return result


def guarded_arguments(command,state):
    command=list(command)
    if len(command)>=5 and command[1:5]==['-B','-m','tools.deploy_wang_accuracy_dt','observe']:
        return [command[0],'-B',str(GATE_SOURCE),'--state',str(state),'--module',
                'tools.deploy_wang_accuracy_dt','--',*command[4:]]
    return command


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--family',choices=['K3','W0'],required=True)
    p.add_argument('--API-gate',type=Path,required=True)
    extra,rest=p.parse_known_args()
    pipeline=base.base._pipeline(extra.family)
    original_child=pipeline.bounded_child;original_bind=base.bindings;argv=sys.argv
    def child(command,*args,**kwargs):return original_child(guarded_arguments(command,extra.API_gate),*args,**kwargs)
    try:
        pipeline.bounded_child=child;base.bindings=bindings
        sys.argv=[argv[0],'--family',extra.family,*rest]
        return base.main()
    finally:pipeline.bounded_child=original_child;base.bindings=original_bind;sys.argv=argv


if __name__=='__main__':main()
