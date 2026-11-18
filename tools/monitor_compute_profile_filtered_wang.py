"""Same class-strength observer with verified-owner routing and two CPU slots.

Arguments are the unchanged adaptive monitor arguments. This never submits a
notebook; its numerical stages use the existing global observer CPU-slot locks.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location("_compute_profile_"+name.removesuffix(".py"), ROOT/"tools"/name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


route = _load("compute_profile_filtered_wang_gpu.py")
route.verify_sources()
base = _load("monitor_adaptive_filtered_wang.py")
CORE_SHA256 = "59af8c594b6cf34d826ade9691fa9026e0c69764bc04a2bc97e946ef10223e3c"
route.require(route.pin(ROOT/"tools/monitor_intrinsic_filtered_wang.py")["sha256"] == CORE_SHA256,
    "Existing shared CPU-slot implementation changed")
core = _load("monitor_intrinsic_filtered_wang.py")
_original_load_plan, _original_bindings, _original_execute = base.load_plan, base.bindings, base.execute


def load_plan(plan_path, prepared_path):
    result = _original_load_plan(plan_path, prepared_path)
    plan, prepared, jobs = result
    route.require(len(jobs) == 1 and jobs[0]["task"] == "3class", "One new-owner K3 class-strength job only")
    for job in jobs:
        doc = base.checked(job["deployment"])
        receipt = route.pin(Path(job["deployment"]["path"]).with_name("compute_owner_route.json"))
        proof = route.validate_route(doc, receipt)
        job.update(compute_owner_route=receipt, compute_owner_registration=proof["account_registration"],
            private_input_route=proof["input_route"])
    return plan, prepared, jobs


def source_paths(base_repo):
    return [*_original_source_paths(base_repo), Path(__file__).resolve(),
        ROOT/"tools/compute_profile_filtered_wang_gpu.py", ROOT/"tools/kaggle_parallel_vision.py",
        ROOT/"tools/monitor_intrinsic_filtered_wang.py"]


_original_source_paths = base.source_paths


def bindings(args, jobs):
    route.verify_sources()
    result = _original_bindings(args, jobs)
    for path in source_paths(args.base_repo):
        result[str(Path(path).resolve())] = base.sha(path)
    for job in jobs:
        for key in ("compute_owner_route", "compute_owner_registration", "private_input_route"):
            receipt = job[key]
            route.checked(receipt)
            result[receipt["path"]] = receipt["sha256"]
    return result


def execute(command, cwd, log, *, timeout):
    numerical = len(command) > 2 and Path(str(command[2])).name in {
        "adaptive_filtered_wang_gpu.py", "advance_filtered_native_wang.py", "route_filtered_wang_bayesian.py"}
    if not numerical:
        return _original_execute(command, cwd, log, timeout=timeout)
    coordination = ROOT.parent/"work/native_intrinsic_observer_coordination"
    with core.numerical_slot(route.profiles.state_lock, coordination):
        return _original_execute(command, cwd, log, timeout=timeout)


def process_job_function():
    source = inspect.getsource(base.process_job)
    marker = "    except (SourceChanged, OperationalWatchdog):\n"
    route.require(source.count(marker) == 1, "Existing class monitor CPU-wait boundary changed")
    source = source.replace(marker, '    except CPUUnavailable:\n'
        '        row.update(stage="waiting_for_global_single_thread_CPU_slot", waiting_stage=stage)\n'+marker, 1)
    namespace = dict(vars(base), CPUUnavailable=core.CPUUnavailable)
    exec(compile(source, __file__+"::CPU_wait_only", "exec"), namespace)
    return namespace["process_job"]


def main():
    route.verify_sources()
    old = {name: getattr(base, name) for name in ("load_plan", "bindings", "execute", "process_job")}
    try:
        base.load_plan, base.bindings, base.execute = load_plan, bindings, execute
        base.process_job = process_job_function()
        base.main()
    finally:
        for name, value in old.items():
            setattr(base, name, value)


if __name__ == "__main__":
    main()
