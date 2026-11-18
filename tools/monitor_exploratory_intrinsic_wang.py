"""Bounded observe/backup/verify/ingest for the registered exploratory K3 block.

This is a distinct working-reference observer, with no submission or qualified
head authority. It reuses the sealed controller and reviewed Windows resolver
in isolated namespaces; their sources and all experimental sources stay bound.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
SEALED_SHA256 = "59af8c594b6cf34d826ade9691fa9026e0c69764bc04a2bc97e946ef10223e3c"
RUNTIME_SHA256 = "91c9f1cbb170581a1fc7db0b514e620e042f59473476965f4761b60d80ae9352"
REGISTERED_SHA256 = "a21ff2956caaad12fc44b6cc288563b816ee948da0a4174ab9916dc9693f8073"
MODE = "exploratory_verified_R3_fixed_head"
SCHEMA = "exploratory_intrinsic_wang_observer_controller_v1"
PLAN_SCHEMA = "exploratory_intrinsic_wang_monitor_plan_v1"
CONFIGURED_PIN_ROOTS = ()


def _load_source(name, expected):
    path = ROOT/"tools"/name
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Reviewed exploratory observer dependency changed: "+name)
    spec = importlib.util.spec_from_file_location("_exploratory_observer_"+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_runtime = _load_source("monitor_intrinsic_filtered_wang_runtime.py", RUNTIME_SHA256)
_sealed = _load_source("monitor_intrinsic_filtered_wang.py", SEALED_SHA256)
for _name, _value in vars(_sealed).items():
    if not _name.startswith("__") and _name not in globals():
        globals()[_name] = _value
read_bytes = _runtime.read_bytes

TOKENS = {
    "selected_reference_bank":"working_reference_bank", "selected_class_gain_spec":"working_class_gain_spec",
    "selected_head_sha256":"working_head_sha256", "bridge_lock":"working_reference",
    "intrinsic_next_request":"exploratory_next_request", "reference-selected-head":"reference-working-head",
    "baseline_selected_replay":"baseline_working_replay", "qualification_recomputed":"working_reference_and_failed_screen_recomputed",
    "filtered_wang_intrinsic_bridge_lock_v1":"filtered_wang_exploratory_working_reference_v1",
    "filtered_wang_intrinsic_actual_history_v1":"filtered_wang_exploratory_intrinsic_actual_history_v1",
    "filtered_wang_intrinsic_next_native_request_v1":"filtered_wang_exploratory_next_native_request_v1",
    "filtered_wang_intrinsic_native_requests_v1":"filtered_wang_exploratory_native_requests_v1",
    "filtered_wang_verified_intrinsic_bank_v1":"filtered_wang_verified_exploratory_intrinsic_bank_v1",
    "filtered_wang_intrinsic_local_advance_v1":"filtered_wang_exploratory_intrinsic_local_advance_v1",
    "intrinsic_filtered_wang_local_preparation_v1":"exploratory_filtered_wang_local_preparation_v1",
    "intrinsic_monitor_local_admission_v1":"exploratory_intrinsic_monitor_local_admission_v1",
    "intrinsic_failed_remote_job_cost_retention_v1":"exploratory_intrinsic_failed_remote_job_cost_retention_v1",
    "intrinsic_filtered_wang_gpu.py":"exploratory_filtered_wang_gpu.py",
    "advance_intrinsic_filtered_wang.py":"exploratory_intrinsic_wang.py",
}


def _adapt_source(name):
    source = inspect.getsource(getattr(_sealed, name))
    for before, after in sorted(TOKENS.items(), key=lambda item:-len(item[0])):
        source = source.replace(before, after)
    source = source.replace('lock["qualified_for_intrinsic_search"] is True',
        'lock["admitted_for_exploration_only"] is True and lock["head_noninferiority_qualified"] is False')
    source = source.replace('submissions_performed=0, accepted=False',
        'submissions_performed=0, mode=MODE, head_noninferiority_qualified=False, admitted_for_exploration_only=True, accepted=False')
    return source


REUSED = ("require", "read", "sha", "pin", "checked", "exists", "mkdir", "write_text", "write_bytes_new", "save",
    "write_new", "_digest", "notebook_fingerprint", "load_plan", "_python_closure", "assert_bound", "execute",
    "bounded_child", "numerical_slot", "immutable_stage", "freeze_inventory", "retained_signals", "_validate_admission",
    "_validate_bank", "_validate_advance", "_retain", "process_job", "_sleep", "run", "main")
for _name in REUSED:
    exec(compile(_adapt_source(_name), __file__+"::checked_adapter::"+_name, "exec"), globals())
_base_load_plan, _base_admission, _base_bank, _base_advance, _base_main = load_plan, _validate_admission, _validate_bank, _validate_advance, main


def _exploratory(value):
    require(value.get("mode") == MODE and value.get("head_noninferiority_qualified") is False
            and value.get("admitted_for_exploration_only") is True and value.get("accepted", False) is False
            and all(value.get(name) is not True for name in ("qualified_for_intrinsic_search", "bridge_stage_qualified",
                                                            "final_fit_accepted", "final_identity_locked")),
            "The exploratory observer cannot promote an unqualified head by relabeling it")


def load_plan(plan_path, prepared_path):
    plan, prepared, jobs = _base_load_plan(plan_path, prepared_path)
    require(len(jobs) == 1 and jobs[0]["task"] == "3class", "Only one registered K3 exploratory block is authorized")
    for job in jobs:
        reference = checked(job["working_reference"])
        envelope = checked(job["expected_request"])
        for value in (reference, envelope, envelope["native_request"], checked(job["prior_history"])):
            _exploratory(value)
        require(reference["exploratory_registration"]["sha256"] == REGISTERED_SHA256
                and envelope["native_request"]["exploratory_registration_sha256"] == REGISTERED_SHA256,
                "Exact prospective registration must bind the working reference and physical request")
    return plan, prepared, jobs


def source_paths(base_repo):
    local = [ROOT/"tools"/name for name in ("monitor_exploratory_intrinsic_wang.py", "exploratory_intrinsic_wang.py",
        "exploratory_filtered_wang_gpu.py", "exploratory_filtered_wang_hosted_entry.py", "exploratory_filtered_wang_native.py")]
    return sorted(set(_runtime.source_paths(base_repo)) | _python_closure(ROOT, local), key=str)


def bindings(args, jobs):
    require(sha(ROOT/"tools/monitor_intrinsic_filtered_wang_runtime.py") == RUNTIME_SHA256,
            "Reviewed exact-SHA runtime resolver changed")
    if not hasattr(args, "pin_roots"):
        args.pin_roots = CONFIGURED_PIN_ROOTS
    namespace = dict(vars(_runtime), source_paths=source_paths)
    resolver = FunctionType(_runtime.bindings.__code__, namespace, "exploratory_runtime_bindings")
    namespace["bindings"] = resolver
    # Transport-only alias for the resolver's fixed job-key inventory. No mode,
    # schema, qualification or artifact bytes are converted to the sealed path.
    transport = [dict(job, bridge_lock=job["working_reference"]) for job in jobs]
    result = resolver(args, transport)
    bindings.last_resolution = resolver.last_resolution
    return result


ADMISSION_SCRIPT = """import json,sys
from tools import exploratory_intrinsic_wang as a
from tools import exploratory_filtered_wang_native as n
p,l,t,r=a._read_lock(sys.argv[1])
hp,h,c=a._history(sys.argv[2],p,l,t,r)
ep,e=a._load(sys.argv[3]); pp,prepared=a._load(sys.argv[4])
a.require(l['prepared_run']['sha256']==pp['sha256'] and h['next_request']['sha256']==ep['sha256'], 'Actual exploratory history/request binding differs')
a.require(e['working_reference']['sha256']==p['sha256'] and e['working_head_sha256']==l['working_head_sha256'], 'Working input head differs')
a._native_ancestry(p,l,e['native_request'])
n.validate_trials(e['native_request'],l['current_intrinsic_parameters'],l['working_class_gain_spec'])
a.require(not any(record['parameters']==trial['parameters'] and set(trial['repeat_ids'])<=set(record['repeat_ids']) for trial in e['native_request']['trials'][1:] for record in h['records']), 'Requested exploratory circuit already measured')
a.write_new(sys.argv[5],dict(schema='exploratory_intrinsic_monitor_local_admission_v1',task=l['task'],prepared=pp,working_reference=p,prior_history=hp,expected_request=ep,working_head_sha256=l['working_head_sha256'],native_request_sha256=a.digest(e['native_request']),working_reference_and_failed_screen_recomputed=True,actual_history_recomputed=True,mode=a.MODE,head_noninferiority_qualified=False,admitted_for_exploration_only=True,remote_submissions=0,accepted=False))
"""


def _validate_admission(receipt, job, prepared_pin):
    _base_admission(receipt, job, prepared_pin)
    _exploratory(checked(receipt))


def _validate_bank(receipt, inventory, job):
    result = _base_bank(receipt, inventory, job)
    _exploratory(checked(receipt))
    return result


def _validate_advance(receipt, bank, job):
    result = _base_advance(receipt, bank, job)
    _exploratory(result)
    _exploratory(checked(result["actual_history"]))
    return result


def main():
    global CONFIGURED_PIN_ROOTS
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pin-root", action="append", type=Path, default=[])
    extra, remaining = parser.parse_known_args()
    CONFIGURED_PIN_ROOTS = tuple(extra.pin_root)
    sys.argv = [sys.argv[0], *remaining]
    _base_main()


if __name__ == "__main__":
    main()
