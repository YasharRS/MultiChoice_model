"""Prospective initial-axis deferral; local preparation only, never submission.

--registration FILE --reconciliation FILE --history FILE --output NEW_SHORT_DIR
Registration and fresh terminal/process/scoped-submission evidence are mandatory.
The original history/request survive; only a separate derived history is emitted.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime, timezone
import fnmatch
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import warnings
from types import FunctionType

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import advance_intrinsic_filtered_wang as core
from tools import exploratory_intrinsic_wang as exploratory
from tools import initial_intrinsic_confirmation_policy as policy

REGISTRATION_SCHEMA = "joint_intrinsic_after_axes_registration_v1"
RECONCILIATION_SCHEMA = "joint_intrinsic_terminal_reconciliation_v1"
SOURCE_PINS = {
    "tools/advance_intrinsic_filtered_wang.py": "12d69316e2654d1ec7c84f282a53fe4ffd32c81fffbbf148f279e764e12c8299",
    "tools/exploratory_intrinsic_wang.py": "632e4e36bfe82553a5fc9306d16c56c992c3a664f0d8905f23dc0b8acd43f7de",
}
SCAN_PATTERNS = ("deployment.json", "*push*.json", "*submission*.json", "*intent*.json")


def require(value, message):
    if not value:
        raise ValueError(message)


def pin(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def load(value):
    receipt = pin(value) if not isinstance(value, dict) else value
    require(pin(receipt["path"])["sha256"] == receipt["sha256"], "Changed pinned scheduler input")
    return receipt, json.loads(Path(receipt["path"]).read_text(encoding="utf-8-sig"))


def fresh(value, seconds=300):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(stamp.tzinfo is not None and 0 <= (datetime.now(timezone.utc)-stamp).total_seconds() <= seconds,
            "Fresh timezone-aware terminal reconciliation required")


def pid_alive(pid):
    require(type(pid) is int and pid > 0, "Explicit controller PID required")
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            require(ctypes.get_last_error() in (87, 1168), "Cannot establish controller liveness")
            return False
        try:
            code = ctypes.c_uint32()
            require(kernel.GetExitCodeProcess(handle, ctypes.byref(code)), "Cannot read process exit status")
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def scan_execution_roots(roots, deferred):
    """Project-scoped negative evidence, never a claim of remote/global absence."""
    paths = [Path(p).resolve() for p in roots]
    require(paths and len(set(paths)) == len(paths) and all(p.is_dir() for p in paths), "Explicit existing execution scan roots required")
    require(not any(a != b and a.is_relative_to(b) for a in paths for b in paths), "Nested scan roots are ambiguous")
    native_sha = core.digest(deferred["native_request"])
    request_sha = core.digest({k:v for k,v in deferred.items() if k != "_file_sha256"})
    files, matches = [], []
    for root in paths:
        for path in sorted(root.rglob("*.json")):
            if not any(fnmatch.fnmatch(path.name, pattern) for pattern in SCAN_PATTERNS):
                continue
            require(len(files) < 20000 and path.stat().st_size <= 16*1024*1024, "Bounded execution scan exceeded")
            receipt, doc = load(path)
            files.append(receipt)
            encoded = json.dumps(doc, sort_keys=True)
            if path.name == "deployment.json":
                reference = doc.get("intrinsic_next_request", doc.get("exploratory_next_request", {}))
                match = (reference.get("sha256") == deferred.get("_file_sha256")
                         or doc.get("request_content_sha256") == native_sha
                         or doc.get("request") == deferred["native_request"])
            else:
                match = native_sha in encoded or request_sha in encoded or deferred.get("_file_sha256", "NEVER_EMPTY") in encoded
            if match:
                matches.append(receipt)
    return dict(roots=[str(p) for p in paths], patterns=list(SCAN_PATTERNS), files=files, deferred_matches=matches,
                scope="Registered local project preparation/submission artifacts; no global remote-absence claim")


def registration(value):
    receipt, doc = load(value)
    require(doc["schema"] == REGISTRATION_SCHEMA and doc["status"] == "registered_prospectively"
            and doc["scope"] == core.local.SCOPE and doc["initial_axis_R3_trigger"] == 2
            and doc["GP_minimum_distinct_R1"] == 6 and doc["confidence_in_cost"] is False
            and doc["all_five_guards_R3_HH_R10_unchanged"] is True and doc["accepted"] is False,
            "Prospective scheduler-only registration with unchanged science required")
    for name, expected in SOURCE_PINS.items():
        require(pin(ROOT/name)["sha256"] == expected, "Sealed planner source changed")
    for key, path in (("scheduler_source", __file__), ("policy_source", policy.__file__)):
        require(doc[key] == pin(path), "Registration source pin differs")
    require(doc["scope_limitations"] == "Project envelope only; terminal zero-autosubmit controller plus fresh PID and scoped artifact scan; no global remote absence claim",
            "Registration must state the reconciliation boundary")
    return receipt, doc


def reconcile(value, reg, history_pin, history):
    receipt, proof = load(value)
    fresh(proof["checked_at"])
    old = history.get("next_request")
    require(old is not None and proof["schema"] == RECONCILIATION_SCHEMA and proof["history"] == history_pin
            and proof["deferred_request"] == old and proof["status"] == "terminal_known_job_and_scoped_no_submission",
            "Exact old pending request and terminal reconciliation required")
    _, deferred = load(old)
    _, controller = load(proof["terminal_controller"])
    _, advance = load(proof["terminal_advance"])
    _, deployment = load(proof["terminal_deployment"])
    _, watch = load(proof["terminal_watch"])
    _, inventory = load(proof["terminal_inventory"])
    row = controller["tasks"][history["task"]]
    event = history["rounds"][-1]
    require(controller.get("finished_at") and controller["submissions_performed"] == 0
            and controller["status"] == "intrinsic_round_ingested" and row["stage"] == "intrinsic_round_ingested"
            and row["actual_advance"] == proof["terminal_advance"]
            and row["policy_history"]["sha256"] == history_pin["sha256"]
            and advance["actual_history"]["sha256"] == history_pin["sha256"] and advance["next_request"] == old
            and event["deployment"] == proof["terminal_deployment"]
            and deployment["status"] == "exact_private_v1" and deployment["submission"]["version_number"] == 1
            and row["terminal_watch"] == proof["terminal_watch"] and row["terminal_inventory"] == proof["terminal_inventory"]
            and watch["ref"] == inventory["ref"] == deployment["job"]["kernel_slug"]
            and watch["version"] == inventory["version_number"] == 1
            and watch["status"] == inventory["session_status"] == "COMPLETE"
            and watch["backup_complete"] is True and inventory["backup_complete"] is True
            and inventory["listing_stale"] is False and inventory["status"] == "backed_up",
            "Current terminal controller/deployment/watch/inventory/history chain differs")
    require(deployment.get("intrinsic_next_request", deployment.get("exploratory_next_request", {}))["sha256"]
            == event["expected_request"]["sha256"], "Terminal execution must be the last measured history round")
    _, live = load(proof["liveness_receipt"])
    fresh(live["checked_at"])
    require(live["schema"] == "local_controller_terminal_liveness_v1" and live["pid"] == controller["pid"]
            and live["alive"] is False and not pid_alive(controller["pid"]), "Do not supersede a live or ambiguous controller")
    request = dict(deferred, _file_sha256=old["sha256"])
    scan = scan_execution_roots(reg["execution_scan_roots"], request)
    require(scan == proof["execution_scan"] and not scan["deferred_matches"]
            and proof["known_pending_task_jobs"] == [], "Deferred request has a prepared/submission match or ambiguous pending work")
    return receipt, deferred, advance, scan


def recompute_reviews(module, lock, target, state, collections, advance):
    saved = {Path(p["path"]).stem: load(p)[1] for p in advance["decision"]["actual_R3_reviews"]}
    reviews = {}
    for record in state["records"]:
        if record["repeat_ids"] != [0, 1, 2] or not any(record["coordinates"]):
            continue
        collection = collections[record["native_bank"]["sha256"]]
        candidate = next(x for x in collection["records"] if x["key"] == record["key"])
        if module is exploratory:
            review = exploratory.review_promotion(target, candidate["rows"], core.checked(lock["original_R3_endpoints"]),
                                                   core.checked(lock["working_R3_endpoints"]), lock["DT_offset_s"])
            head, flag, schema = "working_head_sha256", "dual_reference_R3_qualified", exploratory.QUALIFICATION_SCHEMA
        else:
            review = core.paired_review(target, candidate["rows"], collection["records"][0]["rows"], lock["DT_offset_s"])
            head, flag, schema = "selected_head_sha256", "bridge_stage_qualified", "filtered_wang_intrinsic_R3_qualification_v1"
        review.update(schema=schema, intrinsic_parameters=record["parameters"], **{head:lock[head]})
        review["both_HH_components_within_bounds"] = all(x <= 1. for x in review["aggregate_candidate"]["objective"]["normalized"].values())
        review["eligible_for_final_R10_review"] = review[flag] and review["both_HH_components_within_bounds"]
        review.pop(flag)
        require(saved.get(record["key"]) == review, "Terminal R3 review must reproduce from actual endpoints")
        reviews[record["key"]] = review
    require(set(saved) == set(reviews), "No missing/extra terminal R3 review")
    return reviews


def _cell(value):
    return (lambda: value).__closure__[0]


def validate_envelope(module, envelope, lock_pin, lock, registry, state, *, deferred_keys=None):
    old = deferred_keys is not None
    refkey, headkey, speckey = (("working_reference", "working_head_sha256", "working_class_gain_spec")
        if module is exploratory else ("bridge_lock", "selected_head_sha256", "selected_class_gain_spec"))
    tier = [0, 1, 2] if old else [0]
    require(envelope["schema"] == module.NEXT_SCHEMA and envelope["kind"] ==
            ("paired_intrinsic_R3_confirmation" if old else "focused_intrinsic_R1_step")
            and envelope["task"] == state["task"] and envelope["scope"] == core.local.SCOPE
            and envelope[refkey]["sha256"] == lock_pin["sha256"] and envelope[headkey] == lock[headkey]
            and envelope["target_sha256"] == lock["target_sha256"] and envelope["registry"] == lock["parameter_registry"]
            and envelope["accepted"] is False and envelope["final_identity_locked"] is False,
            "Only the exact registered axis-R3 or novel joint-R1 envelope is eligible")
    native = envelope["native_request"]
    module._native_ancestry(lock_pin, lock, native)
    require(native["schema"] == module.NATIVE_SCHEMA and len(native["trials"]) == 2
            and all(t["repeat_ids"] == tier and all(type(r) is int for r in t["repeat_ids"])
                    and t["thresholds_hz"] == [25.] and t["threshold_hz"] == 25.
                    and t["class_gain_spec"] == lock[speckey] for t in native["trials"]),
            "Exact reference plus ONE same-head matched native candidate required")
    reference, candidate = native["trials"]
    require(reference["parameters"] == lock["current_intrinsic_parameters"]
            and reference["id"] == ("reference-working-head" if module is exploratory else "reference-selected-head")
            and candidate["parameters"] != reference["parameters"] and len(envelope["points"]) == 1,
            "Reference circuit or single physical candidate changed")
    point = envelope["points"][0]
    coordinates = core._coordinates(candidate["parameters"], registry).tolist()
    require(point["id"] == candidate["id"] and point["parameters"] == candidate["parameters"]
            and np_close(point["coordinates"], coordinates), "Portable candidate coordinates or physical parameters changed")
    matches = [r for r in state["records"] if r["repeat_ids"] == [0]
               and r["parameters"] == candidate["parameters"] and r["class_gain_spec"] == candidate["class_gain_spec"]]
    if old:
        require(len(matches) == 1 and matches[0]["key"] in deferred_keys
                and matches[0]["id"].startswith("initial_primary_axes_R1-")
                and matches[0]["point_guard_noninferiority"] is False,
                "Deferred request must be the exact remaining guard-failing initial-axis R3")
    else:
        require(not matches and not any(np_close(coordinates, r["coordinates"]) for r in state["records"])
                and core._physical(registry, coordinates) == candidate["parameters"]
                and envelope["diagnostics"]["predicted_improvement"] > 1e-6,
                "Replacement must be a positive bounded novel joint R1, never an observed coordinate")
    return coordinates


def np_close(left, right):
    return len(left) == len(right) and all(abs(float(a)-float(b)) <= 1e-8 for a,b in zip(left,right))


@contextmanager
def fitting_runtime():
    """Operational limits only; restore the unchanged solver after this call."""
    from tools.cpu_fit_slots import reserve
    from threadpoolctl import threadpool_limits
    root = ROOT.parent/"work/cpu_fit_slots"
    original = core.local.linprog
    info = dict(shared_two_CPU_slot_root=str(root), maximum_simultaneous_fitters=2,
        BLAS_threads=1, HiGHS_threads=1, solver_watchdog_seconds=120, solver_calls=[])
    def serial(*args, **kwargs):
        options = dict(kwargs.get("options", {}))
        options.update(threads=1, time_limit=120.)
        kwargs["options"] = options
        with warnings.catch_warnings(record=True) as notes:
            result = original(*args, **kwargs)
        info["solver_calls"].append(dict(options=options, warnings=[str(n.message) for n in notes]))
        return result
    with reserve(root, timeout=30), threadpool_limits(limits=1):
        core.local.linprog = serial
        try:
            yield info
        finally:
            core.local.linprog = original


def clone_plan(module, defer):
    """Exactly one branch replacement; all numerical and promotion code retained."""
    namespace = module._namespace() if module is exploratory else dict(vars(core))
    original = namespace["_plan"]
    source = exploratory._adapt_source("_plan") if module is exploratory else inspect.getsource(core._plan)
    before = "    if promising:\n"
    require(source.count(before) == 1, "Expected one exact promising-branch boundary")
    modified = source.replace(before, "    if promising and not defer_initial_axis_backlog:\n", 1)
    namespace = dict(namespace, defer_initial_axis_backlog=bool(defer), __file__=__file__)
    exec(compile(modified, __file__+"::single_branch_adapter", "exec"), namespace)
    raw = namespace["_plan"]
    if module is exploratory:
        require(set(original.__code__.co_freevars) == {"namespace", "raw_plan"}, "Exploratory dual-reference wrapper changed")
        cells = {"namespace":_cell(namespace), "raw_plan":_cell(raw)}
        wrapper = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__,
                               tuple(cells[name] for name in original.__code__.co_freevars))
        namespace["_plan"] = wrapper
    emitter = namespace["_emit"]
    namespace["_emit"] = FunctionType(emitter.__code__, namespace, emitter.__name__, emitter.__defaults__, emitter.__closure__)
    namespace["_emit"].__kwdefaults__ = emitter.__kwdefaults__
    return namespace, dict(original_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        adapted_source_sha256=hashlib.sha256(modified.encode()).hexdigest(), exact_replacements=1,
        before=before.strip(), after="if promising and not defer_initial_axis_backlog:")


def _prepare(registration_path, reconciliation_path, history_path, output, *, seed=0, runtime=None):
    cpu, tick = time.process_time(), time.monotonic()
    output = Path(output).resolve()
    require(not output.exists() and len(str(output)) <= 190 and output.parent.is_dir(), "Fresh short output path with existing parent required")
    reg_pin, reg = registration(registration_path)
    history_pin, preliminary = load(history_path)
    family = exploratory if preliminary["schema"] == exploratory.HISTORY_SCHEMA else core
    require(preliminary["schema"] in (core.HISTORY_SCHEMA, exploratory.HISTORY_SCHEMA), "Native intrinsic history required")
    reference_key = "working_reference" if family is exploratory else "bridge_lock"
    lock_pin, lock, target, registry = family._read_lock(preliminary[reference_key])
    authenticated_pin, state, collections = family._history(history_path, lock_pin, lock, target, registry)
    require(authenticated_pin["sha256"] == history_pin["sha256"], "History intake raced")
    reconciliation_pin, deferred, advance, scan = reconcile(reconciliation_path, reg, authenticated_pin, state)
    reviews = recompute_reviews(family, lock, target, state, collections, advance)
    scores = {r["key"]:core.checked(r["score"]) for r in state["records"]}
    decision = policy.decide_initial_axis_deferral(registry, state, scores, reviews, pending=(), submission_state="clear",
        finalist=any(r["eligible_for_final_R10_review"] for r in reviews.values()))
    require(decision["defer_initial_axis_R3_backlog"] is True, "Registered policy does not authorize initial-axis deferral: "+decision["reason"])
    validate_envelope(family, deferred, lock_pin, lock, registry, state, deferred_keys=decision["deferred_keys"])
    namespace, adapter = clone_plan(family, True)
    provenance = dict(schema="prospective_joint_intrinsic_after_axes_provenance_v1", registration=reg_pin,
        scheduler_source=pin(__file__), policy_source=pin(policy.__file__), parent_history=authenticated_pin,
        reconciliation=reconciliation_pin, deferred_request=state["next_request"], deferred_status="deferred_not_submitted",
        deferral_decision=decision, source_adapter=adapter, numerical_runtime=runtime,
        no_global_remote_absence_claim=True)
    derived = deepcopy(state)
    derived["alternative_scheduler"] = provenance
    snapshot = {k:deepcopy(derived[k]) for k in ("records", "rounds", "trust_radius", "plateau_rounds", "next_request")}
    envelope, planned = namespace["_plan"](lock_pin, lock, target, registry, derived, collections, output, pending_paths=(), seed=seed)
    require(time.monotonic()-tick <= 180, "Bounded local planner watchdog expired")
    require(all(derived[k] == v for k,v in snapshot.items()), "Planner changed measured history or silently cleared pending request")
    require(envelope is not None, "No positive novel bounded joint R1; old request remains authoritative")
    validate_envelope(family, envelope, lock_pin, lock, registry, state)
    planned["alternative_scheduler"] = provenance
    planned["scheduler_CPU_cost"] = dict(actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
        includes_actual_local_planning=True, native_runs=0, submissions=0)
    if envelope is not None:
        envelope["alternative_scheduler"] = provenance
    for p in (reg_pin, authenticated_pin, reconciliation_pin):
        load(p)
    result = namespace["_emit"](output, lock_pin, derived, envelope, planned, parent_history=authenticated_pin)
    return result


def prepare(*args, **kwargs):
    with fitting_runtime() as runtime:
        return _prepare(*args, **kwargs, runtime=runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "reconciliation", "history", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(prepare(args.registration, args.reconciliation, args.history, args.output, seed=args.seed)))
