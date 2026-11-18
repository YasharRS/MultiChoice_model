"""Prepare/verify future PRIMARY4 native jobs on an actually qualified head.

Usage: --base-repo APPROVED --prepared PREPARED --next-request NEXT --history
HISTORY --account OWNER --output NEW_DIR [--parent-bank VERIFIED_BANK ...].
Collection: --base-repo APPROVED --collect DEPLOYMENT --inventory INVENTORY
--output NEW_REVIEW. Neither mode uploads, submits, observes or downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.append(str(HERE.parent))  # New pure helpers; approved modules are inserted first later.
FROZEN_ADAPTIVE = {"adaptive_filtered_wang_gpu.py": "5209bdd595d9fc010f698d89a4dcf0734cead8c40299a565c173addaaa41482a",
                   "adaptive_filtered_wang_hosted_entry.py": "aac0b40ad37c49acfd1f8183f093fb917d24f164038702083fc9a467dfe60f0e"}


def _load(name):
    path = HERE/name
    if name in FROZEN_ADAPTIVE and hashlib.sha256(path.read_bytes()).hexdigest() != FROZEN_ADAPTIVE[name]:
        raise ValueError("Frozen live source changed: "+name)
    spec = importlib.util.spec_from_file_location("_intrinsic_"+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adaptive = _load("adaptive_filtered_wang_gpu.py")
native = _load("intrinsic_filtered_wang_native.py")
require, read, sha, pin, checked, encoded = (getattr(adaptive, x) for x in ("require", "read", "sha", "pin", "checked", "encoded"))
ACCOUNTS = adaptive.ACCOUNTS
NATIVE_FIELDS = adaptive.NATIVE_FIELDS | {"bridge_lock_sha256", "selected_head_sha256", "selected_reference_bank_sha256"}
FLAGS = ("kinetic_and_dual_gpu_replay_passed", "runtime_schedule_and_parameters_verified", "strict_25_hz_redecoded",
         "seed_slot_and_full_coverage_verified", "actual_native_execution")


def _qualified_lock(lock_pin, history_pin=None):
    """Recompute qualification/history in a clean local scoring process.

The approved numerical modules remain imported from their immutable checkout in
this process. A clean child avoids mixing those packages with local planners.
It performs only pinned local reads and calculations, and writes no artifacts.
    """
    lock = checked(lock_pin)
    method = HERE/"advance_intrinsic_filtered_wang.py"
    require(any(p["sha256"] == sha(method) and Path(p["path"]).resolve() == method.resolve()
                for p in lock["source_pins"]), "Qualification method source is not bound by the lock")
    script = ("import json,sys; from tools import advance_intrinsic_filtered_wang as a; "
              "p,l,t,r=a._read_lock(sys.argv[1]); "
              "a._history(sys.argv[2],p,l,t,r) if len(sys.argv)>2 else None; "
              "print(json.dumps({'verified_lock_sha256':p['sha256']}))")
    args = [sys.executable, "-B", "-c", script, lock_pin["path"]]
    if history_pin is not None:
        checked(history_pin)
        args.append(history_pin["path"])
    env = dict(os.environ)
    env.update({key:"1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")})
    result = subprocess.run(args, cwd=HERE.parent, env=env, capture_output=True, text=True, timeout=60)
    require(result.returncode == 0, "Actual qualification/history recomputation failed: "+result.stderr[-1800:])
    require(json.loads(result.stdout)["verified_lock_sha256"] == lock_pin["sha256"], "Recomputed lock differs")


def selected_reference(lock_pin, *, prepared_pin=None, task=None):
    """Authenticate an improved R3 head or a bounded no-gain retained reference."""
    lock = checked(lock_pin)
    task = task or lock["task"]
    require(lock["schema"] == "filtered_wang_intrinsic_bridge_lock_v1" and lock["task"] == task,
            "A qualified intrinsic bridge lock is required")
    if prepared_pin is not None:
        require(lock["prepared_run"]["sha256"] == prepared_pin["sha256"], "Bridge lock belongs to another prepared run")
    mode = lock.get("mode", native.R3_REFERENCE)
    require(mode in (native.R3_REFERENCE, native.RETAINED_REFERENCE), "Unknown selected-reference mode")
    reference_repeats = [0] if mode == native.RETAINED_REFERENCE else [0, 1, 2]
    require(lock.get("selected_reference_repeat_ids", [0, 1, 2]) == reference_repeats,
            "Selected-reference repeat tier differs from the lock mode")
    # The qualifier recomputes actual scores/history. A retained reference makes
    # no head-improvement/R3 claim; a nonzero head still requires qualified R3.
    qualification = checked(lock["qualification"])
    require(qualification.get("schema") == "filtered_wang_bridge_R3_independent_qualification_v1"
            and qualification.get("mode", native.R3_REFERENCE) == mode
            and qualification.get("final_fit_accepted") is False,
            "Selected-reference qualification mode or final acceptance claim differs")
    if mode == native.R3_REFERENCE:
        require(all(qualification.get(k) is True for k in ("bridge_stage_qualified", "aggregate_and_paired_J_improve",
                    "all_five_guards_qualified", "paired_uncertainty_review_passed", "descriptive_mean_plus_one_SEM_screen_resolved")),
                "Actual R3 objective and all five guards must qualify the selected head")
    else:
        count = qualification.get("closed_class_R1_round_count")
        closed = qualification.get("actual_closed_class_R1_rounds")
        require(isinstance(count, int) and not isinstance(count, bool) and count >= 2
                and isinstance(closed, list) and len(closed) == count
                and all(qualification.get(k) is True for k in ("qualified_for_intrinsic_search",
                    "retained_reference_after_bounded_no_gain", "no_eligible_observed_class_gain", "all_five_guard_review_performed"))
                and all(qualification.get(k) is False for k in ("class_head_gain_claimed", "bridge_R3_gain_claimed",
                    "bridge_stage_qualified", "paired_uncertainty_review_passed"))
                and qualification.get("observed_qualified_repeatable_heads") == []
                and lock["selected_R3_endpoints"] is None and lock["selected_R3_reference_endpoints"] is None,
                "Retaining the reference needs two closed actual no-gain rounds and cannot claim R3/head gain")
    _qualified_lock(lock_pin)
    bank_pin = lock["selected_reference_bank"]
    bank = checked(bank_pin)
    require(bank.get("schema") == "filtered_wang_verified_class_gain_bank_v1"
            and bank.get("status") == "independently_verified_native_bank" and bank.get("baseline_replay_passed") is True
            and bank.get("raw_human_outcomes_used") is False and bank["baseline_bank"] == lock["original_baseline_bank"]
            and bank["source"]["sha256"] in {FROZEN_ADAPTIVE["adaptive_filtered_wang_gpu.py"], adaptive.FROZEN["filtered_wang_gpu.py"]}
            and sha(bank["source"]["path"]) == bank["source"]["sha256"], "Selected head lacks an authenticated native bank")
    records = [r for r in bank["records"] if r["id"] == lock["selected_native_record_id"]]
    require(len(records) == 1, "Selected R3 record is absent or duplicated")
    record = records[0]
    support = adaptive.load_file("filtered_wang_native.py")
    spec = support.validate_gain_spec(lock["selected_class_gain_spec"], int(task[0]))
    zero = spec == support.zero_gain_spec(int(task[0]))
    require(((mode == native.RETAINED_REFERENCE and zero and record["id"] == "reference-zero")
             or (mode == native.R3_REFERENCE and not zero))
            and lock["selected_head_sha256"] == support.digest(dict(base_bridge_sha256=lock["base_bridge_sha256"], class_gain_spec=spec))
            and record["task"] == task and record["repeat_ids"] == reference_repeats
            and record["class_gain_spec"] == spec and record["native_controls_eligible"] is True
            and record["intrinsic_parameters"] == lock["current_intrinsic_parameters"]
            and record["physical_trial_identity"] == lock["selected_physical_trial_identity"]
            and (mode == native.RETAINED_REFERENCE or record["endpoints"] == lock["selected_R3_endpoints"])
            and record["native_validation"] == lock["selected_native_validation"]
            and record["native_validation_sha256"] == record["native_validation"]["sha256"],
            "Selected physical head, circuit or R3 record changed")
    validation = checked(record["native_validation"])
    require(validation.get("schema") == "filtered_wang_trial_native_validation_v1"
            and validation.get("baseline_replay_passed") is True and all(validation.get(k) is True for k in FLAGS)
            and validation.get("synthetic") is False and validation.get("fantasy") is False
            and validation["physical_trial_identity"] == record["physical_trial_identity"]
            and validation["source_identity"] == bank["source_identity"] and validation["inventory"] == bank["inventory"],
            "Selected R3 native validation is incomplete")
    rows = checked(record["endpoints"])
    full = 540 if task == "3class" else 720
    require(len(rows) == full*len(reference_repeats)
            and {(r["repeat"], r["index"]) for r in rows} == {(r, i) for r in reference_repeats for i in range(full)},
            "Complete matched full-cohort selected-reference endpoints are required")
    reference_rows = checked(lock["selected_R0_endpoints"])
    require(reference_rows == [r for r in rows if r["repeat"] == 0], "Selected R0 reference is not the actual selected prefix")
    inventory, doc = checked(bank["inventory"]), checked(bank["deployment"])
    require(inventory.get("status") == "backed_up" and inventory.get("session_status") == "COMPLETE"
            and inventory.get("backup_complete") is True and inventory["ref"] == doc["job"]["kernel_slug"]
            and inventory["version_number"] == doc["submission"]["version_number"] == 1
            and bank["source_identity"]["package_sha256"] == doc["package_sha256"]
            and bank["source_identity"]["request_sha256"] == doc["request_content_sha256"]
            == support.digest(doc["request"]), "Selected R3 exact source/inventory identity differs")
    return lock, bank, record


def context(prepared_path, next_path, history_path, support):
    prepared_pin, next_pin, history_pin = pin(prepared_path), pin(next_path), pin(history_path)
    prepared, envelope, history = read(prepared_path), read(next_path), read(history_path)
    task = envelope.get("task")
    require(prepared.get("schema") == "filtered_DT3_C1_native_fitting_run_v1"
            and prepared.get("scope") == "filtered_DT3_C1_full_cohort_fit" and prepared.get("accepted") is False
            and prepared.get("raw_human_upload_allowed") is False, "Current full native preparation required")
    require(task in ("3class", "4class") and envelope.get("schema") == "filtered_wang_intrinsic_next_native_request_v1"
            and envelope.get("actual_native_measurements_required") is True and envelope.get("accepted") is False
            and envelope.get("final_identity_locked") is False and envelope.get("remote_submissions") == 0,
            "An actual intrinsic next request is required")
    require(history.get("schema") == "filtered_wang_intrinsic_actual_history_v1" and history["task"] == task
            and history["accepted"] is False and history.get("records")
            and history["next_request"]["sha256"] == next_pin["sha256"]
            and history["scope"] == envelope["scope"] == prepared["scope"], "Measured intrinsic history must bind this request")
    lock_pin = envelope["bridge_lock"]
    require(history["bridge_lock"] == lock_pin, "History selected head differs")
    bridge, selected_bank, selected = selected_reference(lock_pin, prepared_pin=prepared_pin, task=task)
    _qualified_lock(lock_pin, history_pin)
    pins = prepared["tasks"][task]
    target, original_lock = checked(pins["target"]), checked(pins["reference_lock"])
    require(bridge["target"] == pins["target"] and bridge["reference_lock"] == pins["reference_lock"]
            and bridge["original_baseline_bank"] == original_lock["native_bank"]
            and original_lock["DT_slope"] == 1. and original_lock["offset_frozen_for_all_candidates"] is True
            and original_lock["fitted_DT_regression"] is False and original_lock["fitted_probabilistic_choice_readout"] is False,
            "Original reference clock/offset must remain fixed")
    baseline = checked(original_lock["native_bank"])
    base = checked(baseline["registration"])["tasks"][task]
    request = envelope["native_request"]
    require(set(request) == NATIVE_FIELDS and request["schema"] == native.REQUEST_SCHEMA and request["task"] == task
            and request["phase"] == "all" and request["scope"] == prepared["scope"]
            and request["registration"] == baseline["registration"]
            and request["paired_plan_sha256"] == baseline["paired_plan"]["sha256"]
            and request["filtered_target_sha256"] == target["target_sha256"] == envelope["target_sha256"] == history["target_sha256"]
            and request["filtered_target_file_sha256"] == pins["target"]["sha256"]
            and request["base_bridge_sha256"] == bridge["base_bridge_sha256"] == base["sensory"]["mapping_sha256"]
            and request["base_evidence_sha256"] == bridge["base_evidence_sha256"] == base["sensory"]["evidence_sha256"]
            and request["baseline_bank_sha256"] == original_lock["native_bank"]["sha256"]
            and request["bridge_lock_sha256"] == lock_pin["sha256"]
            and request["selected_head_sha256"] == bridge["selected_head_sha256"]
            and request["selected_reference_bank_sha256"] == bridge["selected_reference_bank"]["sha256"],
            "Intrinsic target, selected head or frozen input/physical plan changed")
    registry = checked(bridge["parameter_registry"])
    require(envelope["registry"] == bridge["parameter_registry"]
            and registry["phase"] == "intrinsic" and registry["task"] == task
            and [p["name"] for p in registry["parameters"]] == list(native.PRIMARY)
            and history["registry_sha256"] == registry["registry_sha256"]
            and history["selected_head_sha256"] == envelope["selected_head_sha256"] == bridge["selected_head_sha256"],
            "Intrinsic request/history registry or selected head metadata differs")
    native.validate_trials(request, bridge["current_intrinsic_parameters"], bridge["selected_class_gain_spec"],
                           bridge.get("mode", native.R3_REFERENCE))
    for trial in request["trials"][1:]:
        require(not any(record["parameters"] == trial["parameters"] and
                        set(trial["repeat_ids"]) <= set(record["repeat_ids"]) for record in history["records"]),
                "The requested intrinsic point/tier is already actual measured history")
    require(selected["geometry_sha256"] == base["geometry"]["geometry_sha256"]
            and selected["protocol_sha256"] == base["native_protocol"]["protocol_sha256"]
            and selected["filtered_target_sha256"] == target["target_sha256"]
            and selected["base_bridge_sha256"] == request["base_bridge_sha256"], "Selected head is not on current physical inputs")
    return dict(task=task, prepared=prepared_pin, next_request=next_pin, history=history_pin, target=pins["target"],
                lock=original_lock, bridge_lock=lock_pin, bridge=bridge, selected_reference_bank=bridge["selected_reference_bank"],
                selected_record=selected, baseline=baseline, base=base, request=request, history_document=history)


def select_cache(ctx, owner, bank_paths, expected_physics, audit, support):
    """Reuse frozen exact-prefix verifier with selected-head stage ancestry."""
    for path in bank_paths:
        receipt, bank = pin(path), read(path)
        if receipt["sha256"] == ctx["selected_reference_bank"]["sha256"]:
            continue  # selected_reference() has authenticated this exact R3 bank.
        require(bank.get("schema") == native.BANK_SCHEMA
                and bank.get("baseline_selected_replay_passed") is True
                and bank.get("selected_head_sha256") == ctx["bridge"]["selected_head_sha256"]
                and bank.get("bridge_lock") == ctx["bridge_lock"]
                and bank["source"]["sha256"] == sha(__file__) == sha(bank["source"]["path"]),
                "A cache parent must be the qualified R3 bank or a verified same-head intrinsic round")
    source = inspect.getsource(adaptive.select_cache)
    replacements = {
        'allowed_banks = {event["native_bank"]["sha256"] for event in ctx["history_document"]["rounds"]}':
            'allowed_banks = {event["native_bank"]["sha256"] for event in ctx["history_document"]["rounds"]} | {ctx["selected_reference_bank"]["sha256"]}',
        'bank["schema"] == "filtered_wang_verified_class_gain_bank_v1"':
            'bank["schema"] in ("filtered_wang_verified_class_gain_bank_v1", native.BANK_SCHEMA)',
        'bank["baseline_replay_passed"] is True':
            'bank.get("baseline_selected_replay_passed", bank.get("baseline_replay_passed")) is True',
        '{k: v for k, v in old.items() if k != "trials"} == {k: v for k, v in request.items() if k != "trials"}':
            'all(old.get(k) == request[k] for k in adaptive.NATIVE_FIELDS-{"schema", "trials", "scope"})',
        '"seed_slot_and_full_coverage_verified", "baseline_replay_passed", "actual_native_execution"':
            '"seed_slot_and_full_coverage_verified", "actual_native_execution"',
        'return manifest, ancestry':
            'manifest["selected_head_sha256"] = request["selected_head_sha256"]\n    return manifest, ancestry',
    }
    source = transformed(source, replacements)
    namespace = dict(adaptive.__dict__, adaptive=adaptive, native=native)
    exec(compile(source, __file__+":cache", "exec"), namespace)
    return namespace["select_cache"](ctx, owner, bank_paths, expected_physics, audit, support)


def transformed(source, replacements):
    for old, new in replacements.items():
        require(source.count(old) == 1, "Frozen reusable boundary changed: "+old[:70])
        source = source.replace(old, new)
    compile(source, __file__+":checked_adapter", "exec")
    return source


def storage_forecast(directory, active_deployments, *, reserve_mib=512):
    """Reserve each active job's own forecast, including its imported cache."""
    receipts, remaining, downloaded = [], 0, 0
    seen = set()
    for deployment in active_deployments:
        doc = read(deployment)
        key = (doc["job"]["kernel_slug"], doc["submission"]["version_number"])
        require(key not in seen, "Duplicate active job in storage forecast")
        seen.add(key)
        prep_path = Path(deployment).with_name("local_preparation.json")
        prep = read(prep_path)
        if "future_execution_output_forecast_bytes" in prep:
            forecast = prep["future_execution_output_forecast_bytes"]
        else:
            forecast = prep["disk"]["output_forecast_bytes"]
        require(isinstance(forecast, int) and forecast > 0, "Active job lacks a conservative output forecast")
        # The frozen helper independently checks downloaded local members and
        # long-path containment before allowing any byte to reduce the reserve.
        measured = adaptive.storage_forecast(directory, [deployment], active_total_mib=0, reserve_mib=0)
        actual = measured["active_already_downloaded_bytes"]
        pending = max(0, forecast-actual)
        remaining += pending
        downloaded += actual
        receipts.append(dict(deployment=pin(deployment), preparation=pin(prep_path),
                             total_forecast_bytes=forecast, downloaded_bytes=actual, remaining_bytes=pending,
                             inventories=measured["active_inventory_receipts"]))
    free = adaptive.shutil.disk_usage(Path(directory).resolve()).free
    small = 4*2**20
    require(free-remaining-small >= reserve_mib*2**20, "Joint active-output forecast and reserve leave no preparation budget")
    return dict(free_bytes=free, active_remaining_forecast_bytes=remaining, active_already_downloaded_bytes=downloaded,
                active_jobs=receipts, preparation_artifact_budget_bytes=small, reserve_bytes=reserve_mib*2**20,
                future_execution_admitted=False)


def prepare_function():
    """Keep immutable-package, storage and private-account machinery unchanged."""
    source = inspect.getsource(adaptive.prepare)
    source = transformed(source, {
        'overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.adaptive_filtered_wang_hosted_entry import run\\n"':
            'overlays["tools/intrinsic_filtered_wang_native.py"] = (HERE/"intrinsic_filtered_wang_native.py").read_bytes()\n'
            '    overlays["tools/intrinsic_filtered_wang_hosted_entry.py"] = (HERE/"intrinsic_filtered_wang_hosted_entry.py").read_bytes()\n'
            '    overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.intrinsic_filtered_wang_hosted_entry import run\\n"',
        '"-adaptive-class-"': '"-intrinsic-"',
        'schema="adaptive_filtered_wang_execution_binding_v1"': 'schema=native.BINDING_SCHEMA',
        'overlays["adaptive_execution_binding.json"] = encoded(binding)':
            'binding.update(bridge_lock_sha256=ctx["bridge_lock"]["sha256"], selected_head_sha256=ctx["bridge"]["selected_head_sha256"],\n'
            '        selected_reference_bank_sha256=ctx["selected_reference_bank"]["sha256"],\n'
            '        reference_selected_physical_trial_identity=ctx["selected_record"]["physical_trial_identity"],\n'
            '        current_intrinsic_parameters=ctx["bridge"]["current_intrinsic_parameters"],\n'
            '        selected_class_gain_spec=ctx["bridge"]["selected_class_gain_spec"],\n'
            '        reference_mode=ctx["bridge"].get("mode", native.R3_REFERENCE),\n'
            '        selected_reference_repeat_ids=ctx["bridge"].get("selected_reference_repeat_ids", [0,1,2]))\n'
            '    overlays["adaptive_execution_binding.json"] = encoded(binding)',
        'adaptive_next_request=ctx["next_request"]':
            'intrinsic_next_request=ctx["next_request"]',
        'schema="adaptive_filtered_wang_local_preparation_v1"': 'schema="intrinsic_filtered_wang_local_preparation_v1"',
        'cache_parent_ancestry=ancestry, execution_binding=binding, storage=budget,':
            'cache_parent_ancestry=ancestry, execution_binding=binding, storage=budget, bridge_lock=ctx["bridge_lock"],\n'
            '        selected_reference_bank=ctx["selected_reference_bank"], selected_record=ctx["selected_record"],',
        '(*FROZEN, "adaptive_filtered_wang_gpu.py", "adaptive_filtered_wang_hosted_entry.py")':
            '(*FROZEN, *FROZEN_ADAPTIVE, "intrinsic_filtered_wang_gpu.py", "intrinsic_filtered_wang_native.py", "intrinsic_filtered_wang_hosted_entry.py")',
    })
    namespace = dict(adaptive.__dict__, __file__=__file__, FROZEN_ADAPTIVE=FROZEN_ADAPTIVE, native=native,
                     context=context, select_cache=select_cache, storage_forecast=storage_forecast)
    exec(compile(source, __file__+":prepare", "exec"), namespace)
    return namespace["prepare"], source


def prepare(*args, **kwargs):
    for name, expected in FROZEN_ADAPTIVE.items():
        require(sha(HERE/name) == expected, "Frozen live dependency changed: "+name)
    return prepare_function()[0](*args, **kwargs)


def _check_collected_package(sealed, uploaded, archive):
    cached = adaptive._check_collected_package(sealed, uploaded, archive)
    for name in ("intrinsic_filtered_wang_native.py", "intrinsic_filtered_wang_hosted_entry.py"):
        require(uploaded["tools/"+name] == (HERE/name).read_bytes(), "Intrinsic collector differs from sealed "+name)
    binding = json.loads(uploaded["adaptive_execution_binding.json"])
    require(binding["schema"] == native.BINDING_SCHEMA
            and all(binding[k] == sealed["request"][k] for k in
                    ("bridge_lock_sha256", "selected_head_sha256", "selected_reference_bank_sha256")), "Intrinsic package ancestry differs")
    native.validate_trials(sealed["request"], binding["current_intrinsic_parameters"], binding["selected_class_gain_spec"], binding["reference_mode"])
    return cached


def reference_archive(preparation, request, audit):
    lock, bank, record = selected_reference(preparation["bridge_lock"], task=request["task"])
    require(preparation["selected_reference_bank"] == lock["selected_reference_bank"]
            and request["selected_reference_bank_sha256"] == lock["selected_reference_bank"]["sha256"]
            and request["selected_head_sha256"] == lock["selected_head_sha256"]
            and request["bridge_lock_sha256"] == preparation["bridge_lock"]["sha256"], "Selected replay ancestry differs")
    doc = checked(bank["deployment"])
    remote = dict(ref=doc["job"]["kernel_slug"], version=1, owner=doc["job"]["account"], job=doc["job"]["job"])
    archive, _ = audit.complete_inventory(bank["inventory"]["path"], Path(bank["deployment"]["path"]).parent, remote)
    return record, archive, lock


def reference_endpoints_match(rows, bridge, repeats):
    """A retained R1 reference supplies only R0; later repeats are fresh data."""
    if bridge.get("mode", native.R3_REFERENCE) == native.RETAINED_REFERENCE:
        return [r for r in rows if r["repeat"] == 0] == checked(bridge["selected_R0_endpoints"])
    return rows == [r for r in checked(bridge["selected_R3_endpoints"]) if r["repeat"] in repeats]


def collector_function():
    """Reuse independent raw verifier; replace only stage-specific ancestry."""
    frozen = adaptive.load_file("filtered_wang_gpu.py")
    source = adaptive.collector_function()[1]
    start = '    old_remote = baseline["remote"]\n    old_inventory, _ = audit.complete_inventory(baseline["inventory"]["path"],\n        Path(baseline["requests"]["path"]).parent, old_remote)'
    source = transformed(source, {
        'phase="all", full_images=540 if sealed["task"] == "3class" else 720)':
            'phase="all", full_images=540 if sealed["task"] == "3class" else 720,\n'
            '        **native.identity_extra(sealed["request"], json.loads(uploaded["adaptive_execution_binding.json"])))',
        start: '    reference, old_inventory, bridge = reference_archive(preparation, sealed["request"], audit)',
        'trial["parameters"] == baseline["parameters"] and trial["repeat_ids"] == list(repeats)':
            'trial["class_gain_spec"] == bridge["selected_class_gain_spec"] and trial["repeat_ids"] == list(repeats)',
        'current_spec == zero_spec and [r for r in rows if r["repeat"] == 0] == read(baseline["endpoints"]["path"])':
            'current_spec == bridge["selected_class_gain_spec"] and trial["parameters"] == bridge["current_intrinsic_parameters"]\n'
            '                        and reference_endpoints_match(rows, bridge, repeats)',
        "{baseline['physical_trial_identity']}": "{reference['physical_trial_identity']}",
        'schema="filtered_wang_trial_native_validation_v1"': 'schema=native.VALIDATION_SCHEMA',
        'baseline_replay_passed=zero_passed, synthetic=False':
            'baseline_selected_replay_passed=zero_passed, bridge_lock_sha256=sealed["request"]["bridge_lock_sha256"],\n'
            '                    selected_head_sha256=sealed["request"]["selected_head_sha256"], class_gain_spec=current_spec,\n'
            '                    intrinsic_parameters=trial["parameters"], reference_mode=bridge.get("mode", native.R3_REFERENCE),\n'
            '                    baseline_selected_replay_repeat_ids=[0] if bridge.get("mode", native.R3_REFERENCE) == native.RETAINED_REFERENCE else list(repeats),\n'
            '                    synthetic=False',
        'native_validation=validation_pin,':
            'native_validation=validation_pin, selected_head_sha256=sealed["request"]["selected_head_sha256"],\n'
            '                    bridge_lock_sha256=sealed["request"]["bridge_lock_sha256"],',
        'schema="filtered_wang_verified_class_gain_bank_v1"': 'schema=native.BANK_SCHEMA',
        'baseline_replay_passed=True, records=records':
            'baseline_selected_replay_passed=True, selected_head_sha256=sealed["request"]["selected_head_sha256"],\n'
            '        bridge_lock=preparation["bridge_lock"], selected_reference_bank=preparation["selected_reference_bank"],\n'
            '        reference_mode=bridge.get("mode", native.R3_REFERENCE),\n'
            '        selected_reference_repeat_ids=bridge.get("selected_reference_repeat_ids", [0,1,2]), records=records',
        'adaptive_next_request=sealed["adaptive_next_request"]': 'intrinsic_next_request=sealed["intrinsic_next_request"]',
    })
    namespace = dict(frozen.__dict__, __file__=__file__, native=native, checked=checked,
                     reference_archive=reference_archive, reference_endpoints_match=reference_endpoints_match,
                     _check_collected_package=_check_collected_package)
    exec(compile(source, __file__+":collect", "exec"), namespace)
    return namespace["collect"], source


def collect(base_repo, deployment, inventory_path, output):
    return collector_function()[0](base_repo, deployment, inventory_path, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-repo", required=True, type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--next-request", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--account", choices=ACCOUNTS)
    parser.add_argument("--parent-bank", action="append", default=[], type=Path)
    parser.add_argument("--active-deployment", action="append", default=[], type=Path)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    if args.collect:
        if args.inventory is None:
            parser.error("--collect requires --inventory")
        result = collect(args.base_repo, args.collect, args.inventory, args.output)
    else:
        if any(x is None for x in (args.prepared, args.next_request, args.history, args.account)):
            parser.error("Preparation requires --prepared --next-request --history --account")
        result = prepare(args.base_repo, args.prepared, args.next_request, args.history, args.output, args.account,
                         parent_banks=args.parent_bank, active_deployments=args.active_deployment)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
