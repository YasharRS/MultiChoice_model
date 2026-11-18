"""Prepare/collect explicitly unqualified fixed-working-head exploration.

No command submits, observes, uploads, trains an input head or accepts a model.
The numerical workers and their zero/default-center technical gates are sealed.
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
    sys.path.append(str(HERE.parent))
SEALED = {"intrinsic_filtered_wang_gpu.py": "422248e6505f5f3840259aa5dbd038d133f8cb8eb3179dea24dda02e9b9464e8",
          "intrinsic_filtered_wang_native.py": "afbf113a5f9a8f22f356b3ec1716cd182c0992ffe2bbe5330cf94c6b4d5a81ac",
          "intrinsic_filtered_wang_hosted_entry.py": "3dd9a0ee0e4ac09cc303bda3cbbafb50de7cc8c8c7273f5435222bc5e6ac1a03"}
REGISTERED = "a21ff2956caaad12fc44b6cc288563b816ee948da0a4174ab9916dc9693f8073"


def load(name):
    path = HERE/name
    if name in SEALED:
        if hashlib.sha256(path.read_bytes()).hexdigest() != SEALED[name]:
            raise ValueError("Sealed runtime helper changed: "+name)
    spec = importlib.util.spec_from_file_location("_exploratory_"+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


intrinsic = load("intrinsic_filtered_wang_gpu.py")
adaptive = intrinsic.adaptive
native = load("exploratory_filtered_wang_native.py")
require, read, sha, pin, checked, encoded = (getattr(adaptive, n) for n in ("require", "read", "sha", "pin", "checked", "encoded"))
ACCOUNTS = adaptive.ACCOUNTS
FIELDS = ("working_reference_sha256", "working_head_sha256", "working_reference_bank_sha256", "exploratory_registration_sha256")
NATIVE_FIELDS = adaptive.NATIVE_FIELDS | set(FIELDS) | set(native.flags())
FLAGS = intrinsic.FLAGS


def working_intake(reference_pin, history_pin=None):
    """Recompute the distinct registered working-reference/history in isolation."""
    reference = checked(reference_pin)
    method = HERE/"exploratory_intrinsic_wang.py"
    require(any(Path(p["path"]).resolve() == method.resolve() and p["sha256"] == sha(method)
                for p in reference["source_pins"]), "Working-reference method source is not pinned")
    script = ("import json,sys; from tools import exploratory_intrinsic_wang as a; "
              "p,l,t,r=a._read_lock(sys.argv[1]); "
              "a._history(sys.argv[2],p,l,t,r) if len(sys.argv)>2 else None; "
              "print(json.dumps({'working_reference_sha256':p['sha256']}))")
    command = [sys.executable, "-B", "-c", script, reference_pin["path"]]
    if history_pin is not None:
        checked(history_pin)
        command.append(history_pin["path"])
    env = dict(os.environ)
    env.update({k:"1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")})
    result = subprocess.run(command, cwd=HERE.parent, capture_output=True, text=True, env=env, timeout=60)
    require(result.returncode == 0, "Exploratory reference/history authentication failed: "+result.stderr[-1800:])
    require(json.loads(result.stdout)["working_reference_sha256"] == reference_pin["sha256"], "Working-reference identity changed")


def working_reference(reference_pin, *, prepared_pin=None):
    """A verified actual R3 head remains explicitly NON-qualified."""
    reference = checked(reference_pin)
    native.validate_flags(reference)
    require(reference["schema"] == "filtered_wang_exploratory_working_reference_v1"
            and reference["task"] == "3class" and reference["working_reference_repeat_ids"] == [0,1,2]
            and reference["final_fit_accepted"] is False and reference.get("qualified_for_intrinsic_search") is not True,
            "A distinct exploratory working-reference freeze is required")
    if prepared_pin is not None:
        require(reference["prepared_run"]["sha256"] == prepared_pin["sha256"], "Working reference belongs to another preparation")
    registration_pin = reference["exploratory_registration"]
    require(registration_pin["sha256"] == REGISTERED, "Use the exact prospective exploratory registration")
    registration = checked(registration_pin)
    require(registration["schema"] == "registered_exploratory_verified_R3_fixed_head_v1"
            and registration["accepted"] is False and registration["new_neural_evaluations_at_registration"] == 0
            and reference["old_failed_qualification"] == registration["old_failed_qualification"]
            and reference["old_no_lock_result"] == registration["old_no_lock_result"]
            and reference["method_review"] == registration["method_review"]
            and reference["actual_independent_review"] == registration["actual_independent_review"],
            "Prospective registration or preserved failed strict review differs")
    failed, result = checked(reference["old_failed_qualification"]), checked(reference["old_no_lock_result"])
    require(failed["bridge_stage_qualified"] is False and failed["paired_uncertainty_review_passed"] is False
            and result["bridge_lock"] is None and result["status"] == "additional_actual_confirmation_required",
            "The old noninferiority failure must remain preserved")
    working_intake(reference_pin)
    bank_pin = reference["working_reference_bank"]
    bank = checked(bank_pin)
    require(bank_pin["sha256"] == registration["working_reference"]["native_bank"]["sha256"]
            and bank["schema"] == "filtered_wang_verified_class_gain_bank_v1"
            and bank["status"] == "independently_verified_native_bank" and bank["baseline_replay_passed"] is True
            and bank["raw_human_outcomes_used"] is False and bank["baseline_bank"] == reference["original_baseline_bank"]
            and bank["source"]["sha256"] == intrinsic.FROZEN_ADAPTIVE["adaptive_filtered_wang_gpu.py"]
            and sha(bank["source"]["path"]) == bank["source"]["sha256"], "Working parent is not the registered actual R3 bank")
    records = [x for x in bank["records"] if x["id"] == reference["working_native_record_id"]]
    require(len(records) == 1, "Working physical record is missing or duplicated")
    record = records[0]
    support = adaptive.load_file("filtered_wang_native.py")
    spec = support.validate_gain_spec(reference["working_class_gain_spec"], 3)
    require(spec == registration["working_reference"]["class_gain_spec"]
            and reference["working_head_sha256"] == support.digest(dict(base_bridge_sha256=reference["base_bridge_sha256"], class_gain_spec=spec))
            and record["task"] == "3class" and record["repeat_ids"] == [0,1,2] and record["native_controls_eligible"] is True
            and record["class_gain_spec"] == spec and record["intrinsic_parameters"] == reference["current_intrinsic_parameters"]
            and record["physical_trial_identity"] == reference["working_physical_trial_identity"]
            and record["endpoints"] == reference["working_R3_endpoints"]
            and record["native_validation"] == reference["working_native_validation"]
            and record["native_validation_sha256"] == record["native_validation"]["sha256"], "Working circuit/head or actual R3 proof changed")
    validation = checked(record["native_validation"])
    require(validation["schema"] == "filtered_wang_trial_native_validation_v1"
            and all(validation.get(k) is True for k in (*FLAGS, "baseline_replay_passed"))
            and validation["synthetic"] is False and validation["fantasy"] is False
            and validation["physical_trial_identity"] == record["physical_trial_identity"]
            and validation["source_identity"] == bank["source_identity"] and validation["inventory"] == bank["inventory"],
            "Working reference needs the full actual native R3 technical attestation")
    rows = checked(record["endpoints"])
    require(len(rows) == 1620 and {(x["repeat"],x["index"]) for x in rows} == {(r,i) for r in range(3) for i in range(540)}
            and checked(reference["working_R0_endpoints"]) == [r for r in rows if r["repeat"] == 0], "Full actual working R3/R0 coverage is required")
    return reference, bank, record


def context(prepared_path, next_path, history_path, support):
    prepared_pin, next_pin, history_pin = pin(prepared_path), pin(next_path), pin(history_path)
    prepared, envelope, history = read(prepared_path), read(next_path), read(history_path)
    require(prepared["schema"] == "filtered_DT3_C1_native_fitting_run_v1" and prepared["scope"] == "filtered_DT3_C1_full_cohort_fit"
            and prepared["accepted"] is False and prepared["raw_human_upload_allowed"] is False, "Current local full-cohort preparation required")
    native.validate_flags(envelope)
    native.validate_flags(history)
    require(envelope["schema"] == "filtered_wang_exploratory_next_native_request_v1" and envelope["task"] == "3class"
            and envelope["actual_native_measurements_required"] is True and envelope["accepted"] is False
            and envelope["final_identity_locked"] is False and envelope["remote_submissions"] == 0
            and history["schema"] == "filtered_wang_exploratory_intrinsic_actual_history_v1" and history["task"] == "3class"
            and history["accepted"] is False and history["records"] and history["next_request"]["sha256"] == next_pin["sha256"]
            and envelope["scope"] == history["scope"] == prepared["scope"], "Actual registered exploratory history/request required")
    reference_pin = envelope["working_reference"]
    require(history["working_reference"] == reference_pin, "History working reference differs")
    reference, parent, record = working_reference(reference_pin, prepared_pin=prepared_pin)
    working_intake(reference_pin, history_pin)
    pins = prepared["tasks"]["3class"]
    target, clock = checked(pins["target"]), checked(pins["reference_lock"])
    baseline = checked(clock["native_bank"])
    base = checked(baseline["registration"])["tasks"]["3class"]
    request = envelope["native_request"]
    require(reference["target"] == pins["target"] and reference["reference_lock"] == pins["reference_lock"]
            and reference["original_baseline_bank"] == clock["native_bank"]
            and reference["DT_offset_s"] == clock["DT_offset_s"] and reference["DT_slope"] == clock["DT_slope"] == 1.
            and clock["offset_frozen_for_all_candidates"] is True and clock["fitted_DT_regression"] is False
            and clock["fitted_probabilistic_choice_readout"] is False, "Original target/reference clock must stay fixed")
    require(set(request) == NATIVE_FIELDS and request["scope"] == prepared["scope"]
            and request["registration"] == baseline["registration"] and request["paired_plan_sha256"] == baseline["paired_plan"]["sha256"]
            and request["filtered_target_sha256"] == target["target_sha256"] == envelope["target_sha256"] == history["target_sha256"]
            and request["filtered_target_file_sha256"] == pins["target"]["sha256"]
            and request["base_bridge_sha256"] == reference["base_bridge_sha256"] == base["sensory"]["mapping_sha256"]
            and request["base_evidence_sha256"] == reference["base_evidence_sha256"] == base["sensory"]["evidence_sha256"]
            and request["baseline_bank_sha256"] == clock["native_bank"]["sha256"]
            and request["working_reference_sha256"] == reference_pin["sha256"]
            and request["working_reference_bank_sha256"] == reference["working_reference_bank"]["sha256"]
            and request["working_head_sha256"] == reference["working_head_sha256"]
            and request["exploratory_registration_sha256"] == REGISTERED, "Working head/target/input/registration or physical plan differs")
    registry = checked(reference["parameter_registry"])
    require(envelope["registry"] == reference["parameter_registry"] and registry["phase"] == "intrinsic"
            and registry["task"] == "3class" and [p["name"] for p in registry["parameters"]] == list(native.PRIMARY)
            and history["registry_sha256"] == registry["registry_sha256"]
            and envelope["working_head_sha256"] == history["working_head_sha256"] == reference["working_head_sha256"],
            "Canonical PRIMARY4 registry or working head metadata changed")
    native.validate_trials(request, reference["current_intrinsic_parameters"], reference["working_class_gain_spec"])
    require(record["geometry_sha256"] == base["geometry"]["geometry_sha256"]
            and record["protocol_sha256"] == base["native_protocol"]["protocol_sha256"]
            and record["filtered_target_sha256"] == target["target_sha256"]
            and base["geometry"]["total_neurons"] == 3000, "Working reference physical inputs differ")
    for trial in request["trials"][1:]:
        require(not any(x["parameters"] == trial["parameters"] and set(trial["repeat_ids"]) <= set(x["repeat_ids"])
                        for x in history["records"]), "Requested exploratory point/tier already has actual data")
    return dict(task="3class", prepared=prepared_pin, next_request=next_pin, history=history_pin, target=pins["target"],
                lock=clock, baseline=baseline, base=base, request=request, history_document=history,
                working_reference=reference_pin, reference=reference, working_reference_bank=reference["working_reference_bank"], working_record=record)


def select_cache(ctx, owner, bank_paths, expected_physics, audit, support):
    for path in bank_paths:
        receipt, bank = pin(path), read(path)
        if receipt["sha256"] == ctx["working_reference_bank"]["sha256"]:
            continue
        native.validate_flags(bank)
        require(bank["schema"] == native.BANK_SCHEMA and bank["baseline_working_replay_passed"] is True
                and bank["working_reference"] == ctx["working_reference"]
                and bank["working_head_sha256"] == ctx["reference"]["working_head_sha256"]
                and bank["source"]["sha256"] == sha(__file__) == sha(bank["source"]["path"]), "Only registered actual same-working-head cache parents are permitted")
    source = inspect.getsource(adaptive.select_cache)
    source = intrinsic.transformed(source, {
        'allowed_banks = {event["native_bank"]["sha256"] for event in ctx["history_document"]["rounds"]}':
            'allowed_banks = {event["native_bank"]["sha256"] for event in ctx["history_document"]["rounds"]} | {ctx["working_reference_bank"]["sha256"]}',
        'bank["schema"] == "filtered_wang_verified_class_gain_bank_v1"':
            'bank["schema"] in ("filtered_wang_verified_class_gain_bank_v1", native.BANK_SCHEMA)',
        'bank["baseline_replay_passed"] is True': 'bank.get("baseline_working_replay_passed", bank.get("baseline_replay_passed")) is True',
        '{k: v for k, v in old.items() if k != "trials"} == {k: v for k, v in request.items() if k != "trials"}':
            'all(old.get(k) == request[k] for k in adaptive.NATIVE_FIELDS-{"schema", "trials", "scope"})',
        '"seed_slot_and_full_coverage_verified", "baseline_replay_passed", "actual_native_execution"':
            '"seed_slot_and_full_coverage_verified", "actual_native_execution"',
        'return manifest, ancestry':
            'manifest.update(working_head_sha256=request["working_head_sha256"], exploratory_registration_sha256=request["exploratory_registration_sha256"], **native.flags())\n    return manifest, ancestry',
    })
    namespace = dict(adaptive.__dict__, adaptive=adaptive, native=native)
    exec(compile(source, __file__+":cache", "exec"), namespace)
    return namespace["select_cache"](ctx, owner, bank_paths, expected_physics, audit, support)


def prepare_function():
    source = inspect.getsource(adaptive.prepare)
    source = intrinsic.transformed(source, {
        'overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.adaptive_filtered_wang_hosted_entry import run\\n"':
            'overlays["tools/intrinsic_filtered_wang_native.py"] = (HERE/"intrinsic_filtered_wang_native.py").read_bytes()\n'
            '    overlays["tools/exploratory_filtered_wang_native.py"] = (HERE/"exploratory_filtered_wang_native.py").read_bytes()\n'
            '    overlays["tools/exploratory_filtered_wang_hosted_entry.py"] = (HERE/"exploratory_filtered_wang_hosted_entry.py").read_bytes()\n'
            '    overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.exploratory_filtered_wang_hosted_entry import run\\n"',
        '"-adaptive-class-"': '"-explore-primary-"',
        'schema="adaptive_filtered_wang_execution_binding_v1"': 'schema=native.BINDING_SCHEMA',
        'overlays["adaptive_execution_binding.json"] = encoded(binding)':
            'binding.update(working_reference_sha256=ctx["working_reference"]["sha256"],\n'
            '        working_head_sha256=ctx["reference"]["working_head_sha256"], working_reference_bank_sha256=ctx["working_reference_bank"]["sha256"],\n'
            '        exploratory_registration_sha256=ctx["reference"]["exploratory_registration"]["sha256"],\n'
            '        reference_working_physical_trial_identity=ctx["working_record"]["physical_trial_identity"],\n'
            '        current_intrinsic_parameters=ctx["reference"]["current_intrinsic_parameters"],\n'
            '        working_class_gain_spec=ctx["reference"]["working_class_gain_spec"], working_reference_repeat_ids=[0,1,2], **native.flags())\n'
            '    overlays["adaptive_execution_binding.json"] = encoded(binding)',
        'adaptive_next_request=ctx["next_request"]': 'exploratory_next_request=ctx["next_request"]',
        'schema="adaptive_filtered_wang_local_preparation_v1"': 'schema="exploratory_filtered_wang_local_preparation_v1"',
        'cache_parent_ancestry=ancestry, execution_binding=binding, storage=budget,':
            'cache_parent_ancestry=ancestry, execution_binding=binding, storage=budget, working_reference=ctx["working_reference"],\n'
            '        working_reference_bank=ctx["working_reference_bank"], working_record=ctx["working_record"],\n'
            '        exploratory_registration=ctx["reference"]["exploratory_registration"], **native.flags(),',
        '(*FROZEN, "adaptive_filtered_wang_gpu.py", "adaptive_filtered_wang_hosted_entry.py")':
            '(*FROZEN, *intrinsic.FROZEN_ADAPTIVE, *SEALED, "exploratory_filtered_wang_gpu.py", "exploratory_filtered_wang_native.py", "exploratory_filtered_wang_hosted_entry.py")',
    })
    namespace = dict(adaptive.__dict__, __file__=__file__, intrinsic=intrinsic, SEALED=SEALED, native=native,
                     context=context, select_cache=select_cache, storage_forecast=intrinsic.storage_forecast)
    exec(compile(source, __file__+":prepare", "exec"), namespace)
    return namespace["prepare"], source


def prepare(*args, **kwargs):
    for name, expected in {**SEALED, **intrinsic.FROZEN_ADAPTIVE}.items():
        require(sha(HERE/name) == expected, "Sealed dependency changed: "+name)
    return prepare_function()[0](*args, **kwargs)


def _check_collected_package(sealed, uploaded, archive):
    cached = adaptive._check_collected_package(sealed, uploaded, archive)
    for name in ("intrinsic_filtered_wang_native.py", "exploratory_filtered_wang_native.py", "exploratory_filtered_wang_hosted_entry.py"):
        require(uploaded["tools/"+name] == (HERE/name).read_bytes(), "Exploratory helper differs from the sealed uploaded source: "+name)
    binding = json.loads(uploaded["adaptive_execution_binding.json"])
    require(binding["schema"] == native.BINDING_SCHEMA and all(binding[k] == sealed["request"][k] for k in FIELDS),
            "Exploratory execution binding differs")
    native.identity_extra(sealed["request"], binding)
    native.validate_trials(sealed["request"], binding["current_intrinsic_parameters"], binding["working_class_gain_spec"])
    return cached


def reference_archive(preparation, request, audit):
    reference, bank, record = working_reference(preparation["working_reference"])
    require(preparation["working_reference_bank"] == reference["working_reference_bank"]
            and request["working_reference_sha256"] == preparation["working_reference"]["sha256"]
            and request["working_head_sha256"] == reference["working_head_sha256"]
            and request["working_reference_bank_sha256"] == reference["working_reference_bank"]["sha256"]
            and request["exploratory_registration_sha256"] == reference["exploratory_registration"]["sha256"], "Working replay ancestry differs")
    doc = checked(bank["deployment"])
    remote = dict(ref=doc["job"]["kernel_slug"], version=1, owner=doc["job"]["account"], job=doc["job"]["job"])
    archive, _ = audit.complete_inventory(bank["inventory"]["path"], Path(bank["deployment"]["path"]).parent, remote)
    return record, archive, reference


def reference_endpoints_match(rows, reference, repeats):
    return rows == [r for r in checked(reference["working_R3_endpoints"]) if r["repeat"] in repeats]


def collector_function():
    frozen = adaptive.load_file("filtered_wang_gpu.py")
    source = adaptive.collector_function()[1]
    start = '    old_remote = baseline["remote"]\n    old_inventory, _ = audit.complete_inventory(baseline["inventory"]["path"],\n        Path(baseline["requests"]["path"]).parent, old_remote)'
    source = intrinsic.transformed(source, {
        'phase="all", full_images=540 if sealed["task"] == "3class" else 720)':
            'phase="all", full_images=540 if sealed["task"] == "3class" else 720,\n'
            '        **native.identity_extra(sealed["request"], json.loads(uploaded["adaptive_execution_binding.json"])))',
        start: '    reference_record, old_inventory, working = reference_archive(preparation, sealed["request"], audit)',
        'trial["parameters"] == baseline["parameters"] and trial["repeat_ids"] == list(repeats)':
            'trial["class_gain_spec"] == working["working_class_gain_spec"] and trial["repeat_ids"] == list(repeats)',
        'current_spec == zero_spec and [r for r in rows if r["repeat"] == 0] == read(baseline["endpoints"]["path"])':
            'current_spec == working["working_class_gain_spec"] and trial["parameters"] == working["current_intrinsic_parameters"]\n'
            '                        and reference_endpoints_match(rows, working, repeats)',
        "{baseline['physical_trial_identity']}": "{reference_record['physical_trial_identity']}",
        'schema="filtered_wang_trial_native_validation_v1"': 'schema=native.VALIDATION_SCHEMA',
        'baseline_replay_passed=zero_passed, synthetic=False':
            'baseline_working_replay_passed=zero_passed, working_reference_sha256=sealed["request"]["working_reference_sha256"],\n'
            '                    working_head_sha256=sealed["request"]["working_head_sha256"],\n'
            '                    exploratory_registration_sha256=sealed["request"]["exploratory_registration_sha256"],\n'
            '                    class_gain_spec=current_spec, intrinsic_parameters=trial["parameters"],\n'
            '                    baseline_working_replay_repeat_ids=list(repeats), **native.flags(), synthetic=False',
        'native_validation=validation_pin,':
            'native_validation=validation_pin, working_head_sha256=sealed["request"]["working_head_sha256"],\n'
            '                    working_reference_sha256=sealed["request"]["working_reference_sha256"],\n'
            '                    exploratory_registration_sha256=sealed["request"]["exploratory_registration_sha256"], **native.flags(),',
        'schema="filtered_wang_verified_class_gain_bank_v1"': 'schema=native.BANK_SCHEMA',
        'baseline_replay_passed=True, records=records':
            'baseline_working_replay_passed=True, working_reference=preparation["working_reference"],\n'
            '        working_reference_bank=preparation["working_reference_bank"], working_head_sha256=sealed["request"]["working_head_sha256"],\n'
            '        exploratory_registration=preparation["exploratory_registration"], working_reference_repeat_ids=[0,1,2], **native.flags(), records=records',
        'adaptive_next_request=sealed["adaptive_next_request"]': 'exploratory_next_request=sealed["exploratory_next_request"]',
        '"Bridge request altered the locked circuit/seed/readout"': '"Exploratory request altered the fixed working head/seed/readout"',
        '"Zero-vector endpoints differ from the exact current native baseline"': '"Working-head baseline endpoints differ from registered actual R3"',
        '"Zero-vector raw native trajectory differs: "': '"Working-head raw R0 trajectory differs: "',
        '"Zero replay or inventory identity failed"': '"Working-head replay or inventory identity failed"',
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
    parser.add_argument("--parent-bank", action="append", type=Path, default=[])
    parser.add_argument("--active-deployment", action="append", type=Path, default=[])
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    if args.collect:
        if args.inventory is None:
            parser.error("Collection needs --inventory")
        result = collect(args.base_repo, args.collect, args.inventory, args.output)
    else:
        if any(x is None for x in (args.prepared, args.next_request, args.history, args.account)):
            parser.error("Preparation needs --prepared --next-request --history --account")
        result = prepare(args.base_repo, args.prepared, args.next_request, args.history, args.output, args.account,
                         parent_banks=args.parent_bank, active_deployments=args.active_deployment)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
