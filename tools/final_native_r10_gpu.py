"""Prepare/verify one locked final R10 image comparison, without submission.

Prepare: --base-repo APPROVED --final-lock LOCK --final-request REQUEST
--account OWNER --output NEW_DIR [--parent-bank BANK] [--active-deployment JOB].
Collect: --base-repo APPROVED --collect DEPLOYMENT --inventory INVENTORY
--output NEW_REVIEW. Real no-image DATA remains a separate required stage.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.append(str(HERE.parent))
SEALED = {
    "intrinsic_filtered_wang_gpu.py": "422248e6505f5f3840259aa5dbd038d133f8cb8eb3179dea24dda02e9b9464e8",
    "intrinsic_filtered_wang_native.py": "afbf113a5f9a8f22f356b3ec1716cd182c0992ffe2bbe5330cf94c6b4d5a81ac",
    "intrinsic_filtered_wang_hosted_entry.py": "3dd9a0ee0e4ac09cc303bda3cbbafb50de7cc8c8c7273f5435222bc5e6ac1a03",
    "exploratory_filtered_wang_native.py": "b28b0a43317f40f7a8553488b09169f5cd3e08be0d06d3498bb02b15f30445e2",
    "exploratory_filtered_wang_hosted_entry.py": "751f8efe9ae89282c768b943fc0a0fa945fe90b5fe671d5623872f1f75f14c34",
    "final_native_r10_contract.py": "eba062c6d5dae3618193569e0f77b175f5beb346bb2bd49f86d1a37d58bf8dd0",
    "final_native_r10_wang.py": "796a78969ab0c4b76e194adf3ffd35cb23f3a77b8031d9a39b70553cc2187f4e",
}


def load(name):
    path = HERE/name
    if name in SEALED and hashlib.sha256(path.read_bytes()).hexdigest() != SEALED[name]:
        raise ValueError("Reviewed final executor dependency changed: "+name)
    spec = importlib.util.spec_from_file_location("_final_R10_"+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


intrinsic = load("intrinsic_filtered_wang_gpu.py")
adaptive = intrinsic.adaptive
native = load("final_native_r10_contract.py")
require, read, sha, pin, checked, encoded = (getattr(adaptive, key) for key in ("require", "read", "sha", "pin", "checked", "encoded"))
CONTROL_FLAGS = ("kinetic_and_dual_gpu_replay_passed", "runtime_schedule_and_parameters_verified",
    "strict_25_hz_redecoded", "seed_slot_and_full_coverage_verified", "actual_native_execution")
NUMERICAL_FILES = ("decision/config.py", "decision/synaptic_precision_graph.py", "decision/sized_kinetic_validation.py",
    "behavioral/research/roshan_native_protocol.py", "behavioral/research/wang_accuracy_dt_stage.py",
    "behavioral/research/control_eligibility.py", "tools/final_wang_kaggle_gpu.py", "tools/staged_wang_native_runner.py",
    "tools/accuracy_dt_wang_hosted_entry.py", "tools/wang_staged_cache.py")
RUNTIME_FILES = ("filtered_wang_native.py", "filtered_wang_hosted_entry.py", "adaptive_filtered_wang_hosted_entry.py",
    "intrinsic_filtered_wang_native.py", "intrinsic_filtered_wang_hosted_entry.py", "exploratory_filtered_wang_native.py",
    "exploratory_filtered_wang_hosted_entry.py", "final_native_r10_contract.py", "final_native_r10_hosted_entry.py")
DATA_FILES = {"base_job.json", "paired_plan.json", "accuracy_dt_native_request.json", "adaptive_execution_binding.json", "import_native_cache.json"}


def verify_sources():
    for name, expected in {**SEALED, **intrinsic.FROZEN_ADAPTIVE, **adaptive.FROZEN}.items():
        require(sha(HERE/name) == expected, "A sealed executor/admission dependency changed: "+name)


def verify_overlay_sources(uploaded, base_repo, *, final_stage):
    """Reject undeclared replacements of ANY capsule module, beyond PHYSICS."""
    required = set(NUMERICAL_FILES) | {"base_job.json", "paired_plan.json", "accuracy_dt_native_request.json"}
    allowed = set(NUMERICAL_FILES) | {"tools/"+n for n in RUNTIME_FILES} | DATA_FILES
    require(required <= set(uploaded) <= allowed, "Undeclared/missing overlay member may replace a frozen capsule module")
    request = json.loads(uploaded["accuracy_dt_native_request.json"])
    schema = request["schema"]
    if schema == native.REQUEST_SCHEMA:
        entry = "final_native_r10_hosted_entry"
        helpers = {"filtered_wang_native.py", "adaptive_filtered_wang_hosted_entry.py", "intrinsic_filtered_wang_native.py",
                   "final_native_r10_contract.py", "final_native_r10_hosted_entry.py"}
    elif schema == "filtered_wang_exploratory_native_requests_v1":
        entry = "exploratory_filtered_wang_hosted_entry"
        helpers = {"filtered_wang_native.py", "adaptive_filtered_wang_hosted_entry.py", "intrinsic_filtered_wang_native.py",
                   "exploratory_filtered_wang_native.py", "exploratory_filtered_wang_hosted_entry.py"}
    elif schema == "filtered_wang_intrinsic_native_requests_v1":
        entry = "intrinsic_filtered_wang_hosted_entry"
        helpers = {"filtered_wang_native.py", "adaptive_filtered_wang_hosted_entry.py", "intrinsic_filtered_wang_native.py",
                   "intrinsic_filtered_wang_hosted_entry.py"}
    else:
        require(schema == "wang_accuracy_dt_native_requests_v1", "Unregistered source overlay family")
        entry = "adaptive_filtered_wang_hosted_entry" if "adaptive_execution_binding.json" in uploaded else "filtered_wang_hosted_entry"
        helpers = {"filtered_wang_native.py", entry+".py"}
    require({"tools/"+n for n in helpers} <= set(uploaded), "Required declared native helpers are absent")
    if final_stage:
        require(schema == native.REQUEST_SCHEMA and set(uploaded) == required | {"adaptive_execution_binding.json"}
                | {"tools/"+n for n in helpers} | ({"import_native_cache.json"} if "import_native_cache.json" in uploaded else set()),
                "The final overlay must contain exactly its declared sources and transport JSON")
    support = adaptive.load_file("filtered_wang_native.py")
    expected = {name:(Path(base_repo)/name).read_bytes() for name in NUMERICAL_FILES}
    worker = support.worker_overlay(expected["tools/final_wang_kaggle_gpu.py"].decode())
    if final_stage or adaptive.TELEMETRY.encode() in uploaded["tools/final_wang_kaggle_gpu.py"]:
        worker = adaptive.telemetry_overlay(worker)
    expected["tools/final_wang_kaggle_gpu.py"] = worker.encode()
    expected["tools/staged_wang_native_runner.py"] = support.staged_overlay(expected["tools/staged_wang_native_runner.py"].decode()).encode()
    expected["tools/accuracy_dt_wang_hosted_entry.py"] = ("from tools."+entry+" import run\n").encode()
    for name, data in expected.items():
        require(uploaded[name] == data, "Declared numerical/worker/runner source differs: "+name)
    for name in RUNTIME_FILES:
        if "tools/"+name in uploaded:
            require(uploaded["tools/"+name] == (HERE/name).read_bytes(), "Declared runtime helper differs: "+name)


def validate_final_overlay(uploaded, ctx, base_repo):
    verify_overlay_sources(uploaded, base_repo, final_stage=True)
    preflight = checked(ctx["baseline"]["requests"])["preflight"]
    config = checked(checked(preflight)["files"][ctx["task"]]["native_job"])
    require(uploaded["base_job.json"] == encoded(config)
            and uploaded["paired_plan.json"] == encoded(checked(ctx["baseline"]["paired_plan"]))
            and uploaded["accuracy_dt_native_request.json"] == encoded(ctx["request"]),
            "Declared configuration, physical plan or locked request bytes changed")
    binding = json.loads(uploaded["adaptive_execution_binding.json"])
    base_fields = {"schema", "task", "ref", "version_number", "native_request_sha256", "next_request_file_sha256",
        "cache_manifest_sha256", "total_data_batches", "cached_data_batches", "fresh_data_batches", "exact_matched_repeat_ids"}
    require(set(binding) == base_fields | set(native.FIELDS) | {"role_map", "trial_profiles"} | set(native.flags())
            and binding["trial_profiles"] == native.portable_profiles(ctx["profiles"])
            and binding["next_request_file_sha256"] == ctx["next_request"]["sha256"]
            and binding["exact_matched_repeat_ids"] == native.REPEATS,
            "Final portable role/stream binding differs or contains undeclared fields")
    native.identity_extra(ctx["request"], binding)
    cache = json.loads(uploaded["import_native_cache.json"]) if "import_native_cache.json" in uploaded else dict(physical_prefixes={})
    cached = prefix_count(cache)
    batches = (540 if ctx["task"] == "3class" else 720)//20
    total = len(ctx["profiles"])*10*batches
    require(set(cache["physical_prefixes"]) <= {p["physical_trial_identity"] for p in ctx["profiles"].values()}
            and binding["schema"] == native.BINDING_SCHEMA and binding["task"] == ctx["task"]
            and binding["version_number"] == 1 and binding["native_request_sha256"] == hashlib.sha256(encoded(ctx["request"])).hexdigest()
            and binding["total_data_batches"] == total and binding["cached_data_batches"] == cached*batches
            and binding["fresh_data_batches"] == total-cached*batches
            and binding["cache_manifest_sha256"] == (hashlib.sha256(uploaded["import_native_cache.json"]).hexdigest()
                if "import_native_cache.json" in uploaded else None), "Final cache counts or transport identity changed")


def verify_bootstrap(sealed, uploaded, ctx, base_repo):
    """Reconstruct the exact approved bootstrap in RAM; never write/run it."""
    deploy, _ = adaptive.modules(base_repo)
    source = inspect.getsource(deploy.notebook)
    marker = '    with path.open("x", encoding="utf-8") as out:'
    require(source.count(marker) == 1, "Approved bootstrap constructor boundary changed")
    source = source[:source.index(marker)]+"    return package, source\n"
    namespace = dict(deploy.__dict__)
    exec(compile(source, __file__+":bootstrap_reader", "exec"), namespace)
    package, expected = namespace["notebook"](Path("RAM_ONLY_NEVER_WRITTEN.ipynb"), ctx["base"]["capsule"], uploaded,
                                                ctx["task"], ctx["base"]["geometry"])
    book = checked(sealed["notebook"])
    cells = [cell["source"] for cell in book["cells"] if cell["cell_type"] == "code"]
    require(len(cells) == 1 and package == sealed["package_sha256"]
            and "".join(cells[0]) == expected, "Notebook bootstrap changed outside the declared overlays")


def authenticate(lock_pin, bank_pins=()):
    """Recompute actual R3 admission in an isolated, single-thread local reader."""
    verify_sources()
    checked(lock_pin)
    for receipt in bank_pins:
        checked(receipt)
    script = ("import json,sys;from tools import final_native_r10_wang as a;"
        "p,l,t,r=a._read_final_lock(sys.argv[1]);"
        "[a.verify_final_bank(value,p) for value in sys.argv[2:]];"
        "print(json.dumps(dict(lock_pin=p,request=a.request(p,l))))")
    env = dict(os.environ)
    env.update({name:"1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")})
    result = subprocess.run([sys.executable, "-B", "-c", script, lock_pin["path"], *[p["path"] for p in bank_pins]],
        cwd=HERE.parent, env=env, capture_output=True, text=True, timeout=90)
    require(result.returncode == 0, "Actual final R3 admission failed: "+result.stderr[-2000:])
    value = json.loads(result.stdout)
    require(value["lock_pin"]["sha256"] == lock_pin["sha256"], "Reauthenticated final lock differs")
    return value


def context(prepared_path, request_path, lock_path, support):
    verify_sources()
    prepared_pin, request_pin, lock_pin = pin(prepared_path), pin(request_path), pin(lock_path)
    prepared, envelope, lock = checked(prepared_pin), checked(request_pin), checked(lock_pin)
    auth = authenticate(lock_pin)
    lock_pin = auth["lock_pin"]
    require(envelope == auth["request"], "Only the exact locked final R10 envelope may execute")
    require(prepared["schema"] == "filtered_DT3_C1_native_fitting_run_v1" and prepared["accepted"] is False
            and prepared["raw_human_upload_allowed"] is False and lock["prepared_run"]["sha256"] == prepared_pin["sha256"],
            "Current local target preparation must remain frozen")
    native.validate_flags(lock)
    request = envelope["native_request"]
    native.validate_trials(request, lock["trial_profiles"], lock["role_map"])
    clock = checked(lock["reference_lock"])
    baseline = checked(lock["original_baseline_bank"])
    base = checked(baseline["registration"])["tasks"][lock["task"]]
    require(clock["native_bank"] == lock["original_baseline_bank"] and clock["DT_slope"] == lock["DT_slope"] == 1.
            and clock["DT_offset_s"] == lock["DT_offset_s"] and clock["offset_frozen_for_all_candidates"] is True
            and clock["fitted_DT_regression"] is False and clock["fitted_probabilistic_choice_readout"] is False
            and base["geometry"] == lock["geometry"] and base["native_protocol"] == lock["native_protocol"]
            and base["geometry"]["total_neurons"] == (3000 if lock["task"] == "3class" else 4000),
            "Final geometry, protocol or original fixed clock changed")
    return dict(task=lock["task"], prepared=prepared_pin, next_request=request_pin, final_lock=lock_pin,
        final=lock, target=lock["target"], lock=clock, baseline=baseline, base=base, request=request,
        profiles=lock["trial_profiles"])


@contextmanager
def identities(audit, support, spec, task):
    gpu = audit.gpu
    original = gpu.batch_identity, gpu.trial_identity, audit.scan_identity
    gpu.batch_identity = lambda mode, *a, **kw: support.gain_identity(original[0](mode, *a, **kw),
        support.zero_gain_spec(int(task[0])) if mode == "anchor" else spec, mode=mode)
    gpu.trial_identity = lambda *a, **kw: support.gain_identity(original[1](*a, **kw), spec)
    audit.scan_identity = lambda *a, **kw: support.gain_identity(original[2](*a, **kw), spec)
    try:
        yield
    finally:
        gpu.batch_identity, gpu.trial_identity, audit.scan_identity = original


def repeat_ids(value):
    require(isinstance(value, list) and value and all(type(r) is int for r in value)
            and value == sorted(set(value)) and set(value) <= set(native.REPEATS), "Exact actual repeat IDs 0..9 required")
    return value


def verify_streams(rows, plan, repeats, full):
    expected = {(r, item["index"]):(plan["repeats"][r]["seed"], slot)
        for r in repeats for batch in plan["repeats"][r]["batches"] for slot, item in enumerate(batch) if item is not None}
    require(len(rows) == full*len(repeats) == len(expected)
            and {(row["repeat"], row["index"]) for row in rows} == {(r, i) for r in repeats for i in range(full)},
            "Every image needs every actual matched repeat exactly once")
    require(all((row["native_seed"], row["slot"]) == expected[row["repeat"], row["index"]] for row in rows),
            "Actual master seed or rotated physical slot differs from the registered plan")
    require(all("gap_hz" in row and (row["choice"] < 0 or
                (type(row["gap_hz"]) in (int, float) and math.isfinite(row["gap_hz"]))) for row in rows),
            "Actual decision-rate gap must survive raw decoding for post-lock confidence")
    if repeats == native.REPEATS:
        require(all(len({(row["native_seed"], row["slot"]) for row in rows if row["index"] == i}) == 10
                    for i in range(full)), "R10 needs ten distinct actual streams per image")
    seeds = sorted({row["native_seed"] for row in rows})
    return dict(actual_master_seeds=seeds, unique_master_seed_count=len(seeds), repeat_ids=list(repeats),
        uncertainty_basis="independent_master_seeds" if len(seeds) == len(repeats) else "conditional_rotated_slot_stream_bank",
        independent_master_seed_replicates=len(seeds), physical_streams_per_image=len(repeats))


def raw_trial(ctx, record, archive, overlay, repeats, audit, support):
    """Approved kinetic/runtime/control and first-STRICT>25Hz replay, unchanged."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    from behavioral.research.final_wang_native import load_archive
    doc = ctx["raw_deployment"]
    _, job, plan, evidence, gain = audit.archived_inputs(doc["preflight"]["path"], ctx["task"], doc["plan"])
    require(plan == checked(ctx["baseline"]["paired_plan"]) and job["geometry"] == ctx["base"]["geometry"]
            and job["native_protocol"] == ctx["base"]["native_protocol"], "Foreign raw source plan/geometry/protocol")
    repeats = repeat_ids(list(repeats))
    spec = support.validate_gain_spec(record["class_gain_spec"], int(ctx["task"][0]))
    with identities(audit, support, spec, ctx["task"]), threadpool_limits(limits=1):
        approvals = audit.sized.audit_seed_replay(archive, job, plan, evidence, gain,
            audit.verified_kinetic_sources(overlay), required_seeds={plan["repeats"][r]["seed"] for r in repeats})
        physical, protocols, arms = audit.verify_trial(archive, approvals, record["intrinsic_parameters"], tuple(repeats),
            "all", [25.], job, plan, support.scale_data_evidence(evidence, spec), gain)
        arm = arms[25.]
        require(physical == record["physical_trial_identity"] and len(arm["controls"]) == len(repeats)
                and all(row["eligible"] for row in arm["controls"]), "Physical identity or nominal controls failed")
        rows = audit.verify_rows(arm["outputs"], arm["streams"], job["geometry"], tuple(repeats))
        design = verify_streams(rows, plan, repeats, 540 if ctx["task"] == "3class" else 720)
        names, proofs = set(), []
        for repeat in repeats:
            prefix = f"wang_fit/native/trials/{physical}/repeat-{repeat:02d}/"
            members = {name for name in archive.verified if name.startswith(prefix)}
            expected = {prefix+f"batch-{i:04d}/verified.json" for i in range(len(plan["repeats"][repeat]["batches"]))}
            expected.update(prefix+f"control-{i}/verified.json" for i in range(2))
            require({n for n in members if n.endswith("/verified.json")} == expected,
                    "Each actual prefix needs all data and BOTH gain-bound controls")
            for name in sorted(expected):
                proof = read(archive.verified[name])
                require(proof["class_gain_spec"] == spec, "Raw proof class identity changed")
                activity = name.removesuffix("verified.json")+proof["activity"]
                require(activity in archive.verified, "Raw activity is absent")
                raw = load_archive(archive.verified[activity])
                require(np.array_equal(raw["class_log_gains"], spec["class_log_gains"])
                        and np.array_equal(raw["class_multipliers"], spec["multipliers"]), "Raw class vector changed")
                proofs.append(name)
            names.update(members)
        return dict(rows=rows, names=names, proofs=proofs, design=design, physical=physical,
                    arm=arm, protocol=protocols[25.], job=job, plan=plan)


def archive_bank(ctx, bank_pin, audit, expected_physics):
    bank = checked(bank_pin)
    require(bank["status"] == "independently_verified_native_bank" and bank["raw_human_outcomes_used"] is False
            and bank["baseline_bank"]["sha256"] == ctx["request"]["baseline_bank_sha256"]
            and sha(bank["source"]["path"]) == bank["source"]["sha256"], "Unverified cache/reference source bank")
    doc = checked(bank["deployment"])
    require(doc["status"] == "exact_private_v1" and doc["submission"]["version_number"] == 1
            and doc["original_payload"]["sha256"] == ctx["base"]["capsule"]["sha256"]
            and all(doc["request"].get(name) == ctx["request"][name]
                    for name in adaptive.NATIVE_FIELDS-{"schema", "trials", "scope"}), "Foreign physical source request")
    attestation = read(Path(bank["deployment"]["path"]).with_name("official_start_attestation.json"))
    require(attestation["ref"] == doc["job"]["kernel_slug"] and attestation["version_number"] == 1
            and attestation["is_private"] is True and attestation["machine_shape"] == "NvidiaTeslaT4"
            and attestation["source_fingerprint"] == doc["source_fingerprint"], "Private exact-source attestation required")
    overlay = audit.verified_uploaded_overlay(doc)
    verify_overlay_sources(overlay, ctx["base_repo"], final_stage=doc["request"]["schema"] == native.REQUEST_SCHEMA)
    verify_bootstrap(doc, overlay, ctx, ctx["base_repo"])
    require(adaptive.physics_hashes(overlay) == expected_physics, "Different numerical worker source")
    remote = dict(ref=doc["job"]["kernel_slug"], version=1, owner=doc["job"]["account"], job=doc["job"]["job"])
    archive, inventory = audit.complete_inventory(bank["inventory"]["path"], Path(bank["deployment"]["path"]).parent, remote)
    return bank, doc, archive, overlay, inventory


def validate_record(record, bank, trial, ctx):
    require(record["intrinsic_parameters"] == trial["parameters"] and record["class_gain_spec"] == trial["class_gain_spec"]
            and record["physical_trial_identity"] == ctx["profiles"][trial["id"]]["physical_trial_identity"]
            and record["geometry_sha256"] == ctx["request"]["geometry_sha256"]
            and record["protocol_sha256"] == ctx["request"]["protocol_sha256"]
            and record["filtered_target_sha256"] == ctx["request"]["filtered_target_sha256"]
            and record["native_controls_eligible"] is True, "Source record differs from the locked physical role")
    repeat_ids(record["repeat_ids"])
    validation = checked(record["native_validation"])
    require(record["native_validation_sha256"] == record["native_validation"]["sha256"]
            and validation["physical_trial_identity"] == record["physical_trial_identity"]
            and validation["source_identity"] == bank["source_identity"] and validation["inventory"] == bank["inventory"]
            and validation.get("synthetic") is False and validation.get("fantasy") is False
            and all(validation.get(name) is True for name in CONTROL_FLAGS), "Actual bound native validation required")


def prefix_count(cache):
    return sum(len(repeat_ids(value["repeat_ids"])) for value in cache["physical_prefixes"].values())


def check_locked_physics(ctx, expected_physics, audit):
    """A fresh private owner still uses the original actual R3 worker physics."""
    sources = {p["source_bank"]["sha256"]:p["source_bank"] for p in ctx["profiles"].values()}
    for receipt in sources.values():
        bank = checked(receipt)
        doc = checked(bank["deployment"])
        overlay = audit.verified_uploaded_overlay(doc)
        verify_overlay_sources(overlay, ctx["base_repo"], final_stage=doc["request"]["schema"] == native.REQUEST_SCHEMA)
        verify_bootstrap(doc, overlay, ctx, ctx["base_repo"])
        require(adaptive.physics_hashes(overlay) == expected_physics,
                "Fresh/cache final worker differs from its locked actual R3 numerical source")


def select_cache(ctx, owner, bank_paths, expected_physics, audit, support):
    check_locked_physics(ctx, expected_physics, audit)
    sources = {p["source_bank"]["sha256"]:p["source_bank"] for p in ctx["profiles"].values()}
    for path in bank_paths:
        receipt = pin(path)
        if receipt["sha256"] not in sources:
            bank = checked(receipt)
            native.validate_flags(bank)
            require(bank["schema"] == native.BANK_SCHEMA and bank["final_lock"]["sha256"] == ctx["final_lock"]["sha256"],
                    "Extra cache must be a verified final bank on this exact lock")
            authenticate(ctx["final_lock"], [receipt])
        sources[receipt["sha256"]] = receipt
    ordered = sorted(sources.values(), key=lambda p:(-max(len(r["repeat_ids"]) for r in checked(p)["records"]), p["sha256"]))
    selected, parents, ancestry, known = {}, [], [], {}
    for receipt in ordered:
        bank = checked(receipt)
        doc = checked(bank["deployment"])
        if doc["job"]["account"] != owner:
            continue  # Fresh exact references are required on another private owner.
        bank, doc, archive, overlay, inventory = archive_bank(ctx, receipt, audit, expected_physics)
        keep = set()
        for trial in ctx["request"]["trials"]:
            physical = ctx["profiles"][trial["id"]]["physical_trial_identity"]
            if physical in selected:
                continue
            matches = [r for r in bank["records"] if r["physical_trial_identity"] == physical]
            require(len(matches) <= 1, "Duplicate physical role in cache bank")
            if not matches:
                continue
            record = matches[0]
            validate_record(record, bank, trial, ctx)
            repeats = [r for r in native.REPEATS if r in record["repeat_ids"]]
            result = raw_trial(dict(ctx, raw_deployment=doc), record, archive, overlay, repeats, audit, support)
            require(result["rows"] == [r for r in checked(record["endpoints"]) if r["repeat"] in repeats],
                    "Reused raw prefix differs from actual decoded source endpoints")
            keep.update(result["names"])
            selected[physical] = dict(parent=doc["job"]["kernel_slug"], bank=receipt, repeat_ids=repeats,
                                      class_gain_spec=trial["class_gain_spec"])
        if not keep:
            continue
        keep.update(n for n in archive.verified if n.startswith("wang_fit/native/sessions/"))
        files = []
        for name in sorted(keep):
            row = archive.files[name]
            require(row["currently_published"] and row["backup_status"] in ("verified", "downloaded"), "Unpublished cache member")
            item = dict(name=name.removeprefix("wang_fit/"), bytes=row["downloaded_bytes"], sha256=row["sha256"])
            require(item["name"] not in known or known[item["name"]] == item, "Conflicting cached physical bytes")
            known[item["name"]] = item
            files.append(item)
        parents.append(dict(ref=doc["job"]["kernel_slug"], version=1, files=files))
        ancestry.append(dict(bank=receipt, deployment=bank["deployment"], inventory=inventory))
    return dict(schema="wang_accuracy_dt_native_cache_v1", native_request_sha256=hashlib.sha256(encoded(ctx["request"])).hexdigest(),
        target_sha256=ctx["request"]["filtered_target_sha256"], physics_source_sha256=expected_physics,
        final_lock_sha256=ctx["final_lock"]["sha256"], final_identity_sha256=ctx["request"]["final_identity_sha256"],
        physical_prefixes=selected, parents=parents), ancestry


def future_output_forecast(task, trial_count, repeats, cache):
    require(repeats == native.REPEATS and task in ("3class", "4class"), "Final forecast needs exact R10")
    fresh = trial_count*10-prefix_count(cache)
    require(fresh >= 0, "Too many cached physical prefixes")
    members = {}
    for parent in cache["parents"]:
        for item in parent["files"]:
            require(item["name"] not in members or members[item["name"]] == item, "Conflicting cache payload")
            members[item["name"]] = item
    imported = sum(item["bytes"] for item in members.values())
    new = int(1.5*(fresh*(13 if task == "3class" else 18)+10*9)*2**20)
    return dict(fresh_output_forecast_bytes=new, imported_cache_output_bytes=imported, total_output_forecast_bytes=new+imported,
        cached_physical_repeat_prefixes=prefix_count(cache), fresh_physical_repeat_prefixes=fresh,
        unique_physical_trials=trial_count, cross_job_local_payload_deduplication_assumed=False,
        behavioral_no_image_control_included=False, no_image_DATA_execution_remains_required=True)


def role_output_forecast(ctx, cache):
    """Account once per physical arm, with explicit aliases and shared gates."""
    result = {}
    for trial in ctx["request"]["trials"]:
        physical = ctx["profiles"][trial["id"]]["physical_trial_identity"]
        cached = cache["physical_prefixes"].get(physical, {}).get("repeat_ids", [])
        full = 540 if ctx["task"] == "3class" else 720
        result[trial["id"]] = dict(role_aliases=[name for name, value in ctx["request"]["role_map"].items() if value == trial["id"]],
            full_image_paths=full*10, cached_repeat_ids=list(cached), fresh_repeat_ids=[r for r in native.REPEATS if r not in cached],
            cached_data_batches=len(cached)*full//20, fresh_data_batches=(10-len(cached))*full//20,
            fresh_data_control_output_upper_bound_bytes=int(1.5*(10-len(cached))*(13 if ctx["task"] == "3class" else 18)*2**20))
    return result


def prepare_function():
    source = inspect.getsource(adaptive.prepare)
    source = intrinsic.transformed(source, {
        'overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.adaptive_filtered_wang_hosted_entry import run\\n"':
            'overlays["tools/intrinsic_filtered_wang_native.py"] = (HERE/"intrinsic_filtered_wang_native.py").read_bytes()\n'
            '    overlays["tools/final_native_r10_contract.py"] = (HERE/"final_native_r10_contract.py").read_bytes()\n'
            '    overlays["tools/final_native_r10_hosted_entry.py"] = (HERE/"final_native_r10_hosted_entry.py").read_bytes()\n'
            '    overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.final_native_r10_hosted_entry import run\\n"',
        '"-adaptive-class-"': '"-final-r10-"',
        'cached_batches = len(cache["physical_prefixes"]) * batches': 'cached_batches = prefix_count(cache) * batches',
        '    cache, ancestry = select_cache(ctx, account, parent_banks, numerical, audit, support)':
            '    ctx["base_repo"] = Path(base_repo).resolve()\n'
            '    cache, ancestry = select_cache(ctx, account, parent_banks, numerical, audit, support)',
        'schema="adaptive_filtered_wang_execution_binding_v1"': 'schema=native.BINDING_SCHEMA',
        'overlays["adaptive_execution_binding.json"] = encoded(binding)':
            'binding.update({name:request[name] for name in native.FIELDS})\n'
            '    binding.update(role_map=request["role_map"], trial_profiles=native.portable_profiles(ctx["profiles"]), **native.flags())\n'
            '    overlays["adaptive_execution_binding.json"] = encoded(binding)',
        'adaptive_next_request=ctx["next_request"]': 'final_request=ctx["next_request"]',
        'schema="adaptive_filtered_wang_local_preparation_v1"': 'schema="final_native_R10_local_preparation_v1"',
        'history=ctx["history"]': 'final_lock=ctx["final_lock"]',
        'cache_parent_ancestry=ancestry, execution_binding=binding, storage=budget,':
            'cache_parent_ancestry=ancestry, execution_binding=binding, storage=budget, role_map=request["role_map"], **native.flags(),',
        '(*FROZEN, "adaptive_filtered_wang_gpu.py", "adaptive_filtered_wang_hosted_entry.py")':
            '(*FROZEN, *SEALED, "adaptive_filtered_wang_gpu.py", "adaptive_filtered_wang_hosted_entry.py", "final_native_r10_gpu.py", "final_native_r10_hosted_entry.py")',
    })
    marker = '    preparation = dict(schema="final_native_R10_local_preparation_v1"'
    source = intrinsic.transformed(source, {marker:
        '    future_forecast["per_physical_trial"] = role_output_forecast(ctx, cache)\n'+marker})
    namespace = dict(adaptive.__dict__, __file__=__file__, native=native, SEALED=SEALED, context=context, select_cache=select_cache,
        prefix_count=prefix_count, future_output_forecast=future_output_forecast, role_output_forecast=role_output_forecast,
        storage_forecast=intrinsic.storage_forecast)
    exec(compile(source, __file__+":prepare", "exec"), namespace)
    return namespace["prepare"], source


def prepare(base_repo, final_lock, final_request, output, account, *, parent_banks=(), active_deployments=()):
    verify_sources()
    require(account in adaptive.ACCOUNTS, "Use an existing isolated registered account")
    lock = read(final_lock)
    return prepare_function()[0](base_repo, lock["prepared_run"]["path"], final_request, final_lock, output, account,
                                 parent_banks=parent_banks, active_deployments=active_deployments)


def check_package(sealed, uploaded, archive):
    require(set(uploaded) <= set(NUMERICAL_FILES) | {"tools/"+n for n in RUNTIME_FILES} | DATA_FILES,
            "Undeclared overlay member may replace a frozen capsule module")
    cached = adaptive._check_collected_package(sealed, uploaded, archive)
    for name in ("final_native_r10_contract.py", "final_native_r10_hosted_entry.py", "intrinsic_filtered_wang_native.py"):
        require(uploaded["tools/"+name] == (HERE/name).read_bytes(), "Final portable source differs from sealed package: "+name)
    binding = json.loads(uploaded["adaptive_execution_binding.json"])
    native.identity_extra(sealed["request"], binding)
    return cached, binding


def equal_raw(new_archive, old_archive, new_physical, old_physical, repeats, batches, *, exact_keys=True):
    import numpy as np
    from behavioral.research.final_wang_native import load_archive
    for repeat in repeats:
        for leaf in [*(f"batch-{i:04d}" for i in range(batches)), "control-0", "control-1"]:
            suffix = f"/repeat-{repeat:02d}/{leaf}/"
            new_name, old_name = ("wang_fit/native/trials/"+value+suffix for value in (new_physical, old_physical))
            new_proof, old_proof = read(new_archive.verified[new_name+"verified.json"]), read(old_archive.verified[old_name+"verified.json"])
            new = load_archive(new_archive.verified[new_name+new_proof["activity"]])
            old = load_archive(old_archive.verified[old_name+old_proof["activity"]])
            require(set(old) <= set(new) and (not exact_keys or set(old) == set(new)), "Raw replay keys changed")
            for key in old:
                a, b = np.asarray(new[key]), np.asarray(old[key])
                require(a.dtype == b.dtype and a.shape == b.shape, "Raw replay precision/shape changed: "+key)
                equal = np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "fc" and b.dtype.kind in "fc" else np.array_equal(a, b)
                require(equal, "Actual raw reference/prefix replay differs: "+key)


def device_seconds(proof):
    start, end = proof["native_start"], proof["native_end"]
    require(type(start) in (int, float) and type(end) in (int, float)
            and math.isfinite(start) and math.isfinite(end) and 0 <= start <= end, "Measured native device interval required")
    return end-start


def collect(base_repo, deployment, inventory_path, output):
    verify_sources()
    _, audit = adaptive.modules(base_repo)
    from tools.propose_final_wang_fit import save
    support = adaptive.load_file("filtered_wang_native.py")
    deployment, output = Path(deployment).resolve(), Path(output).resolve()
    sealed = read(deployment)
    preparation = read(deployment.with_name("local_preparation.json"))
    ctx = context(preparation["prepared_run"]["path"], preparation["next_request"]["path"], preparation["final_lock"]["path"], support)
    ctx["base_repo"] = Path(base_repo).resolve()
    require(sealed["request"] == ctx["request"], "Final deployment request differs from the locked request")
    request = audit.read_deployment(sealed)
    archive, inventory_pin = audit.complete_inventory(inventory_path, deployment.parent, request["remote"])
    uploaded = audit.verified_uploaded_overlay(sealed)
    validate_final_overlay(uploaded, ctx, base_repo)
    verify_bootstrap(sealed, uploaded, ctx, base_repo)
    cached, binding = check_package(sealed, uploaded, archive)
    audit.verify_restored_cache(archive, sealed, uploaded)
    identity = dict(schema="filtered_wang_native_identity_v1", task=ctx["task"], package_sha256=sealed["package_sha256"],
        request_sha256=sealed["request_content_sha256"], phase="all", full_images=540 if ctx["task"] == "3class" else 720,
        **native.identity_extra(ctx["request"], binding))
    stage = read(archive.verified["wang_fit/stage_result.json"])
    native.validate_flags(stage)
    published = read(archive.verified["wang_fit/native_stage_measurements.json"])
    ids = [trial["id"] for trial in ctx["request"]["trials"]]
    require(stage["schema"] == "filtered_wang_final_R10_native_stage_v1" and stage["status"] == "native_stage_measured"
            and stage["identity"] == read(archive.verified["wang_fit/source_identity.json"]) == identity
            and stage["accepted"] is False and stage.get("behavioral_no_image_control_complete") is False
            and stage["recommended"] is None and stage["trials"] == ids
            and set(published) == set(ids) and stage["measurements_sha256"] == archive.files["wang_fit/native_stage_measurements.json"]["sha256"],
            "Completed final stage identity or producer summary changed")
    require(not output.exists(), "Final raw review output is immutable")
    output.mkdir(parents=True)
    physics = adaptive.physics_hashes(uploaded)
    records, costs, designs = [], dict(fresh=0., reused=0.), {}
    original_passed = False
    batches = identity["full_images"]//20
    source_archives = {}
    for trial in ctx["request"]["trials"]:
        profile = ctx["profiles"][trial["id"]]
        record = dict(intrinsic_parameters=trial["parameters"], class_gain_spec=trial["class_gain_spec"],
                      physical_trial_identity=profile["physical_trial_identity"])
        result = raw_trial(dict(ctx, raw_deployment=sealed), record, archive, uploaded, native.REPEATS, audit, support)
        require(len(result["proofs"]) == (batches+2)*10, "Incomplete final R10 data/control proof inventory")
        with identities(audit, support, trial["class_gain_spec"], ctx["task"]):
            audit.verify_producer_summary(published, 25., result["arm"], result["physical"], trial["id"], trial["parameters"],
                result["protocol"], tuple(native.REPEATS), "all", list(range(identity["full_images"])), result["job"]["geometry"], result["plan"])
        parent_pin = profile["source_bank"]
        if parent_pin["sha256"] not in source_archives:
            source_archives[parent_pin["sha256"]] = archive_bank(ctx, parent_pin, audit, physics)
        parent_bank, parent_doc, parent_archive, parent_overlay, _ = source_archives[parent_pin["sha256"]]
        parents = [r for r in parent_bank["records"] if r["id"] == profile["source_record_id"]]
        require(len(parents) == 1, "Exact qualifying source record is absent")
        parent_record = parents[0]
        validate_record(parent_record, parent_bank, trial, ctx)
        prefix_repeats = repeat_ids(profile["source_repeat_ids"])
        require({0,1,2} <= set(prefix_repeats) and parent_record["repeat_ids"] == prefix_repeats,
                "Every physical role needs its real qualifying R3 prefix")
        source_result = raw_trial(dict(ctx, raw_deployment=parent_doc), parent_record, parent_archive, parent_overlay, prefix_repeats, audit, support)
        require(source_result["rows"] == checked(profile["source_endpoints"])
                == [r for r in result["rows"] if r["repeat"] in prefix_repeats], "Qualifying R3 endpoints changed")
        equal_raw(archive, parent_archive, result["physical"], profile["physical_trial_identity"], prefix_repeats, batches)
        if trial["id"] == "reference-original":
            old = ctx["baseline"]
            old_archive, _ = audit.complete_inventory(old["inventory"]["path"], Path(old["requests"]["path"]).parent, old["remote"])
            require([r for r in result["rows"] if r["repeat"] == 0] == read(old["endpoints"]["path"]), "Original native R0 endpoints changed")
            equal_raw(archive, old_archive, result["physical"], old["physical_trial_identity"], [0], batches, exact_keys=False)
            original_passed = True
        for name in result["proofs"]:
            costs["reused" if name in cached else "fresh"] += device_seconds(read(archive.verified[name]))
        endpoints = save(output/f"endpoints_{len(records):03d}.json", result["rows"])
        validation = dict(schema=native.VALIDATION_SCHEMA, trial=trial["id"], physical_trial_identity=result["physical"],
            inventory=inventory_pin, source_identity=identity, intrinsic_parameters=trial["parameters"], class_gain_spec=trial["class_gain_spec"],
            **{name:ctx["request"][name] for name in native.FIELDS}, **dict.fromkeys(CONTROL_FLAGS, True),
            fresh_technical_replay_passed=True, qualifying_prefix_replay_passed=True, qualifying_prefix_replay_repeat_ids=[0,1,2],
            verified_data_control_proof_count=len(result["proofs"]), synthetic=False, fantasy=False, **native.flags())
        validation_pin = save(output/f"validation_{len(records):03d}.json", validation)
        records.append(dict(task=ctx["task"], id=trial["id"], intrinsic_parameters=trial["parameters"], class_gain_spec=trial["class_gain_spec"],
            repeat_ids=list(native.REPEATS), physical_trial_identity=result["physical"], geometry_sha256=identity["geometry_sha256"],
            protocol_sha256=identity["protocol_sha256"], filtered_target_sha256=ctx["request"]["filtered_target_sha256"],
            base_bridge_sha256=ctx["request"]["base_bridge_sha256"], endpoints=endpoints, native_controls_eligible=True,
            native_validation=validation_pin, native_validation_sha256=validation_pin["sha256"]))
        designs[trial["id"]] = result["design"]
    require(original_passed and pin(inventory_pin["path"]) == inventory_pin, "Original replay or frozen inventory changed")
    cost = dict(schema="filtered_wang_actual_native_cost_v1", remote=request["remote"], inventory=inventory_pin,
        authoritative_job_wall_seconds=None, wall_seconds_status="pending_authoritative_remote_runtime",
        native_device_seconds=costs["fresh"], reused_native_device_seconds=costs["reused"],
        native_device_seconds_scope="freshly_executed_verified_data_and_control_device_intervals_excludes_cached_work_compilation_and_technical_replay",
        completed_full_corpus_trials=len(records), synthetic=False, fantasy=False)
    cost_pin = save(output/"cost_ledger.json", cost)
    bank = dict(schema=native.BANK_SCHEMA, status="independently_verified_native_bank", final_lock=ctx["final_lock"],
        final_identity_sha256=ctx["request"]["final_identity_sha256"], final_request=ctx["next_request"], role_map=ctx["request"]["role_map"],
        baseline_original_replay_passed=True, baseline_bank=preparation["baseline_bank"], records=records,
        inventory=inventory_pin, source_identity=identity, deployment=pin(deployment), source=pin(__file__), cost_ledger=cost_pin,
        sampling_design=designs, behavioral_no_image_control_complete=False, raw_human_outcomes_used=False,
        remote_submissions=0, new_native_runs=0, **native.flags())
    save(output/"verified_bank.json", bank)
    return bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--final-lock", type=Path)
    parser.add_argument("--final-request", type=Path)
    parser.add_argument("--account", choices=adaptive.ACCOUNTS)
    parser.add_argument("--parent-bank", action="append", type=Path, default=[])
    parser.add_argument("--active-deployment", action="append", type=Path, default=[])
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    if args.collect:
        if args.inventory is None:
            parser.error("--collect requires --inventory")
        value = collect(args.base_repo, args.collect, args.inventory, args.output)
    else:
        if args.final_lock is None or args.final_request is None or args.account is None:
            parser.error("Preparation requires --final-lock, --final-request and --account")
        value = prepare(args.base_repo, args.final_lock, args.final_request, args.output, args.account,
                        parent_banks=args.parent_bank, active_deployments=args.active_deployment)
    print(json.dumps(value))


if __name__ == "__main__":
    main()
