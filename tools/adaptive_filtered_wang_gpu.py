"""Prepare future measured-history Wang requests; no submission authority.

Current jobs and their frozen helpers remain unchanged. Parent caches are
attached by exact private notebook version and manifest, never copied locally.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path, PurePosixPath
import shutil
import sys


HERE = Path(__file__).resolve().parent
# Same isolated registry/profile mapping as the existing account scheduler.
# This mapping contains no credentials and never changes the active account.
ACCOUNTS = dict(yasharrs="yasharrs", yshahir="yshahir", aahm18766="aahm18766",
                yasharrshahir="personal", ibrainbytes="ibrainbytes", barekati77="barekati77",
                hmohammadi03="hmohammadi03")
FROZEN = {
    "filtered_wang_gpu.py": "4b0b98bc79f8f5770da418962fc265e075702139e6860322294f267077156336",
    "filtered_wang_native.py": "f41cfb8ffdf50e4375284d5d1e9d21709ab1c7bb3ea5ffa81b175120d702b63b",
    "filtered_wang_hosted_entry.py": "6391eec79c90afe936b45c981efef0fc263e36ef4d0db031aac9660a5e9815fa",
}
PHYSICS = ("decision/config.py", "decision/synaptic_precision_graph.py", "decision/sized_kinetic_validation.py",
           "behavioral/research/roshan_native_protocol.py", "behavioral/research/wang_accuracy_dt_stage.py",
           "behavioral/research/control_eligibility.py", "tools/final_wang_kaggle_gpu.py",
           "tools/staged_wang_native_runner.py", "tools/filtered_wang_native.py")
NATIVE_FIELDS = {"schema", "task", "phase", "trials", "registration", "paired_plan_sha256",
                 "filtered_target_sha256", "filtered_target_file_sha256", "base_bridge_sha256",
                 "base_evidence_sha256", "baseline_bank_sha256", "scope"}
TELEMETRY = '''
                if sample.returncode == 0:
                    try:
                        from tools.adaptive_filtered_wang_hosted_entry import emit_gpu_progress
                        emit_gpu_progress(self.code, self.root, sample.stdout)
                    except (ValueError, OSError):
                        pass  # A missing diagnostic sample cannot change native physics.
'''


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def pin(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def checked(receipt):
    require(sha(receipt["path"]) == receipt["sha256"], "Pinned local evidence changed")
    return read(receipt["path"])


def load_file(name):
    path = HERE / name
    if name in FROZEN:
        require(sha(path) == FROZEN[name], "A current-job frozen source changed: " + name)
    spec = importlib.util.spec_from_file_location("_adaptive_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def modules(base_repo):
    base_repo = Path(base_repo).resolve()
    sys.path.insert(0, str(base_repo))
    from tools import deploy_wang_accuracy_dt as deploy
    from tools import review_wang_accuracy_dt_native as audit
    require(Path(deploy.__file__).resolve() == base_repo / "tools/deploy_wang_accuracy_dt.py"
            and Path(audit.__file__).resolve() == base_repo / "tools/review_wang_accuracy_dt_native.py",
            "Use a fresh process with the approved numerical checkout")
    return deploy, audit


def telemetry_overlay(source):
    marker = '                print("GPU progress:", sample.stdout.strip().replace("\\n", " | "), flush=True)'
    require(source.count(marker) == 1 and TELEMETRY not in source, "Native telemetry source boundary changed")
    result = source.replace(marker, marker + TELEMETRY)
    require(result.replace(TELEMETRY, "") == source, "Telemetry changed more than its diagnostic hook")
    compile(result, "adaptive_diagnostic_overlay.py", "exec")
    return result


def physics_hashes(overlay):
    result = {}
    for name in PHYSICS:
        data = overlay[name]
        if name == "tools/final_wang_kaggle_gpu.py" and TELEMETRY.encode() in data:
            require(data.count(TELEMETRY.encode()) == 1, "Duplicate diagnostic hook")
            data = data.replace(TELEMETRY.encode(), b"")
        result[name] = hashlib.sha256(data).hexdigest()
    return result


def account_identity(account):
    require(account in ACCOUNTS, "Choose an existing isolated registered account")
    result = dict(account=account, profile=ACCOUNTS[account])
    if account == "hmohammadi03":
        result["credential_store"] = "os_keychain"
    return result


def validate_history_record(record, *, task, target, lock, base, scope, allowed_banks):
    """Authorize continuation from complete independently validated data only."""
    metadata = record["metadata"]
    repeats = record["repeat_ids"]
    images, neurons = (540 if task == "3class" else 720), 1000*int(task[0])
    geometry, protocol = base["geometry"]["geometry_sha256"], base["native_protocol"]["protocol_sha256"]
    require(repeats in ([0], [0, 1, 2]) and metadata.get("schema") == "native_targeted_wang_measurement_v1"
            and metadata.get("actual_native_measurement") is True and metadata.get("native_validated") is True
            and metadata.get("native_controls_eligible") is True and metadata.get("synthetic") is False
            and metadata.get("fantasy") is False and metadata.get("task") == task and metadata.get("scope") == scope
            and metadata.get("target_sha256") == target["target_sha256"]
            and metadata.get("geometry_sha256") == geometry and metadata.get("protocol_sha256") == protocol
            and metadata.get("bridge_sha256") == base["sensory"]["mapping_sha256"]
            and metadata.get("neurons") == neurons and metadata.get("stimulus_duration_ms") == 500.
            and metadata.get("threshold_hz") == 25. and metadata.get("repeat_ids") == repeats
            and metadata.get("residual_normalization") == "registered_margins",
            "Predictions, partial support or mismatched native metadata cannot authorize continuation")
    require(record["native_bank"]["sha256"] in allowed_banks, "History record has no ingested native round")
    bank = checked(record["native_bank"])
    require(bank.get("schema") == "filtered_wang_verified_class_gain_bank_v1"
            and bank.get("status") == "independently_verified_native_bank" and bank.get("baseline_replay_passed") is True
            and bank.get("raw_human_outcomes_used") is False
            and bank["baseline_bank"]["sha256"] == lock["native_bank"]["sha256"]
            and sha(bank["source"]["path"]) == bank["source"]["sha256"]
            and bank["source"]["sha256"] in {FROZEN["filtered_wang_gpu.py"], sha(__file__)},
            "History bank is not independently authenticated")
    candidates = [x for x in bank["records"] if x["id"] == record["id"]]
    require(len(candidates) == 1, "History trial is absent or duplicated in its native bank")
    native = candidates[0]
    require(native["task"] == task and native["repeat_ids"] == repeats and native["native_controls_eligible"] is True
            and native["class_gain_spec"] == record["class_gain_spec"]
            and native["intrinsic_parameters"] == lock["intrinsic_parameters"]
            and native["filtered_target_sha256"] == target["target_sha256"]
            and native["geometry_sha256"] == geometry and native["protocol_sha256"] == protocol
            and native["base_bridge_sha256"] == base["sensory"]["mapping_sha256"]
            and native["endpoints"]["sha256"] == record["endpoints"]["sha256"]
            and native["native_validation"]["sha256"] == record["native_validation"]["sha256"]
            == native["native_validation_sha256"] == metadata["native_validation_sha256"], "History trial ancestry changed")
    validation = checked(record["native_validation"])
    flags = ("kinetic_and_dual_gpu_replay_passed", "runtime_schedule_and_parameters_verified",
             "strict_25_hz_redecoded", "seed_slot_and_full_coverage_verified", "baseline_replay_passed",
             "actual_native_execution")
    require(validation.get("schema") == "filtered_wang_trial_native_validation_v1"
            and validation.get("trial") == record["id"]
            and validation.get("physical_trial_identity") == native["physical_trial_identity"]
            and validation.get("source_identity") == bank["source_identity"]
            and validation["inventory"]["sha256"] == bank["inventory"]["sha256"]
            and all(validation.get(name) is True for name in flags)
            and validation.get("synthetic") is False and validation.get("fantasy") is False,
            "Complete actual native validation and baseline replay are required")
    inventory = checked(bank["inventory"])
    deployment = checked(bank["deployment"])
    identity = bank["source_identity"]
    parent_request = deployment["request"]
    require(inventory.get("status") == "backed_up" and inventory.get("session_status") == "COMPLETE"
            and inventory.get("backup_complete") is True
            and inventory["ref"] == deployment["job"]["kernel_slug"]
            and inventory["version_number"] == deployment["submission"]["version_number"]
            and identity["task"] == task and identity["phase"] == "all" and identity["full_images"] == images
            and identity["geometry_sha256"] == geometry and identity["protocol_sha256"] == protocol
            and identity["package_sha256"] == deployment["package_sha256"]
            and identity["request_sha256"] == deployment["request_content_sha256"]
            == hashlib.sha256(encoded(parent_request)).hexdigest()
            and parent_request["task"] == task and parent_request["phase"] == "all"
            and parent_request["filtered_target_sha256"] == target["target_sha256"]
            and parent_request["filtered_target_file_sha256"] == lock["target"]["sha256"]
            and parent_request["baseline_bank_sha256"] == lock["native_bank"]["sha256"]
            and parent_request["base_bridge_sha256"] == base["sensory"]["mapping_sha256"]
            and parent_request["base_evidence_sha256"] == base["sensory"]["evidence_sha256"],
            "History inventory/source identity is not exact and complete")
    rows = checked(record["endpoints"])
    require(len(rows) == images*len(repeats)
            and {(row["repeat"], row["index"]) for row in rows} == {(r, i) for r in repeats for i in range(images)}
            and all(row["geometry_sha256"] == geometry and row["native_protocol_sha256"] == protocol
                    and row["total_neurons"] == neurons for row in rows), "Complete matched native image coverage is required")
    score = checked(record["score"])
    expected = images*len(repeats)
    require(score.get("schema") == "filtered_wang_accuracy_DT_native_score_v1"
            and score.get("actual_native_objective") is True and score.get("complete_coverage") is True
            and score.get("paired_reference_verified") is True and score.get("confidence_scored") is False
            and score.get("task") == task and score.get("target_sha256") == target["target_sha256"]
            and score.get("repeats") == repeats and score.get("DT_offset_s") == lock["DT_offset_s"]
            and score.get("native_paths") == expected and score["coverage"]["expected_paths"]
            == score["coverage"]["observed_paths"] == expected
            and score["coverage"]["images_per_repeat"] == {str(r): images for r in repeats},
            "A complete actual paired score with the preserved target and DT clock is required")


def context(prepared_path, next_path, history_path, support):
    prepared_pin, next_pin, history_pin = pin(prepared_path), pin(next_path), pin(history_path)
    prepared, envelope, history = read(prepared_path), read(next_path), read(history_path)
    task = envelope.get("task")
    require(prepared.get("schema") == "filtered_DT3_C1_native_fitting_run_v1"
            and prepared.get("scope") == "filtered_DT3_C1_full_cohort_fit"
            and prepared.get("accepted") is False and prepared.get("raw_human_upload_allowed") is False,
            "Use the current full-cohort filtered preparation")
    require(task in ("3class", "4class") and envelope.get("schema") == "filtered_wang_next_native_request_v1"
            and envelope.get("actual_native_measurements_required") is True and envelope.get("accepted") is False
            and envelope.get("final_identity_locked") is False and envelope.get("remote_submissions") == 0,
            "An actual advance-controller next request is required")
    require(history.get("schema") == "filtered_wang_actual_native_history_v1" and history["task"] == task
            and history["accepted"] is False and history.get("rounds") and history.get("records")
            and history["next_request"]["sha256"] == next_pin["sha256"]
            and history["prepared_run"]["sha256"] == prepared_pin["sha256"]
            and history["scope"] == envelope["scope"] == prepared["scope"],
            "The next request must be emitted by this measured native history")
    pins = prepared["tasks"][task]
    target, lock = checked(pins["target"]), checked(pins["reference_lock"])
    require(lock["schema"] == "filtered_DT3_C1_reference_and_clock_lock_v1"
            and lock["DT_slope"] == 1. and lock["offset_frozen_for_all_candidates"] is True
            and lock["fitted_DT_regression"] is False and lock["fitted_probabilistic_choice_readout"] is False
            and lock["target"]["sha256"] == pins["target"]["sha256"], "The preserved native reference/clock changed")
    baseline = checked(lock["native_bank"])
    base = checked(baseline["registration"])["tasks"][task]
    request = envelope["native_request"]
    require(set(request) == NATIVE_FIELDS and request["schema"] == "wang_accuracy_dt_native_requests_v1"
            and request["task"] == task and request["phase"] == "all"
            and request["filtered_target_sha256"] == target["target_sha256"] == envelope["target_sha256"] == history["target_sha256"]
            and request["filtered_target_file_sha256"] == pins["target"]["sha256"]
            and request["baseline_bank_sha256"] == lock["native_bank"]["sha256"]
            and request["registration"] == baseline["registration"]
            and request["paired_plan_sha256"] == baseline["paired_plan"]["sha256"]
            and request["base_bridge_sha256"] == base["sensory"]["mapping_sha256"]
            and request["base_evidence_sha256"] == base["sensory"]["evidence_sha256"],
            "Target, input, baseline or matched physical plan changed")
    trials = request["trials"]
    repeats = trials[0]["repeat_ids"] if trials else None
    require(len(trials) == 2 and repeats in ([0], [0, 1, 2])
            and trials[0]["id"] == "reference-zero"
            and trials[0]["class_gain_spec"] == support.zero_gain_spec(int(task[0])),
            "Use one zero reference and one candidate at a matched R1/R3 tier")
    for trial in trials:
        require(set(trial) == {"id", "parameters", "repeat_ids", "threshold_hz", "thresholds_hz", "class_gain_spec"}
                and trial["parameters"] == lock["intrinsic_parameters"] == baseline["parameters"]
                and trial["repeat_ids"] == repeats and trial["threshold_hz"] == 25. and trial["thresholds_hz"] == [25.],
                "Only the fixed-circuit bounded bridge stage is permitted")
        support.validate_gain_spec(trial["class_gain_spec"], int(task[0]))
    require(trials[1]["class_gain_spec"] != trials[0]["class_gain_spec"]
            and len({t["id"] for t in trials}) == len(trials), "Duplicate or zero candidate")
    allowed_banks = {event["native_bank"]["sha256"] for event in history["rounds"]}
    for record in history["records"]:
        validate_history_record(record, task=task, target=target, lock=lock, base=base,
                                scope=prepared["scope"], allowed_banks=allowed_banks)
    return dict(task=task, prepared=prepared_pin, next_request=next_pin, history=history_pin,
                target=pins["target"], lock=lock, baseline=baseline, base=base, request=request,
                history_document=history)


def select_cache(ctx, owner, bank_paths, expected_physics, audit, support):
    """Bind only independently verified complete repeat-0 physical prefixes."""
    request, baseline, task = ctx["request"], ctx["baseline"], ctx["task"]
    from behavioral.research.wang_accuracy_dt_stage import activity_identity
    plan = checked(baseline["paired_plan"])
    expected = {support.gain_identity(activity_identity(t["parameters"], ctx["base"]["geometry"],
        ctx["base"]["native_protocol"], plan["phase_manifest_sha256"]), t["class_gain_spec"]): t
        for t in request["trials"]}
    selected, parents, ancestry = {}, [], []
    known_files = {}
    allowed_banks = {event["native_bank"]["sha256"] for event in ctx["history_document"]["rounds"]}
    for path in bank_paths:
        bank_pin, bank = pin(path), read(path)
        require(bank_pin["sha256"] in allowed_banks, "Cache parent was not ingested into the measured history")
        require(bank["schema"] == "filtered_wang_verified_class_gain_bank_v1"
                and bank["status"] == "independently_verified_native_bank" and bank["baseline_replay_passed"] is True
                and bank["baseline_bank"]["sha256"] == request["baseline_bank_sha256"], "Unverified or different cache baseline")
        require(sha(bank["source"]["path"]) == bank["source"]["sha256"], "Independent parent collector source changed")
        doc = checked(bank["deployment"])
        if doc["job"]["account"] != owner:
            continue
        require(doc["status"] == "exact_private_v1" and doc["submission"]["version_number"] == 1
                and doc["original_payload"]["sha256"] == ctx["base"]["capsule"]["sha256"],
                "Cache must come from the same owner's exact private version/input")
        old = doc["request"]
        require({k: v for k, v in old.items() if k != "trials"} == {k: v for k, v in request.items() if k != "trials"}
                and checked(doc["plan"]) == plan, "Cache request differs in target, evidence, source plan or protocol")
        overlay = audit.verified_uploaded_overlay(doc)
        require(physics_hashes(overlay) == expected_physics, "Cached traces used different numerical worker sources")
        attestation = read(Path(bank["deployment"]["path"]).with_name("official_start_attestation.json"))
        require(attestation["ref"] == doc["job"]["kernel_slug"] and attestation["version_number"] == 1
                and attestation["is_private"] is True and attestation["machine_shape"] == "NvidiaTeslaT4"
                and attestation["source_fingerprint"] == doc["source_fingerprint"], "Cache lost its official private-source attestation")
        remote = dict(ref=doc["job"]["kernel_slug"], version=1, owner=owner, job=doc["job"]["job"])
        archive, _ = audit.complete_inventory(bank["inventory"]["path"], Path(bank["deployment"]["path"]).parent, remote)
        keep = set()
        for record in bank["records"]:
            physical = record["physical_trial_identity"]
            if physical not in expected or physical in selected:
                continue
            trial = expected[physical]
            require(record["class_gain_spec"] == trial["class_gain_spec"]
                    and record["intrinsic_parameters"] == trial["parameters"] and 0 in record["repeat_ids"]
                    and record["geometry_sha256"] == ctx["base"]["geometry"]["geometry_sha256"]
                    and record["protocol_sha256"] == ctx["base"]["native_protocol"]["protocol_sha256"]
                    and record["filtered_target_sha256"] == request["filtered_target_sha256"]
                    and record["base_bridge_sha256"] == request["base_bridge_sha256"]
                    and record["native_controls_eligible"] is True, "Cached physical identity differs")
            validation = checked(record["native_validation"])
            require(all(validation.get(k) is True for k in ("kinetic_and_dual_gpu_replay_passed",
                "runtime_schedule_and_parameters_verified", "strict_25_hz_redecoded",
                "seed_slot_and_full_coverage_verified", "baseline_replay_passed", "actual_native_execution")),
                "Cached prefix lacks full independent native validation")
            rows = [x for x in checked(record["endpoints"]) if x["repeat"] == 0]
            require(len(rows) == (540 if task == "3class" else 720)
                    and {x["index"] for x in rows} == set(range(len(rows))), "Partial cached native coverage")
            prefix = f"wang_fit/native/trials/{physical}/repeat-00/"
            names = {name for name in archive.verified if name.startswith(prefix)}
            required = {prefix+f"batch-{i:04d}/verified.json" for i in range(len(plan["repeats"][0]["batches"]))}
            required.update({prefix+f"control-{i}/verified.json" for i in range(2)})
            require(required <= names, "Complete data and gain-bound control prefixes are required")
            keep.update(names)
            selected[physical] = dict(parent=remote, bank=bank_pin, repeat_ids=[0], class_gain_spec=trial["class_gain_spec"])
        if not keep:
            continue
        keep.update(name for name in archive.verified if name.startswith("wang_fit/native/sessions/"))
        files = []
        for name in sorted(keep):
            row = archive.files[name]
            require(row["currently_published"] and row["backup_status"] in ("downloaded", "verified"), "Unpublished cache member")
            relative = name.removeprefix("wang_fit/")
            item = dict(name=relative, bytes=row["downloaded_bytes"], sha256=row["sha256"])
            require(relative not in known_files or known_files[relative] == item, "Conflicting identical cache path")
            known_files[relative] = item
            files.append(item)
        parents.append(dict(ref=remote["ref"], version=1, files=files))
        ancestry.append(dict(bank=bank_pin, deployment=bank["deployment"], inventory=bank["inventory"]))
    manifest = dict(schema="wang_accuracy_dt_native_cache_v1", native_request_sha256=support.digest(request),
                    target_sha256=request["filtered_target_sha256"], physics_source_sha256=expected_physics,
                    physical_prefixes=selected, parents=parents)
    return manifest, ancestry


def storage_forecast(directory, active_deployments, *, active_total_mib=160, reserve_mib=512):
    """Already downloaded active outputs are counted once, not twice."""
    total = active_total_mib * 2**20
    receipts, downloaded = [], 0
    seen = set()
    for deployment in active_deployments:
        doc = read(deployment)
        require(doc["status"] == "exact_private_v1", "Active storage forecast requires exact submitted deployments")
        inv_path = Path(deployment).parent / "artifact_inventory" / (doc["job"]["job"] + ".json")
        if inv_path.exists():
            inv = read(inv_path)
            require(inv["ref"] == doc["job"]["kernel_slug"] and inv["version_number"] == 1, "Active inventory identity differs")
            receipts.append(pin(inv_path))
            for row in inv["files"]:
                path = row.get("local_path")
                if path and path not in seen and row.get("backup_status") in ("downloaded", "verified"):
                    seen.add(path)
                    local = Path(path).resolve()
                    require(local.is_relative_to(Path(deployment).resolve().parent / "artifact_backups"),
                            "Active storage member escaped its submitted-job backup")
                    if sys.platform == "win32" and not str(local).startswith("\\\\?\\"):
                        local = Path("\\\\?\\"+str(local))
                    # An inventory claim without its actual local bytes cannot
                    # reduce the remaining-output reserve.
                    if local.is_file() and local.stat().st_size == row.get("downloaded_bytes"):
                        downloaded += row["downloaded_bytes"]
    free = shutil.disk_usage(Path(directory).resolve()).free
    pending = max(0, total-downloaded)
    small_artifact_budget = 4 * 2**20
    require(free-pending-small_artifact_budget >= reserve_mib*2**20, "Active-output forecast and reserve leave no preparation budget")
    return dict(free_bytes=free, active_total_output_forecast_bytes=total, active_already_downloaded_bytes=downloaded,
                active_remaining_forecast_bytes=pending, active_inventory_receipts=receipts,
                preparation_artifact_budget_bytes=small_artifact_budget, reserve_bytes=reserve_mib*2**20,
                future_execution_admitted=False)


def future_output_forecast(task, trial_count, repeat_ids, cache):
    """Restored remote cache members also need a new exact-version backup."""
    full_repeat_bytes = (13 if task == "3class" else 18)*2**20
    fresh_repeats = trial_count*len(repeat_ids)-len(cache["physical_prefixes"])
    require(fresh_repeats >= 0, "Cache exceeds the requested physical repeat prefixes")
    members = {item["name"]: item for parent in cache["parents"] for item in parent["files"]}
    imported_bytes = sum(item["bytes"] for item in members.values())
    fresh_forecast = int(1.5*(fresh_repeats*full_repeat_bytes+len(repeat_ids)*9*2**20))
    return dict(fresh_output_forecast_bytes=fresh_forecast, imported_cache_output_bytes=imported_bytes,
                total_output_forecast_bytes=fresh_forecast+imported_bytes,
                cross_job_local_payload_deduplication_assumed=False)


def prepare(base_repo, prepared, next_request, history, output, account, *, parent_banks=(), active_deployments=()):
    support, frozen = load_file("filtered_wang_native.py"), load_file("filtered_wang_gpu.py")
    # Its current-job entry is pinned as bytes; executing it here would import
    # the numerical checkout before the approved module path is installed.
    require(sha(HERE/"filtered_wang_hosted_entry.py") == FROZEN["filtered_wang_hosted_entry.py"],
            "A current-job frozen entry changed")
    deploy, audit = modules(base_repo)
    ctx = context(prepared, next_request, history, support)
    task, request, baseline, base = ctx["task"], ctx["request"], ctx["baseline"], ctx["base"]
    budget = storage_forecast(output if Path(output).exists() else Path(output).parent, active_deployments)
    auth = account_identity(account)
    capsule = base["capsule"]
    require(pin(capsule["path"]) == capsule, "Frozen source capsule changed")
    preflight = checked(baseline["requests"])["preflight"]
    config = checked(checked(preflight)["files"][task]["native_job"])
    plan = checked(baseline["paired_plan"])
    plan_bytes = encoded(plan)
    require(hashlib.sha256(plan_bytes).hexdigest() == request["paired_plan_sha256"], "Canonical paired plan bytes differ")
    overlays = {name: (Path(base_repo) / name).read_bytes() for name in deploy.NATIVE_FILES}
    overlays["tools/final_wang_kaggle_gpu.py"] = telemetry_overlay(support.worker_overlay(overlays["tools/final_wang_kaggle_gpu.py"].decode())).encode()
    overlays["tools/staged_wang_native_runner.py"] = support.staged_overlay(overlays["tools/staged_wang_native_runner.py"].decode()).encode()
    overlays["tools/filtered_wang_native.py"] = (HERE / "filtered_wang_native.py").read_bytes()
    overlays["tools/adaptive_filtered_wang_hosted_entry.py"] = (HERE / "adaptive_filtered_wang_hosted_entry.py").read_bytes()
    overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.adaptive_filtered_wang_hosted_entry import run\n"
    numerical = physics_hashes(overlays)
    cache, ancestry = select_cache(ctx, account, parent_banks, numerical, audit, support)
    if cache["parents"]:
        overlays["import_native_cache.json"] = encoded(cache)
    request_bytes = encoded(request)
    overlays.update({"base_job.json": encoded(config), "paired_plan.json": plan_bytes,
                     "accuracy_dt_native_request.json": request_bytes})
    identity = support.digest(dict(native_request_sha256=hashlib.sha256(request_bytes).hexdigest(),
        source_capsule=capsule["sha256"], builder=sha(__file__),
        next_request=ctx["next_request"]["sha256"], owner=account,
        overlays={name: hashlib.sha256(data).hexdigest() for name, data in overlays.items()}))
    slug = ("t11" if task == "3class" else "w0") + "-adaptive-class-" + identity[:12]
    batches = len(plan["repeats"][0]["batches"])
    cached_batches = len(cache["physical_prefixes"]) * batches
    total_batches = len(request["trials"]) * len(request["trials"][0]["repeat_ids"]) * batches
    binding = dict(schema="adaptive_filtered_wang_execution_binding_v1", task=task, ref=f"{account}/{slug}",
        version_number=1, native_request_sha256=hashlib.sha256(request_bytes).hexdigest(),
        next_request_file_sha256=ctx["next_request"]["sha256"],
        cache_manifest_sha256=hashlib.sha256(encoded(cache)).hexdigest() if cache["parents"] else None,
        total_data_batches=total_batches, cached_data_batches=cached_batches,
        fresh_data_batches=total_batches-cached_batches, exact_matched_repeat_ids=request["trials"][0]["repeat_ids"])
    overlays["adaptive_execution_binding.json"] = encoded(binding)
    for name, data in overlays.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    run_dir = Path(output).resolve() / account / slug
    require(not run_dir.exists(), "Adaptive package is immutable; this incarnation already exists")
    run_dir.mkdir(parents=True)
    package, book = deploy.notebook(run_dir / "fit.ipynb", capsule, overlays, task, base["geometry"])
    (run_dir / "paired_plan.json").write_bytes(plan_bytes)
    dataset_slug = ("t11" if task == "3class" else "w0") + "-wang-v50-" + capsule["sha256"][:12]
    dataset = dict(ref=f"{account}/{dataset_slug}", version=1, is_private=True)
    job = dict(job=slug, task=task, **auth, kernel_slug=binding["ref"], directory=str(run_dir),
        notebook_sha256=book["sha256"], expected_version_number=1,
        expected_input_versions={dataset_slug: dict(owner=account, version=1)})
    parents = [{"ref": p["ref"], "version": p["version"]} for p in cache["parents"]]
    metadata = dict(id=job["kernel_slug"], title=slug, code_file="fit.ipynb", language="python", kernel_type="notebook",
        is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, machine_shape="NvidiaTeslaT4",
        dataset_sources=[dataset["ref"]], kernel_sources=[f"{p['ref']}/{p['version']}" for p in parents], competition_sources=[])
    deploy.kaggle.write_json(run_dir / "kernel-metadata.json", metadata)
    _, text, fingerprint = deploy.kaggle.prepare_job(job)
    require(len(text.encode()) < 1_000_000, "Notebook exceeds the private source size limit")
    doc = dict(schema="wang_accuracy_dt_private_deployment_v1", task=task, phase="all", preflight=preflight,
        dataset=dataset, original_payload=dict(remote_name=Path(capsule["path"]).name,
        bytes=Path(capsule["path"]).stat().st_size, sha256=capsule["sha256"]),
        job=job, notebook=book, plan=pin(run_dir / "paired_plan.json"), request=request,
        request_content_sha256=hashlib.sha256(request_bytes).hexdigest(), package_sha256=package,
        parents=parents, source_fingerprint=fingerprint, status="prepared_local", adaptive_next_request=ctx["next_request"],
        private_input_status="requires_same_owner_exact_private_v1_full_readback_before_submission",
        submission_admitted=False, future_execution_requires_new_disk_quota_and_identity_preflight=True)
    deploy.kaggle.write_json(run_dir / "deployment.json", doc)
    future_forecast = future_output_forecast(task, len(request["trials"]), request["trials"][0]["repeat_ids"], cache)
    preparation = dict(schema="adaptive_filtered_wang_local_preparation_v1", deployment=pin(run_dir / "deployment.json"),
        prepared_run=ctx["prepared"], next_request=ctx["next_request"], history=ctx["history"], target=ctx["target"],
        baseline_bank=ctx["lock"]["native_bank"], source_capsule=capsule, physics_source_sha256=numerical,
        cache_parent_ancestry=ancestry, execution_binding=binding, storage=budget,
        future_execution_output_forecast_bytes=future_forecast["total_output_forecast_bytes"],
        future_execution_output_forecast=future_forecast, local_cache_payload_bytes_copied=0,
        target_values_uploaded=False, optimizer_diagnostics_uploaded=False, raw_human_uploaded=False,
        source_modules={name: pin(HERE/name) for name in (*FROZEN, "adaptive_filtered_wang_gpu.py", "adaptive_filtered_wang_hosted_entry.py")},
        notebook_bytes=len(text.encode()), remote_submissions=0)
    deploy.kaggle.write_json(run_dir / "local_preparation.json", preparation)
    return preparation


def _check_collected_package(sealed, uploaded, archive):
    binding = json.loads(uploaded["adaptive_execution_binding.json"])
    require(uploaded["tools/adaptive_filtered_wang_hosted_entry.py"] == (HERE/"adaptive_filtered_wang_hosted_entry.py").read_bytes(),
            "Adaptive collector/entry source differs from its sealed package")
    require(binding["ref"] == sealed["job"]["kernel_slug"] and binding["version_number"] == 1
            and binding["native_request_sha256"] == sealed["request_content_sha256"], "Adaptive execution binding differs")
    cache = json.loads(uploaded["import_native_cache.json"]) if "import_native_cache.json" in uploaded else {"parents": []}
    require((binding["cache_manifest_sha256"] is None) == (not cache["parents"]), "Cache scope changed")
    if cache["parents"]:
        require(hashlib.sha256(uploaded["import_native_cache.json"]).hexdigest() == binding["cache_manifest_sha256"]
                and cache["native_request_sha256"] == sealed["request_content_sha256"]
                and cache["physics_source_sha256"] == physics_hashes(uploaded), "Cache numerical/request identity changed")
    cached = {"wang_fit/"+item["name"] for p in cache["parents"] for item in p["files"]}
    fresh = read(archive.verified["wang_fit/fresh_technical_gate_receipt.json"])
    plan = checked(sealed["plan"])
    seeds = {plan["repeats"][r]["seed"] for r in sealed["request"]["trials"][0]["repeat_ids"]}
    require(fresh["schema"] == "adaptive_filtered_wang_fresh_gates_v1"
            and fresh["request_sha256"] == sealed["request_content_sha256"] and fresh["ref"] == binding["ref"]
            and fresh["version_number"] == 1 and {r["seed"] for r in fresh["sessions"]} == seeds,
            "Every requested seed must have a fresh technical gate receipt")
    for row in fresh["sessions"]:
        name = "wang_fit/"+row["approval"]
        require(name not in cached and archive.files[name]["sha256"] == row["sha256"], "Technical replay was copied rather than freshly run")
        path = PurePosixPath(row["approval"])
        parts = path.parts
        require(len(parts) == 6 and parts[:2] == ("native", "sessions")
                and len(parts[2]) == 32 and all(c in "0123456789abcdef" for c in parts[2])
                and parts[3] == str(row["seed"]) and parts[4:] == ("replay", "approved.json"),
                "Fresh technical approval has an invalid physical seed/session path")
        approval = read(archive.verified[name])
        require(approval["seed"] == row["seed"], "Fresh technical approval belongs to another physical seed")
    return cached


def collector_function():
    """Narrow checked transformation of the frozen independent R1 collector."""
    frozen = load_file("filtered_wang_gpu.py")
    source = inspect.getsource(frozen.collect)
    def replace(old, new):
        nonlocal source
        require(source.count(old) == 1, "Frozen collector boundary changed: " + old[:65])
        source = source.replace(old, new)
    replace('    published = read(archive.verified["wang_fit/native_stage_measurements.json"])',
            '    cached_members = _check_collected_package(sealed, uploaded, archive)\n'
            '    audit.verify_restored_cache(archive, sealed, uploaded)\n'
            '    repeats = tuple(sealed["request"]["trials"][0]["repeat_ids"])\n'
            '    support.require(repeats in ((0,), (0, 1, 2)), "Matched R1/R3 tier required")\n'
            '    published = read(archive.verified["wang_fit/native_stage_measurements.json"])')
    replace('    records, zero_passed, native_device_seconds = [], False, 0.',
            '    records, zero_passed, native_device_seconds, reused_native_device_seconds = [], False, 0., 0.')
    replace('            seeds = {plan["repeats"][0]["seed"]}',
            '            seeds = {plan["repeats"][r]["seed"] for r in repeats}')
    replace('trial["repeat_ids"] == [0]', 'trial["repeat_ids"] == list(repeats)')
    replace('trial["parameters"], (0,), "all", [25.],', 'trial["parameters"], repeats, "all", [25.],')
    replace('job["geometry"], (0,))', 'job["geometry"], repeats)')
    replace('protocol, (0,), "all", image_ids,', 'protocol, repeats, "all", image_ids,')
    replace('                        native_device_seconds += proof["native_end"] - proof["native_start"]',
            '                        if name in cached_members:\n'
            '                            reused_native_device_seconds += proof["native_end"] - proof["native_start"]\n'
            '                        else:\n'
            '                            native_device_seconds += proof["native_end"] - proof["native_start"]')
    replace('current_spec == zero_spec and rows == read(baseline["endpoints"]["path"])',
            'current_spec == zero_spec and [r for r in rows if r["repeat"] == 0] == read(baseline["endpoints"]["path"])')
    replace('intrinsic_parameters=trial["parameters"], repeat_ids=[0],',
            'intrinsic_parameters=trial["parameters"], repeat_ids=list(repeats),')
    replace('native_device_seconds=native_device_seconds,',
            'native_device_seconds=native_device_seconds, reused_native_device_seconds=reused_native_device_seconds,')
    replace('"sum_of_verified_data_and_control_device_intervals_excludes_compilation_and_technical_replay"',
            '"freshly_executed_verified_data_and_control_device_intervals_excludes_cached_work_compilation_and_technical_replay"')
    replace('source=bind(__file__), cost_ledger=cost_pin,',
            'source=bind(__file__), cost_ledger=cost_pin, adaptive_next_request=sealed["adaptive_next_request"],')
    namespace = dict(frozen.__dict__)
    namespace.update(__file__=__file__, _check_collected_package=_check_collected_package)
    exec(compile(source, __file__+":adaptive_collect", "exec"), namespace)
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
