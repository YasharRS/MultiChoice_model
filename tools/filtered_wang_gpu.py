"""Prepare immutable full native class-scaling notebooks without remote action.

Run this file directly with a numerical Python and --base-repo pointing at the
reviewed c119e37 checkout. Submission/collection use that checkout's existing
exact-version tools after independent review and private-input verification.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile


def load_support():
    path = Path(__file__).with_name("filtered_wang_native.py")
    spec = importlib.util.spec_from_file_location("filtered_native_support", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def bind(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def prepare(base_repo, model_parameters, output, target, task, account):
    support = load_support()
    base_repo, output = Path(base_repo).resolve(), Path(output).resolve()
    support.require((base_repo / "tools/deploy_wang_accuracy_dt.py").is_file(), "Approved native builder required")
    sys.path.insert(0, str(base_repo))
    from tools import deploy_wang_accuracy_dt as deploy
    from behavioral.research.wang_accuracy_dt_stage import verify_compact_plan

    models = read(model_parameters)
    model = models["models"][task]
    bank_receipt = model["native_bank"]
    support.require(bind(bank_receipt["path"]) == bank_receipt, "Current native baseline bank changed")
    bank = read(bank_receipt["path"])
    for key in ("paired_plan", "registration", "inventory", "endpoints"):
        support.require(bind(bank[key]["path"]) == bank[key], "Native baseline receipt changed: " + key)
    support.require(bank["status"] == "independently_verified_native_bank" and bank["phase"] == "all"
                    and bank["repeat_ids"] == [0] and bank["threshold_hz"] == 25.
                    and bank["parameters"] == model["intrinsic_parameters"], "Current full native baseline required")
    inventory = read(bank["inventory"]["path"])
    support.require(inventory["session_status"] == "COMPLETE" and inventory["backup_complete"],
                    "Full native baseline must have complete exact backup")
    registration = read(bank["registration"]["path"])
    base = registration["tasks"][task]
    capsule = base["capsule"]
    support.require(bind(capsule["path"]) == capsule, "Frozen sensory capsule changed")
    parent_deploy = read(bank["requests"]["path"])
    preflight = parent_deploy["preflight"]
    support.require(bind(preflight["path"]) == preflight, "Original preparation changed")
    config_receipt = read(preflight["path"])["files"][task]["native_job"]
    support.require(bind(config_receipt["path"]) == config_receipt, "Sealed native job changed")
    config, compact = read(config_receipt["path"]), read(bank["paired_plan"]["path"])
    verify_compact_plan(compact, task)
    size = 540 if task == "3class" else 720
    endpoints = read(bank["endpoints"]["path"])
    support.require(len(endpoints) == size and {x["index"] for x in endpoints} == set(range(size)),
                    "Every full-corpus image must have one native endpoint")
    with ZipFile(capsule["path"]) as archive:
        manifest = json.loads(archive.read("hosted_manifest.json"))
        support.require(manifest["raw_human_records_included"] is False
                        and manifest["image_level_human_outcomes_included"] is False,
                        "Raw or image-level human data cannot be uploaded")
        support.require(set(archive.namelist()) == set(manifest["files"]) | {"hosted_manifest.json"},
                        "Unregistered capsule member")
        for name, expected in manifest["files"].items():
            support.require(hashlib.sha256(archive.read(name)).hexdigest() == expected, "Capsule member changed")
    cpu_checks = support.overlay_checks(base_repo)
    k = int(task[0])
    coordinates = [[0.] * (k - 1)]
    for axis in range(k - 1):
        v = [0.] * (k - 1)
        v[axis] = .05
        coordinates.append(v)
    trials = [dict(id="reference-zero" if index == 0 else f"v{index}-plus005",
                   parameters=model["intrinsic_parameters"], repeat_ids=[0], threshold_hz=25., thresholds_hz=[25.],
                   class_gain_spec=support.gain_spec(v, k)) for index, v in enumerate(coordinates)]
    compact_bytes = encoded(compact)
    request = dict(schema="wang_accuracy_dt_native_requests_v1", task=task, phase="all", trials=trials,
                   registration=bank["registration"], paired_plan_sha256=hashlib.sha256(compact_bytes).hexdigest(),
                   filtered_target_sha256=read(target)["target_sha256"], filtered_target_file_sha256=sha(target),
                   base_bridge_sha256=base["sensory"]["mapping_sha256"],
                   base_evidence_sha256=base["sensory"]["evidence_sha256"],
                   baseline_bank_sha256=bank_receipt["sha256"],
                   scope="full_current_corpus_filtered_DT3_C1_local_score")
    overlays = {name: (base_repo / name).read_bytes() for name in deploy.NATIVE_FILES}
    overlays["tools/final_wang_kaggle_gpu.py"] = support.worker_overlay(overlays["tools/final_wang_kaggle_gpu.py"].decode()).encode()
    overlays["tools/staged_wang_native_runner.py"] = support.staged_overlay(overlays["tools/staged_wang_native_runner.py"].decode()).encode()
    for name in ("filtered_wang_native.py", "filtered_wang_hosted_entry.py"):
        overlays["tools/" + name] = Path(__file__).with_name(name).read_bytes()
    overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.filtered_wang_hosted_entry import run\n"
    overlays.update({"base_job.json": encoded(config), "paired_plan.json": compact_bytes,
                     "accuracy_dt_native_request.json": encoded(request)})
    for name, data in overlays.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    incarnation = support.digest(dict(base_capsule=capsule["sha256"], preparation_builder_sha256=sha(__file__),
                                      overlays={n: hashlib.sha256(x).hexdigest() for n, x in overlays.items()}))
    prefix = "t11" if task == "3class" else "w0"
    slug = f"{prefix}-dt3-c1-class-{incarnation[:12]}"
    run_dir = output / account / slug
    support.require(not run_dir.exists(), "Immutable package directory already exists")
    output.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output).free
    # Original capsules remain in place; local packages do not duplicate them.
    forecast = (64 if task == "3class" else 96) * 2**20
    support.require(free - forecast > 512 * 2**20, "Disk forecast would consume the 512 MiB reserve")
    run_dir.mkdir(parents=True)
    package, book = deploy.notebook(run_dir / "fit.ipynb", capsule, overlays, task, base["geometry"])
    (run_dir / "paired_plan.json").write_bytes(compact_bytes)
    dataset_slug = f"{prefix}-wang-v50-{capsule['sha256'][:12]}"
    dataset = dict(ref=f"{account}/{dataset_slug}", version=1, is_private=True)
    job = dict(job=slug, task=task, account=account, profile=account, kernel_slug=f"{account}/{slug}",
               directory=str(run_dir), notebook_sha256=book["sha256"], expected_version_number=1,
               expected_input_versions={dataset_slug: dict(owner=account, version=1)})
    if account == "hmohammadi03":
        job["credential_store"] = "os_keychain"
    metadata = dict(id=job["kernel_slug"], title=slug, code_file="fit.ipynb", language="python", kernel_type="notebook",
                    is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                    machine_shape="NvidiaTeslaT4", dataset_sources=[dataset["ref"]], kernel_sources=[], competition_sources=[])
    deploy.kaggle.write_json(run_dir / "kernel-metadata.json", metadata)
    _, notebook_source, fingerprint = deploy.kaggle.prepare_job(job)
    support.require(len(notebook_source.encode()) < 1_000_000, "Notebook exceeds one megabyte")
    original_payload = dict(remote_name=Path(capsule["path"]).name, bytes=Path(capsule["path"]).stat().st_size,
                            sha256=capsule["sha256"])
    doc = dict(schema="wang_accuracy_dt_private_deployment_v1", task=task, phase="all", preflight=preflight,
               dataset=dataset, original_payload=original_payload, job=job, notebook=book,
               plan=bind(run_dir / "paired_plan.json"), request_content_sha256=hashlib.sha256(encoded(request)).hexdigest(),
               package_sha256=package, request=request, parents=[], source_fingerprint=fingerprint,
               status="prepared_local", private_input_status="requires_exact_remote_readback_before_submission")
    deploy.kaggle.write_json(run_dir / "deployment.json", doc)
    local = dict(schema="filtered_wang_local_preparation_v1", deployment=bind(run_dir / "deployment.json"),
                 current_model_parameters=bind(model_parameters), baseline_bank=bank_receipt, target=bind(target),
                 source_capsule=capsule, original_aggregate_files_in_source_capsule=True,
                 old_objective_files_skipped_by_bootstrap=True, filtered_target_uploaded=False, raw_human_uploaded=False,
                 source_modules={name: bind(Path(__file__).with_name(name)) for name in
                                 ("filtered_wang_gpu.py", "filtered_wang_native.py", "filtered_wang_hosted_entry.py")},
                 cpu_checks=cpu_checks, full_image_count=size, full_trials=len(trials),
                 disk=dict(free_before_bytes=free, output_forecast_bytes=forecast, reserve_bytes=512 * 2**20),
                 notebook_bytes=len(notebook_source.encode()), remote_submissions=0)
    deploy.kaggle.write_json(run_dir / "local_preparation.json", local)
    return local


def collect(base_repo, deployment, inventory_path, output):
    """Verify full CUDA transport, gates, raw data and archived zero equivalence.

    This reuses the original independent verifier. Its three identity functions
    are locally wrapped with the canonical class specification and restored in
    a finally block; numerical checks and tolerances remain unchanged.
    """
    import numpy as np
    from threadpoolctl import threadpool_limits

    support = load_support()
    sys.path.insert(0, str(Path(base_repo).resolve()))
    from tools import review_wang_accuracy_dt_native as audit
    from tools import review_sized_wang_hosted as sized
    from tools import final_wang_kaggle_gpu as gpu
    from tools.propose_final_wang_fit import save
    from tools.sized_wang_hosted_entry import verify_rows
    from behavioral.research.final_wang_native import load_archive

    deployment, output = Path(deployment).resolve(), Path(output).resolve()
    sealed = read(deployment)
    request = audit.read_deployment(sealed)
    registration, job, plan, evidence, gain = audit.archived_inputs(sealed["preflight"]["path"], sealed["task"], sealed["plan"])
    archive, inventory_pin = audit.complete_inventory(inventory_path, deployment.parent, request["remote"])
    uploaded = audit.verified_uploaded_overlay(sealed)
    support.require(uploaded["tools/filtered_wang_native.py"] == Path(__file__).with_name("filtered_wang_native.py").read_bytes(),
                    "Collector support differs from the sealed uploaded source")
    published = read(archive.verified["wang_fit/native_stage_measurements.json"])
    stage = read(archive.verified["wang_fit/stage_result.json"])
    identity = read(archive.verified["wang_fit/source_identity.json"])
    ids = [t["id"] for t in request["trials"]]
    expected_identity = dict(schema="filtered_wang_native_identity_v1", task=sealed["task"],
        package_sha256=sealed["package_sha256"], request_sha256=sealed["request_content_sha256"],
        geometry_sha256=job["geometry"]["geometry_sha256"], protocol_sha256=job["native_protocol"]["protocol_sha256"],
        phase="all", full_images=540 if sealed["task"] == "3class" else 720)
    support.require(stage["schema"] == "filtered_wang_native_stage_v1" and stage["status"] == "native_stage_measured"
        and stage["accepted"] is False and stage["recommended"] is None and stage["identity"] == identity == expected_identity
        and stage["measurements_sha256"] == archive.files["wang_fit/native_stage_measurements.json"]["sha256"]
        and stage["trials"] == ids and set(published) == set(ids), "Published completed class-scaling stage changed")
    preparation = read(deployment.parent / "local_preparation.json")
    support.require(preparation["baseline_bank"]["sha256"] == request["baseline_bank_sha256"], "Baseline pin changed")
    baseline = read(preparation["baseline_bank"]["path"])
    support.require(bind(preparation["baseline_bank"]["path"]) == preparation["baseline_bank"], "Baseline bytes changed")
    old_remote = baseline["remote"]
    old_inventory, _ = audit.complete_inventory(baseline["inventory"]["path"],
        Path(baseline["requests"]["path"]).parent, old_remote)
    support.require(not output.exists(), "Independent review output is immutable")
    output.mkdir(parents=True)
    original_batch, original_trial, original_scan = gpu.batch_identity, gpu.trial_identity, audit.scan_identity
    current_spec = support.zero_gain_spec(int(sealed["task"][0]))
    zero_spec = current_spec
    gpu.batch_identity = lambda mode, *args, **kwargs: support.gain_identity(
        original_batch(mode, *args, **kwargs), zero_spec if mode == "anchor" else current_spec, mode=mode)
    gpu.trial_identity = lambda *args, **kwargs: support.gain_identity(original_trial(*args, **kwargs), current_spec)
    audit.scan_identity = lambda *args, **kwargs: support.gain_identity(original_scan(*args, **kwargs), current_spec)
    records, zero_passed, native_device_seconds = [], False, 0.
    try:
        with threadpool_limits(limits=1):
            seeds = {plan["repeats"][0]["seed"]}
            approvals = sized.audit_seed_replay(archive, job, plan, evidence, gain,
                audit.verified_kinetic_sources(uploaded), required_seeds=seeds)
            for number, trial in enumerate(request["trials"]):
                current_spec = support.validate_gain_spec(trial["class_gain_spec"], int(sealed["task"][0]))
                support.require(trial["parameters"] == baseline["parameters"] and trial["repeat_ids"] == [0]
                    and trial["thresholds_hz"] == [25.], "Bridge request altered the locked circuit/seed/readout")
                physical_id, protocols, arms = audit.verify_trial(archive, approvals, trial["parameters"], (0,), "all", [25.],
                    job, plan, support.scale_data_evidence(evidence, current_spec), gain)
                arm, protocol = arms[25.], protocols[25.]
                support.require(all(c["eligible"] for c in arm["controls"]), "Native controls are ineligible")
                rows = verify_rows(arm["outputs"], arm["streams"], job["geometry"], (0,))
                image_ids = list(range(expected_identity["full_images"]))
                audit.verify_producer_summary(published, 25., arm, physical_id, trial["id"], trial["parameters"],
                    protocol, (0,), "all", image_ids, job["geometry"], plan)
                support.require(published[trial["id"]]["class_gain_spec"] == current_spec
                    and published[trial["id"]]["readouts"]["25.0"]["class_gain_spec"] == current_spec,
                    "Published class vector differs from the immutable request")
                for name in archive.verified:
                    if name.startswith(f"wang_fit/native/trials/{physical_id}/") and name.endswith("/verified.json"):
                        proof = read(archive.verified[name])
                        support.require(proof["class_gain_spec"] == current_spec, "Batch proof omitted class identity")
                        native_device_seconds += proof["native_end"] - proof["native_start"]
                        raw = load_archive(archive.verified[name.removesuffix("verified.json") + proof["activity"]])
                        support.require(np.array_equal(raw["class_log_gains"], current_spec["class_log_gains"])
                            and np.array_equal(raw["class_multipliers"], current_spec["multipliers"]), "Activity class vector changed")
                if number == 0:
                    support.require(current_spec == zero_spec and rows == read(baseline["endpoints"]["path"]),
                        "Zero-vector endpoints differ from the exact current native baseline")
                    for batch in range(len(plan["repeats"][0]["batches"])):
                        suffix = f"/repeat-00/batch-{batch:04d}/verified.json"
                        new_name = f"wang_fit/native/trials/{physical_id}" + suffix
                        old_name = f"wang_fit/native/trials/{baseline['physical_trial_identity']}" + suffix
                        new_proof, old_proof = read(archive.verified[new_name]), read(old_inventory.verified[old_name])
                        new_raw = load_archive(archive.verified[new_name.removesuffix("verified.json") + new_proof["activity"]])
                        old_raw = load_archive(old_inventory.verified[old_name.removesuffix("verified.json") + old_proof["activity"]])
                        for key in old_raw:
                            support.require(np.array_equal(new_raw[key], old_raw[key], equal_nan=True),
                                "Zero-vector raw native trajectory differs: " + key)
                    zero_passed = True
                endpoints_pin = save(output / f"endpoints_{number:03d}.json", rows)
                validation = dict(schema="filtered_wang_trial_native_validation_v1", trial=trial["id"],
                    physical_trial_identity=physical_id, inventory=inventory_pin, source_identity=identity,
                    kinetic_and_dual_gpu_replay_passed=True, runtime_schedule_and_parameters_verified=True,
                    strict_25_hz_redecoded=True, seed_slot_and_full_coverage_verified=True,
                    baseline_replay_passed=zero_passed, synthetic=False, fantasy=False, actual_native_execution=True)
                validation_pin = save(output / f"validation_{number:03d}.json", validation)
                records.append(dict(task=sealed["task"], id=trial["id"], class_gain_spec=current_spec,
                    intrinsic_parameters=trial["parameters"], repeat_ids=[0],
                    geometry_sha256=job["geometry"]["geometry_sha256"], protocol_sha256=protocol["protocol_sha256"],
                    base_bridge_sha256=request["base_bridge_sha256"], native_validation_sha256=validation_pin["sha256"],
                    native_validation=validation_pin,
                    filtered_target_sha256=request["filtered_target_sha256"], physical_trial_identity=physical_id,
                    endpoints=endpoints_pin, native_controls_eligible=True))
    finally:
        gpu.batch_identity, gpu.trial_identity, audit.scan_identity = original_batch, original_trial, original_scan
    support.require(zero_passed and bind(inventory_pin["path"]) == inventory_pin, "Zero replay or inventory identity failed")
    cost = dict(schema="filtered_wang_actual_native_cost_v1", remote=request["remote"],
        inventory=inventory_pin, authoritative_job_wall_seconds=None,
        wall_seconds_status="pending_authoritative_remote_runtime", native_device_seconds=native_device_seconds,
        native_device_seconds_scope="sum_of_verified_data_and_control_device_intervals_excludes_compilation_and_technical_replay",
        completed_full_corpus_trials=len(records), synthetic=False, fantasy=False)
    cost_pin = save(output / "cost_ledger.json", cost)
    bank = dict(schema="filtered_wang_verified_class_gain_bank_v1", status="independently_verified_native_bank",
        baseline_replay_passed=True, records=records, inventory=inventory_pin, source_identity=identity,
        deployment=bind(deployment), baseline_bank=preparation["baseline_bank"],
        source=bind(__file__), cost_ledger=cost_pin, raw_human_outcomes_used=False, remote_submissions=0, new_native_runs=0)
    save(output / "verified_bank.json", bank)
    return bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-repo", required=True, type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task", choices=("3class", "4class"))
    parser.add_argument("--account", choices=("hmohammadi03", "barekati77"))
    parser.add_argument("--collect", type=Path, help="Exact deployment to independently collect; no remote action")
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    if args.collect:
        if args.inventory is None:
            parser.error("--collect requires --inventory")
        result = collect(args.base_repo, args.collect, args.inventory, args.output)
    else:
        if any(value is None for value in (args.models, args.target, args.task, args.account)):
            parser.error("Preparation requires --models --target --task --account")
        result = prepare(args.base_repo, args.models, args.output, args.target, args.task, args.account)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
