"""Build an immutable, private paired repeat shard for an approved native candidate."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research import final_wang_native as original
from behavioral.research import final_wang_repeats_native as contract
from tools import build_final_wang_candidates as prior
from tools.verify_private_gpu_submission import pinned_runtime


ROOT, WORK = prior.ROOT, prior.WORK
WORKER = "behavioral/research/final_wang_repeats_gpu.py"
CONTRACT = "behavioral/research/final_wang_repeats_native.py"
SCHEMA = "final_wang_native_paired_repeats_preparation_v1"
REQUEST_SCHEMA = "final_wang_native_repeat_request_v1"
T11_REFERENCE_SCHEMAS = {"verified_exact_t11_full_confidence_R10_v1", "verified_exact_t11_paired_reference_slice_v1"}
RESERVE = 512 * 2**20
require = contract.require


def read_rows(ref):
    with prior.checked(ref).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def reference(request, registration, _incumbent=None):
    task = request["task"]
    registered = registration["tasks"][task]["archived_baseline"]
    rows_r0 = [r for r in read_rows(registered) if r["repeat"] == 0]
    bank_ref = request.get("reference_bank")
    bank = None
    if task == "3class":
        require(bank_ref is not None, "A verified exact t11 reference containing the requested repeats is required")
        bank = prior.read(prior.checked(bank_ref))
        supported = bank.get("repeat_ids", list(range(10)))
        require(bank["schema"] in T11_REFERENCE_SCHEMAS and bank["status"] == "verified" and bank["images"] == 540
                and supported in (list(range(3)), list(range(10))) and set(request["repeat_ids"]) <= set(supported)
                and bank["native_paths"] == 540*len(supported) and bank["repeats_per_image"] == len(supported)
                and bank["identical_frozen_input_schedules"] is True
                and len(bank["shards"]) == (1 if len(supported) == 3 else 3), "Incomplete or distinct t11 reference repeats")
        endpoint_ref = bank["endpoints"]
    else:
        require(bank_ref is None, "W0 uses the original verified archive referenced by the objective")
        endpoint_ref = registered
        supported = list(range(10))
    rows = read_rows(endpoint_ref)
    require(len(rows) == len(supported) * len(rows_r0)
            and {(r["index"], r["repeat"]) for r in rows} == {(r["index"], repeat) for r in rows_r0 for repeat in supported}
            and {r["index"]: r for r in rows if r["repeat"] == 0} == {r["index"]: r for r in rows_r0},
            "Archival reference R0 changed")
    ids = {r["index"]: r for r in rows_r0}
    selected = [r for r in rows if r["repeat"] in request["repeat_ids"]]
    for r in selected:
        source = ids[r["index"]]
        require(r["setting"] == source["setting"] and all(r[k] == source[k] for k in
                ("task", "split", "source_id", "label", "noise_level", "input_mean_hz")),
                "Reference input/identity changed between repeats")
    return endpoint_ref, bank, selected


def grouped_reference(rows):
    batches = defaultdict(dict)
    for r in rows:
        p = r["physical_native_path"]
        ref, version, number, seed, slot = (p[k] for k in ("ref", "version", "batch", "seed", "slot"))
        require(type(slot) is int and 0 <= slot < 20 and version == 1
                and (seed, number, slot) == (r["native_seed"], r["batch"], r["slot"])
                and slot not in batches[ref, version, number, seed], "Original physical batch slot differs")
        batches[ref, version, number, seed][slot] = r
    require(batches and all(set(slots) == set(range(20)) for slots in batches.values())
            and len({k[3] for k in batches}) == 1,
            "Shard must contain complete batches sharing one actual compiled seed")
    return [(key, [slots[i] for i in range(20)]) for key, slots in sorted(batches.items())]


def items(rows):
    return [{k: r[k] for k in ("index", "source_id", "label", "noise_level", "repeat", "split", "expected_slot")}
            for r in rows]


def archived_artifact(inventory, name):
    entry, = [item for item in inventory["files"] if item["name"] == name]
    path = prior.checked(dict(path=entry["local_path"], sha256=entry["sha256"]))
    require(inventory["backup_complete"] is True and inventory["version_number"] == 1
            and entry["backup_status"] in ("downloaded", "verified")
            and path.resolve().is_relative_to(Path(inventory["local_directory"]).resolve())
            and path.stat().st_size == entry["downloaded_bytes"], "The exact archived repeat was not preserved")
    return path


def select_anchor(task, old, plan, bank, groups):
    if task == "4class":
        fixture = deepcopy(old["protected_anchor"])
        fixture["raw"]["seed"] = original.SEED
        raw = fixture["raw"]
        anchor = dict(deepcopy(plan["batches"][2]), protected_ref=raw["ref"], protected_version=raw["version"],
                      protected_batch=raw["batch"])
        return fixture, old["anchor_sources"], anchor
    (ref, version, number, seed), rows = groups[0]
    shard, = [r for r in bank["shards"] if rows[0]["repeat"] in r["repeats"]]
    prep = prior.read(prior.checked(shard["preparation"]))
    manifest = prior.read(prior.checked(prep["jobs_manifest"]))
    job, = manifest["jobs"]
    require(job["kernel_slug"] == ref, "The dynamic seeded replay must come from the verified t11 shard")
    inv = prior.read(prior.checked(shard["inventory"]))
    folder = f"human_outputs/batches/batch_{number:04d}/"
    raw = archived_artifact(inv, folder + "activity.npz")
    chosen = archived_artifact(inv, folder + "selected_readout.npz")
    sources = dict(raw=prior.bind(raw), readout=prior.bind(chosen))
    fixture = dict(raw=dict(relative_path="repeat_anchor/activity.npz", sha256=sources["raw"]["sha256"],
                            ref=ref, version=version, batch=number, seed=seed),
                   readout=dict(relative_path="repeat_anchor/selected.npz", sha256=sources["readout"]["sha256"]),
                   retained_slots=list(range(0, 20, 2)))
    anchor = dict(plan["batches"][2], protected_ref=ref, protected_version=version, protected_batch=number, items=items(rows))
    return fixture, sources, anchor


def plan_shard(task, old_plan, request, anchor, groups):
    plan = deepcopy(old_plan)
    plan.pop("plan_sha256")
    seed = groups[0][0][3]
    center = plan["batches"][2]["setting"]
    candidate = dict(center, id=request["request_id"], circuit=request["parameters"])
    opening = plan["batches"][:4]
    opening[2] = anchor
    opening[3] = dict(anchor, index=3, phase=contract.MASKED,
                      items=[item if i % 2 == 0 else None for i, item in enumerate(anchor["items"])])
    for i, batch in enumerate(opening):
        batch.update(setting=candidate if i < 2 else center, native_seed=seed)
    scientific = [dict(index=4+i, phase=contract.DATA, setting=candidate, items=items(rows), native_seed=seed,
                       protected_ref=key[0], protected_version=key[1], protected_batch=key[2])
                  for i, (key, rows) in enumerate(groups)]
    plan.update(stage=contract.DATA, native_execution=contract.BACKEND, neural_seed=seed,
                candidates=[candidate], reference_candidate=center, batches=opening+scientific,
                search_stage=request["search_stage"], request_id=request["request_id"], raw_human_records_included=False)
    plan["coverage"].update(native_data_paths=sum(len(rows) for _, rows in groups), repeat_ids=request["repeat_ids"],
                            native_repeats_per_image=len(request["repeat_ids"]), final_R10_confirmation=False)
    plan["plan_sha256"] = fingerprint(plan)
    contract.dispatch(plan)
    return plan


def render_worker():
    text = prior.render_worker().decode()
    changes = {
        "behavioral.research.final_wang_native import": f"{contract.__name__} import",
        "save_batch, validate_counts, worker_environment": "validate_counts, worker_environment",
        "preflight_job, require, verify_anchor,": "preflight_job, require, verify_anchor, save_batch, compile_seed_receipt,",
        "final_wang_native_gpu_report_v1": contract.WORKER_SCHEMA,
        "batch_size=20, seed=SEED,": "batch_size=20, seed=job['native_seed'],",
        "compile_check=compile_check, physical_parameters=physical.to_dict()))":
            "compile_check=compile_check, physical_parameters=physical.to_dict(),\n"
            "                                            seed_receipt=compile_seed_receipt(build, folder, cfg)))",
        "Fixed t11/W0 paired R0 on two physical devices": "Paired Wang repetitions on two physical devices",
    }
    for old, new in changes.items():
        require(text.count(old) == 1, f"Verified worker adaptation changed: {old}")
        text = text.replace(old, new)
    compile(text, WORKER, "exec")
    return text.encode()


def pack(destination, base, fixture, sources, capsule):
    parent = prior.checked(dict(path=base["bundle_path"], sha256=base["bundle_sha256"]))
    additions = {WORKER: render_worker(), CONTRACT: (ROOT / CONTRACT).read_bytes(),
                 prior.CONTRACT: (ROOT / prior.CONTRACT).read_bytes(),
                 **{f"{prior.ARCHIVE_DIR}/{n}": (capsule / n).read_bytes() for n in ("manifest.json", "evidence.npz")},
                 **{fixture[n]["relative_path"]: prior.checked(sources[n]).read_bytes() for n in ("raw", "readout")}}
    for name in ("behavioral/research/descriptive_native_contract.py", "bridge/descriptive_native_capsule.py"):
        additions[name] = (ROOT / name).read_bytes()
    with ZipFile(parent) as old, ZipFile(destination, "x", ZIP_DEFLATED, compresslevel=5) as result:
        declared = json.loads(old.read("source_manifest.json"))
        require(set(old.namelist()) == set(declared["files"]) | {"source_manifest.json"}
                and len(old.namelist()) == len(set(old.namelist()))
                and all(declared[key] is False for key in prior.FLAGS), "Verified private pinned source required")
        items = {}
        for name, digest in sorted(declared["files"].items()):
            p = PurePosixPath(name)
            require(not p.is_absolute() and ".." not in p.parts and "\\" not in name, "Invalid archive path")
            if not ((p.suffix == ".py" and p.parts[0] in ("behavioral", "decision", "bridge", "tools"))
                    or p.parts[:2] == ("validation_evidence", "protected_kinetics")):
                continue
            data = old.read(name)
            require(sha256(data).hexdigest() == digest, "Pinned physical source was modified")
            if name in additions:
                require(data == additions.pop(name), "A protected source file cannot be replaced")
            result.writestr(name, data)
            items[name] = digest
        for name, data in sorted(additions.items()):
            result.writestr(name, data)
            items[name] = sha256(data).hexdigest()
        encoded = json.dumps(dict(schema="final_wang_repeat_source_v1", files=items,
            pinned_parent_sha256=base["bundle_sha256"], **dict.fromkeys(prior.FLAGS, False)), sort_keys=True).encode()
        result.writestr("source_manifest.json", encoded)
    return prior.bind(destination), sha256(encoded).hexdigest()


COLD = prior.COLD.replace("final_wang_native", "final_wang_repeats_native").replace(
    "final_wang_repeats_native_gpu", "final_wang_repeats_gpu").replace(
    "seed=contract.SEED", "seed=job['native_seed']").replace(
    "FINAL_WANG_PAIRED_RATE_PREFLIGHT_OK", "FINAL_WANG_REPEATS_PREFLIGHT_OK")


def prepare(request_path, output, stamp=None, *, check_only=False):
    request_ref = prior.bind(request_path)
    request = prior.read(prior.checked(request_ref))
    task, owner = request["task"], request["account"]
    repeats, identifier = request["repeat_ids"], request["request_id"]
    require(request["schema"] == REQUEST_SCHEMA and prior.ACCOUNTS[owner] == request["profile"]
            and repeats == sorted(set(repeats)) and bool(repeats) and all(type(i) is int and 1 <= i <= 9 for i in repeats)
            and (task != "3class" or len(repeats) == 1)
            and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", identifier) is not None,
            "One private account and one actual seeded shard required")
    _, changes = original.candidate_parameters(task, request["parameters"], request["search_stage"])
    (old, incumbent, portable, review), (base, parent_proof) = prior.archive(task), prior.parent_job(task)
    registration = prior.read(prior.checked(request["pooled_registration"]))
    require(registration["schema"] == "final_wang_full_data_objective_v1"
            and registration["tasks"][task]["archived_baseline"] == review["endpoints"],
            "No change to frozen incumbent, pooled objective, or human corpus")
    refs, bank, rows = reference(request, registration, incumbent)
    groups = grouped_reference(rows)
    fixture, sources, anchor = select_anchor(task, old, incumbent, bank, groups)
    plan = plan_shard(task, incumbent, request, anchor, groups)
    summary = dict(task=task, repeats=repeats, native_paths=len(rows), native_seed=plan["neural_seed"],
                   science_batches=len(groups), technical_batches=4, reference_endpoints=refs, actual_new_jobs=0)
    if check_only:
        render_worker()
        return dict(summary, status="verified_inputs_not_prepared")
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz").lower()
    require(re.fullmatch(r"\d{8}t\d{6}z", stamp) is not None, "Fresh UTC stamp required")
    forecast = RESERVE + (70 + 3 * len(groups)) * 2**20
    require(disk_usage(WORK).free >= forecast, "Insufficient space for compact science counts and save reserve")
    run_id = f"final-wang-repeat-{stamp}"
    key = f"wang-final-{task[0]}c-rep-{fingerprint(dict(id=identifier, repeats=repeats))[:8]}"
    output = Path(output).resolve()
    require(output.name == run_id, "Output directory name must bind the immutable repeat run ID")
    output.mkdir(parents=True, exist_ok=False)
    directory = output / key
    capsule = directory / prior.ARCHIVE_DIR
    capsule.mkdir(parents=True)
    array = capsule / "evidence.npz"
    np.savez_compressed(array, **portable)
    meta = capsule / "manifest.json"
    fixed = original.PROTECTED[task]
    prior.write_json(meta, dict(schema=original.CAPSULE_SCHEMA, task=task, mapping_sha256=fixed["mapping"],
                               checkpoint_sha256=fixed["checkpoint"], raw_human_rows_included=False,
                               evidence_sha256=prior.sha(array)))
    bundle, digest = pack(directory / "source.zip", base, fixture, sources, capsule)
    data = "final-wang-rep-src-" + bundle["sha256"][:12]
    job = {key: base[key] for key in prior.REQUIREMENTS}
    job.update(job=key, task=task, request_id=identifier, account=owner, profile=request["profile"],
        directory=str(directory.resolve()), run_id=run_id, round_id=prior.ROUND, stage=contract.DATA,
        kernel_slug=f"{owner}/{key}-{stamp}", family="Paired Wang candidate confirmation", operation="Wang_parameter_repeats",
        circuit_variant=contract.CIRCUIT_VARIANT, native_execution=contract.BACKEND, native_plan=plan,
        native_seed=plan["neural_seed"], required_GPU_workers=2, new_native_image_paths=len(rows), expected_version_number=1,
        decision_readout=dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
                              dwell_ms=50., gate_fraction=fixed["gate"]),
        stimulus_envelope_ms=1050., sensory_kind="prepared_evidence_capsule", protected_anchor=fixture,
        descriptive_evidence=dict(relative_directory=prior.ARCHIVE_DIR, manifest_sha256=prior.sha(meta)),
        changed_parameters=changes, connector_weights_changed=False, varied_sensory_parameters=[],
        human_data_uploaded=False, raw_human_records_included=False, recurrent_fitting=True, coupling_fitting=False,
        snn_training=False, human_fitting=False, no_automatic_next_stage=True, software_gpu_account_cap_seconds=None,
        software_notebook_cap_seconds=None, platform_notebook_limit_seconds=43200, save_reserve_seconds=300,
        bundle_path=bundle["path"], bundle_sha256=bundle["sha256"], source_manifest_sha256=digest,
        bundle_input=dict(ref=f"{owner}/{data}", file_name="final_wang_repeat_source.bin", sha256=bundle["sha256"],
                          is_private=True, version=1),
        expected_input_versions={data: dict(owner=owner, version=1)})
    doc = prior.bootstrap_notebook(base, job)
    cell, = (entry for entry in doc["cells"] if entry["cell_type"] == "code")
    previous = "import behavioral.research.goal38_descriptive_native_gpu as worker"
    require(cell["source"].count(previous) == 1, "Verified notebook bootstrap changed")
    cell["source"] = cell["source"].replace(previous, "import behavioral.research.final_wang_repeats_gpu as worker")
    note = directory / "native_images.ipynb"
    prior.write_json(note, doc)
    job["notebook_sha256"] = prior.sha(note)
    kernel, _, _ = prior.prepare_job(base)
    kernel.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1], code_file=note.name,
                  dataset_sources=[job["bundle_input"]["ref"]])
    require(kernel["is_private"] is True and kernel["enable_gpu"] is True
            and kernel["machine_shape"] == "NvidiaTeslaT4", "Private pinned GPU execution required")
    prior.write_json(directory / "kernel-metadata.json", kernel)
    job_path = directory / "job-spec.json"
    prior.write_json(job_path, job)
    prior.verify_notebook_job(note, job)
    prior.validate(job)
    pinned_runtime(job)
    with TemporaryDirectory(dir=output, prefix="cold_") as temp:
        extracted = Path(temp) / "source"
        with ZipFile(bundle["path"]) as archive:
            require(archive.testzip() is None, "Source CRC mismatch")
            archive.extractall(extracted)
        cold = subprocess.run([str(WORK / "vision_runtime/Scripts/python.exe"), "-I", "-B", "-X", "utf8", "-c",
                               COLD, str(extracted), str(job_path.resolve())], cwd=temp, capture_output=True,
                              text=True, encoding="utf-8", timeout=180)
    log = directory / "cold_source_preflight.log"
    log.write_text(cold.stdout + cold.stderr, encoding="utf-8")
    require(cold.returncode == 0 and "FINAL_WANG_REPEATS_PREFLIGHT_OK" in cold.stdout,
            f"Isolated paired rate preflight failed. See {log}")
    manifest = output / "jobs_manifest.json"
    state = output / "deployment.json"
    prior.write_json(manifest, dict(schema="parallel_vision_jobs_v1", run_id=run_id, round_id=prior.ROUND,
                                   stage=contract.DATA, raw_human_upload=False, jobs=[job]))
    prior.write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(manifest.resolve()),
        jobs={key: dict(job=key, ref=job["kernel_slug"], account=owner, profile=job["profile"],
                       version_number=None, status="PREPARED_NOT_SUBMITTED")}))
    report = output / "preparation.json"
    prior.write_json(report, dict(summary, schema=SCHEMA, status="prepared_not_submitted", run_id=run_id,
        request=request_ref, jobs_manifest=prior.bind(manifest), state=prior.bind(state), job=key,
        archive_anchor=sources, pinned_parent_proof=prior.bind(parent_proof), source_bundle=bundle,
        cold_proof=prior.bind(log), input_review=old["input_review"], protected_plan=old["plan"],
        storage_forecast_bytes=forecast, raw_human_upload=False))
    return prior.bind(report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stamp")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.request, args.output, args.stamp, check_only=args.check_only)))
