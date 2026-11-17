"""Independently verify archived 500 ms full-spiking Wang batches and decisions."""

from argparse import ArgumentParser
import ast
from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from zlib import decompress

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research import roshan_native_protocol as timing
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.wang_accuracy_dt_stage import activity_identity, compact_plan
from decision.readout import causal_rates, threshold_readout
from tools import final_wang_kaggle_gpu as gpu
from tools import review_sized_wang_hosted as sized
from tools.prepare_wang_accuracy_dt_study import SCHEMA as PREPARED_SCHEMA
from tools.propose_final_wang_fit import bind, checked, circuit, read, require, save
from tools.score_prepared_wang_accuracy_dt import BANK_SCHEMA
from tools.sized_wang_hosted_entry import verify_rows
from tools.windows_artifact_inventory import WindowsArtifactInventory


REQUESTS_SCHEMA = "wang_accuracy_dt_native_requests_v1"
DEPLOYMENT_SCHEMA = "wang_accuracy_dt_private_deployment_v1"
STAGES = {"train40": 40, "train100": 100, "train_full": 140, "all": 180}
R_TIERS = (1, 3, 10)
KINETIC_SOURCES = ("decision/config.py", "decision/synaptic_precision_graph.py", "decision/sized_kinetic_validation.py")


def archived_inputs(preflight, task, plan_pin):
    preflight = checked(bind(preflight))
    require(preflight["schema"] == PREPARED_SCHEMA and preflight["status"] == "new_protocol_prepared_locally",
            "The native review requires the prepared 500 ms study")
    registration = preflight["registration"]
    base = checked(registration)["tasks"][task]
    job = checked(preflight["files"][task]["native_job"])
    geometry = gpu.native_geometry(job, task)
    protocol = gpu.protocol_for_job(job, geometry)
    require(geometry == base["geometry"] and protocol == base["native_protocol"] and protocol is not None,
            "The prepared registration differs from the physical circuit or input")
    capsule = base["capsule"]
    require(bind(capsule["path"]) == capsule, "The sensory capsule changed before native verification")
    with ZipFile(capsule["path"]) as archive:
        manifest = json.loads(archive.read("hosted_manifest.json"))
        require(manifest["task"] == task and manifest["raw_human_records_included"] is False
                and manifest["image_level_human_outcomes_included"] is False,
                "Wrong private frozen sensory input capsule")
        original = json.loads(sized.member_bytes(archive, manifest, "paired_plan.json"))
        spec = job["descriptive_evidence"]
        root = spec["relative_directory"]
        sensory = sized.member_bytes(archive, manifest, root + "/manifest.json")
        data = sized.member_bytes(archive, manifest, root + "/evidence.npz")
    require(sha256(sensory).hexdigest() == spec["manifest_sha256"] and json.loads(sensory) == base["sensory"]
            and sha256(data).hexdigest() == base["sensory"]["evidence_sha256"],
            "Frozen timed sensory identity changed")
    with np.load(BytesIO(data), allow_pickle=False) as stored:
        indices = stored["index"]
        evidence = stored["input_evidence"]
        gain = float(stored["gain_hz"])
    n_choices = int(task[0])
    n_images = gpu.PROTECTED[task]["images"]
    require(np.array_equal(indices, np.arange(n_images))
            and evidence.shape == (n_images, 30, n_choices)
            and evidence.dtype == np.float64 and np.isfinite(evidence).all() and (evidence >= 0).all()
            and np.isfinite(gain) and gain > 0., "Incomplete fixed sensory trajectories")
    plan = checked(plan_pin) if plan_pin is not None else original
    gpu.coverage(original["repeats"], task)
    gpu.coverage(plan["repeats"], task)
    if plan_pin is not None:
        require(plan == compact_plan(original, task, base["split"], registration["sha256"]),
                "The compact plan is not the outcome-blind registered repacking")
    validate_plan(plan, original, base["split"]["train_image_ids"], n_choices, compact=plan_pin is not None)
    return registration, job, plan, evidence, gain


def listed_items(record, count):
    return [item for batch in record["batches"][:count] for item in batch]


def validate_plan(plan, original, train_ids, n_choices, *, compact):
    """Check that compaction only reorganized physical slots, with nested whole sources."""
    require(plan["anchors"] == original["anchors"], "Fresh technical replay stimuli changed")
    for proposed, canonical in zip(plan["repeats"], original["repeats"], strict=True):
        original_items = {item["index"]: item for item in listed_items(canonical, len(canonical["batches"]))}
        rows = listed_items(proposed, len(proposed["batches"]))
        fields = set(rows[0])
        require(proposed["seed"] == canonical["seed"] and fields == set(next(iter(original_items.values())))
                and all({key: value for key, value in row.items() if key != "expected_slot"} ==
                        {key: value for key, value in original_items[row["index"]].items() if key != "expected_slot"}
                        for row in rows), "Compacted plan changed image metadata or a matched physical seed")
        if not compact:
            continue
        for size in STAGES.values():
            prefix = rows[:size * n_choices]
            selected = {row["index"] for row in prefix}
            observed_by_source = Counter((row["label"], row["source_id"]) for row in prefix)
            require(len(selected) == size * n_choices
                    and Counter(row["label"] for row in prefix) == dict.fromkeys(range(n_choices), size)
                    and set(observed_by_source.values()) == {5},
                    "A nested physical phase split a source or class")
            if size < STAGES["all"]:
                require(selected <= set(train_ids), "A prior physical phase included a held source")
        require({row["index"] for row in rows[: STAGES["train_full"] * n_choices]} == set(train_ids),
                "The compact full TRAIN phase misses original TRAIN images")


def stage_batches(plan, record, task, phase):
    if "phase_manifest_sha256" not in plan:
        require(phase == "all", "Only the original all-stimulus plan may omit compact identity")
        return record["batches"]
    return record["batches"][: STAGES[phase] * int(task[0]) // gpu.SIZED_BATCH]


def scan_identity(plan, parameters, job):
    geometry = job["geometry"]
    protocol = job["native_protocol"]
    if "phase_manifest_sha256" not in plan:
        return gpu.trial_identity(parameters, geometry, protocol)
    return activity_identity(parameters, geometry, protocol, plan["phase_manifest_sha256"])


def complete_inventory(inventory_path, archive_root, remote):
    pin = bind(inventory_path)
    version = remote["version"]
    owner = remote["owner"]
    require(type(version) is int and version >= 1 and remote["ref"].startswith(owner + "/")
            and remote["ref"].count("/") == 1, "Expected an exact notebook version and owner")
    job = dict(job=remote["job"], account=owner, kernel_slug=remote["ref"])
    archive = WindowsArtifactInventory(Path(pin["path"]), job, dict(version_number=version), archive_root)
    inventory = archive.value
    require(not archive.unavailable and inventory["session_status"] == "COMPLETE"
            and inventory["backup_complete"] is True and inventory["listing_stale"] is False
            and inventory["available_files"] == inventory["downloaded_files"] == len(archive.verified)
            and all(item["currently_published"] for item in archive.files.values()),
            "Independent review requires all files from the completed exact-version backup")
    return archive, pin


def native_gates(items, chosen, n_choices, protocol):
    if items[0]["control"] == "background":
        return dict(background_crossings=int(np.count_nonzero(~chosen["timeout"])))
    return dict(preferred=preferred_response(items, chosen["choice"], n_choices,
                                              stimulus_label=timing.positive_control_name(protocol)))


def decode_thresholds(values, cfg, protocols):
    """Recompute the causal population rates once for all registered logical thresholds."""
    rates = causal_rates(values["pool_counts"], dt_ms=cfg.dt_ms, pool_size=cfg.pool_size, window_ms=timing.RATE_WINDOW_MS)
    return {threshold: threshold_readout(rates, values["time_ms"], threshold_hz=threshold,
                                        stimulus_on_ms=protocol["stimulus_onset_ms"])
            for threshold, protocol in protocols.items()}


def assigned_batches(archive, approved, parameters, specs, proofs, *, mode):
    """Allow later promotion to dispatch the missing suffix on the same exact slots."""
    files = archive.verified
    expected = {device: {spec["path"]: (spec, proof) for spec, proof in zip(specs[device::2], proofs[device::2], strict=True)}
                for device in range(2)}
    completed = {device: set() for device in expected}
    for root in approved:
        for device in expected:
            worker = f"{root}/gpu{device}"
            prefix = worker + "/command-"
            for name, path in files.items():
                if not name.startswith(prefix) or PurePosixPath(name).suffix != ".json":
                    continue
                spec = read(path)
                if spec["mode"] != mode or spec["parameters"] != parameters:
                    continue
                result_path = files.get(worker + "/result-" + name.removeprefix(prefix))
                if result_path is None:
                    continue
                result = read(result_path)
                if result["ok"] is not True:
                    continue
                for batch, proof in zip(spec["batches"], result["records"], strict=True):
                    exact = expected[device].get(batch["path"])
                    if exact is not None:
                        require((batch, proof) == exact, "Recorded native device command or result changed")
                        completed[device].add(batch["path"])
    return all(completed[device] == set(entries) for device, entries in expected.items())


def measured_batches(archive, approved, folder, mode, batches, parameters, cfg, job, evidence, gain, protocols):
    specs, proofs = [], []
    results = defaultdict(list)
    tags = {threshold: gpu.native_tags(job["geometry"], proto) for threshold, proto in protocols.items()}
    for i, items in enumerate(batches):
        name = f"control-{i}" if mode == "control" else f"batch-{i:04d}"
        stem = f"{folder}/{name}"
        def retain(values):
            for threshold, chosen in decode_thresholds(values, cfg, protocols).items():
                result = (native_gates(items, chosen, cfg.n_choices, protocols[threshold]) if mode == "control" else
                          [dict(gpu.endpoint(item, chosen, slot, cfg.seed), **tags[threshold])
                           for slot, item in enumerate(items)])
                results[threshold].append(result)

        proof, _ = sized.audit_batch(archive, stem, mode, items, parameters, cfg, job, evidence, gain, raw_output=retain)
        proofs.append(proof)
        specs.append(dict(items=items, slots=list(range(cfg.batch_size)), path=f"/kaggle/working/{stem}"))
    require(assigned_batches(archive, approved, parameters, specs, proofs, mode=mode),
            "No complete commands and results on the approved two GPU devices for these batches")
    return results


def verify_trial(archive, approvals, parameters, repeats, phase, thresholds, job, plan, evidence, gain):
    geometry, physical = job["geometry"], job["native_protocol"]
    task = geometry["task"]
    physical_id = scan_identity(plan, parameters, job)
    protocols = {threshold: timing.at_threshold(physical, threshold) for threshold in thresholds}
    arms = {threshold: dict(controls=[], outputs=[], streams={}, coverage=[]) for threshold in protocols}
    for repeat in repeats:
        record = plan["repeats"][repeat]
        seed = record["seed"]
        cfg = gpu.native_config(task, seed, geometry, physical)
        folder = f"{sized.NATIVE}trials/{physical_id}/repeat-{repeat:02d}"
        controls = measured_batches(archive, approvals[seed], folder, "control",
                                    [row["items"] for row in job["native_plan"]["batches"][:2]],
                                    parameters, cfg, job, evidence, gain, protocols)
        eligible = {key: rows[0]["background_crossings"] <= 1 and rows[1]["preferred"]["eligible"] is True
                    for key, rows in controls.items()}
        batches = stage_batches(plan, record, task, phase)
        streams = {(repeat, item["index"]): (item, seed) for batch in batches for item in batch}
        accepted = {key: proto for key, proto in protocols.items() if eligible[key]}
        published = sum(f"{folder}/batch-{index:04d}/verified.json" in archive.verified
                        for index in range(len(batches)))
        measured = (measured_batches(archive, approvals[seed], folder, "data", batches,
                                     parameters, cfg, job, evidence, gain, accepted)
                    if published == len(batches) else {})
        for threshold, arm in arms.items():
            arm["controls"].append(dict(repeat=repeat, gates=controls[threshold], eligible=eligible[threshold]))
            arm["coverage"].append(dict(repeat=repeat, published_batches=published, expected_batches=len(batches)))
            if threshold in measured:
                arm["outputs"].extend(row for batch in measured[threshold] for row in batch)
            arm["streams"].update(streams)
    return physical_id, protocols, arms


def verified_uploaded_overlay(sealed):
    """Use the exact submitted code bytes, independent of checkout line endings."""
    notebook = checked(sealed["notebook"])
    code = [cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "code"]
    require(len(code) == 1, "Expected one attested hosted native source cell")
    constants = {}
    names = {"OVERLAY", "OVERLAY_SHA256", "PACKAGE_SHA256", "PAYLOAD_SHA256"}
    for statement in ast.parse("".join(code[0])).body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
            name = statement.targets[0].id
            if name in names:
                require(name not in constants, "Duplicate native package identity")
                constants[name] = ast.literal_eval(statement.value)
    require(constants.keys() == names, "Submitted notebook is missing sealed source bytes")
    compressed = "decompress(b64decode(payload, validate=True))" in "".join(code[0])
    overlay = {}
    for name, value in constants["OVERLAY"].items():
        raw = b64decode(value, validate=True)
        overlay[name] = decompress(raw) if compressed else raw
    hashes = {name: sha256(value).hexdigest() for name, value in overlay.items()}
    require(hashes == constants["OVERLAY_SHA256"]
            and constants["PACKAGE_SHA256"] == sealed["package_sha256"]
            == gpu.digest(dict(base_sha256=constants["PAYLOAD_SHA256"], overlay_sha256=hashes))
            and constants["PAYLOAD_SHA256"] == sealed["original_payload"]["sha256"]
            and hashes["paired_plan.json"] == sealed["plan"]["sha256"]
            and hashes["accuracy_dt_native_request.json"] == sealed["request_content_sha256"],
            "The mounted physical notebook source or compact plan differs from the exact deployment")
    return overlay


def verified_kinetic_sources(overlay):
    if overlay is None:
        root = Path(__file__).resolve().parents[1]
        return {name: (root / name).read_bytes() for name in KINETIC_SOURCES}
    return {name: overlay[name] for name in KINETIC_SOURCES}


def verify_restored_cache(archive, sealed, overlay):
    spec = overlay.get("import_native_cache.json")
    require(bool(spec) == bool(sealed["parents"]), "Unexpected native cache package scope")
    if spec is None:
        return
    from tools.wang_staged_cache import SCHEMA

    manifest = json.loads(spec)
    parents = manifest["parents"]
    require(manifest["schema"] == SCHEMA
            and [{k: row[k] for k in ("ref", "version")} for row in parents] == sealed["parents"],
            "Native cache manifest does not bind the exact parent references")
    receipt = archive.verified.get("wang_fit/restored_native_cache.json")
    require(receipt is not None and read(receipt) == {"parents": [
        dict(ref=row["ref"], version=row["version"], files=len(row["files"])) for row in parents
    ]}, "The GPU did not attest restoring the full cache manifest")
    for row in parents:
        for item in row["files"]:
            entry = archive.files.get("wang_fit/" + item["name"], {})
            require(entry.get("sha256") == item["sha256"] and entry.get("downloaded_bytes") == item["bytes"],
                    "Archived restored-cache bytes differ from the sealed exact parent")


def read_deployment(sealed):
    """Load the already attested deployment record without calling remote services."""
    from tools.deploy_wang_accuracy_dt import exact_version

    version = exact_version(sealed)
    spec, job = sealed["request"], sealed["job"]
    require(sealed["task"] == spec["task"] == job["task"]
            and sealed["phase"] == spec["phase"]
            and spec["paired_plan_sha256"] == sealed["plan"]["sha256"]
            and sealed["request_content_sha256"] == gpu.digest(spec),
            "The deployment does not attest this submitted native request")
    remote = dict(ref=job["kernel_slug"], version=version, owner=job["account"], job=job["job"])
    request = {**spec, "remote": remote, "plan": sealed["plan"]}
    return request


def published_measurements(archive, sealed, job):
    stage_name = "wang_fit/stage_result.json"
    measurements_name = "wang_fit/native_stage_measurements.json"
    identity_name = "wang_fit/source_identity.json"
    require({stage_name, measurements_name, identity_name} <= set(archive.verified),
            "Require the completed stage result and exact raw candidate inventory")
    stage = read(archive.verified[stage_name])
    published = read(archive.verified[measurements_name])
    identity = read(archive.verified[identity_name])
    trials = [trial["id"] for trial in sealed["request"]["trials"]]
    require(stage["schema"] == "wang_accuracy_dt_native_stage_v1"
            and stage["status"] == "native_stage_measured" and stage["accepted"] is False
            and stage["recommended"] is None and stage["identity"] == identity
            and stage["measurements_sha256"] == archive.files[measurements_name]["sha256"]
            and stage["trials"] == trials and set(published) == set(trials)
            and identity == dict(task=sealed["task"], phase=sealed["phase"],
                                 total_neurons=job["geometry"]["total_neurons"],
                                 geometry_sha256=job["geometry"]["geometry_sha256"],
                                 package_sha256=sealed["package_sha256"],
                                 request_sha256=sealed["request_content_sha256"],
                                 protocol_sha256=job["native_protocol"]["protocol_sha256"]),
            "Published stage result or its physical package identity changed")
    return published


def verify_producer_summary(published, threshold, arm, physical_id, trial_id, parameters, protocol, repeats, phase, image_ids,
                            geometry, plan):
    """Compare producer's readout summary with the independently replayed result."""
    receipt = published[trial_id]
    producer = receipt["readouts"][str(threshold)]
    science_gate = all(control["eligible"] for control in arm["controls"])
    controls = {str(control["repeat"]): dict(background_crossings=control["gates"][0]["background_crossings"],
                                            preferred=control["gates"][1]["preferred"], eligible=control["eligible"])
                for control in arm["controls"]}
    require(receipt["physical_identity"] == physical_id and receipt["image_ids"] == image_ids
            and receipt["repeat_ids"] == list(repeats) == producer["repeat_ids"] and receipt["phase"] == phase == producer["phase"]
            and receipt["phase_manifest_sha256"] == plan["phase_manifest_sha256"]
            and receipt["geometry_sha256"] == geometry["geometry_sha256"]
            and receipt["task"] == geometry["task"]
            and receipt["batch_count_per_repeat"] == len(image_ids) // gpu.SIZED_BATCH
            and producer["trial_identity"] == gpu.trial_identity(parameters, geometry, protocol)
            and producer["threshold_hz"] == threshold and producer["parameters"] == parameters
            and producer["protocol_sha256"] == protocol["protocol_sha256"]
            and producer["controls"] == controls and producer["native_controls_eligible"] is science_gate,
            "Published controls or threshold identity differ from native replay")
    require(producer["rows"] == (arm["outputs"] if science_gate else []),
            "Published endpoints differ from native replay")


def review(preflight, task, archive_root, requests, output, *, inventory_path):
    request_pin = bind(requests)
    sealed = checked(request_pin)
    deployment = sealed["schema"] == DEPLOYMENT_SCHEMA
    request = read_deployment(sealed) if deployment else sealed
    require(request["schema"] == REQUESTS_SCHEMA and request["task"] == task and request["trials"],
            "A sealed task-specific set of native verifications is required")
    registration, job, plan, evidence, gain = archived_inputs(preflight, task, request.get("plan"))
    require(request["registration"] == registration, "Native requests refer to another source study")
    archive, inventory = complete_inventory(inventory_path, archive_root, request["remote"])
    published = published_measurements(archive, sealed, job) if deployment else None
    geometry, physical = job["geometry"], job["native_protocol"]
    expected = defaultdict(dict)
    for trial in request["trials"]:
        parameters = circuit(trial["parameters"]).to_dict()
        phase = trial.get("phase", request.get("phase", "all"))
        repeats = tuple(trial["repeat_ids"])
        require(phase in STAGES and len(repeats) in R_TIERS and repeats == tuple(range(len(repeats)))
                and all(type(repeat) is int for repeat in repeats), "Use a canonical R1, R3, or R10 phase")
        thresholds = trial.get("thresholds_hz", [trial.get("threshold_hz", physical["threshold_hz"])])
        key = (json.dumps(parameters, sort_keys=True), phase, repeats)
        for threshold in thresholds:
            protocol = timing.at_threshold(physical, threshold)
            value = protocol["threshold_hz"]
            require(value not in expected[key], "Duplicate native evaluation identity")
            expected[key][value] = trial.get("id")
    seeds = {plan["repeats"][repeat]["seed"] for _, _, repeats in expected for repeat in repeats}
    uploaded = verified_uploaded_overlay(sealed) if deployment else None
    if deployment:
        verify_restored_cache(archive, sealed, uploaded)
    overlay = verified_kinetic_sources(uploaded)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    with threadpool_limits(limits=1):
        approvals = sized.audit_seed_replay(archive, job, plan, evidence, gain, overlay, required_seeds=seeds)
        for number, ((serialized, phase, repeats), thresholds) in enumerate(expected.items()):
            parameters = json.loads(serialized)
            physical_id, protocols, arms = verify_trial(archive, approvals, parameters, repeats, phase,
                                                         sorted(thresholds), job, plan, evidence, gain)
            for idx, (threshold, arm) in enumerate(arms.items()):
                science_gate = all(control["eligible"] for control in arm["controls"])
                complete = len(arm["outputs"]) == len(arm["streams"])
                endpoints = None
                if science_gate and complete:
                    rows = verify_rows(arm["outputs"], arm["streams"], geometry, repeats)
                    endpoints = save(output / f"endpoints_{number:03d}_{idx:02d}.json", rows)
                status = ("independently_verified_native_bank" if endpoints else
                          "native_controls_ineligible" if not science_gate else "native_coverage_incomplete")
                logical = protocols[threshold]
                image_ids = sorted(index for repeat, index in arm["streams"] if repeat == repeats[0])
                if published is not None:
                    verify_producer_summary(published, threshold, arm, physical_id, thresholds[threshold],
                                            parameters, logical, repeats, phase, image_ids, geometry, plan)
                bank = dict(schema=BANK_SCHEMA, status=status, task=task, registration=registration,
                            threshold_hz=threshold, parameters=parameters, repeat_ids=list(repeats),
                            native_controls_eligible=science_gate, controls=arm["controls"], coverage=arm["coverage"], phase=phase,
                            geometry_sha256=geometry["geometry_sha256"], protocol_sha256=logical["protocol_sha256"],
                            trial_identity=gpu.trial_identity(parameters, geometry, logical),
                            physical_trial_identity=physical_id, physical_protocol_sha256=physical["protocol_sha256"],
                            image_ids=image_ids,
                            endpoints=endpoints, paired_plan=request.get("plan"), inventory=inventory,
                            remote=request["remote"], requests=request_pin, source=bind(__file__))
                records.append(save(output / f"bank_{number:03d}_{idx:02d}.json", bank))
    require(bind(inventory["path"]) == inventory and bind(requests) == request_pin,
            "Archive inventory or verification requests changed during review")
    summary = dict(schema="wang_accuracy_dt_native_review_v1", task=task, registration=registration,
                   inventory=inventory, requests=request_pin, banks=records, raw_human_outcomes_used=False,
                   remote_submissions=0, new_native_runs=0)
    return save(output / "review.json", summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=("3class", "4class"))
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--inventory", dest="inventory_path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    print(json.dumps(review(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
