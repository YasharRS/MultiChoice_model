"""Package and validate a private full-Wang joint connector/circuit screen."""

from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import fields
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research import joint_conv3_wang_native as contract
from behavioral.research import joint_conv3_wang_confirm as confirmation
from behavioral.research import joint_conv3_wang_binned as binned
from behavioral.research import joint_conv3_wang_binned_confirm as binned_confirmation
from decision.config import WangConfig
from decision.synaptic_precision import SynapticCircuit
from tools.build_goal38_descriptive_native import DROP_EXPERIMENT_DATA, bootstrap_notebook, checked
from tools.build_goal47_regional_timing_native import (
    OLD_INPUTS, OLD_PLAN_SHA, REQUIREMENTS, ROOT, ROUND, WORK, checked_reference, parent_job,
)
from tools.column_joint_source import verify_notebook_job
from tools.goal38_native_worker_source import render
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate


SCHEMA = "joint_conv3_wang_native_preparation_v1"
SOURCE_SCHEMA = "joint_conv3_wang_native_source_v1"
REVIEW_SCHEMA = "joint_conv3_wang_native_package_review_v1"
WORKER = "behavioral/research/joint_conv3_wang_native_gpu.py"
CONFIRM_WORKER = "behavioral/research/joint_conv3_wang_confirm_gpu.py"
BINNED_WORKER = "behavioral/research/joint_conv3_wang_binned_gpu.py"
BINNED_CONFIRM_WORKER = "behavioral/research/joint_conv3_wang_binned_confirm_gpu.py"
CONFIRM_AUDIT = WORK / "pooled_human_fit_20261113_v47/confirmation_stream_audit_01.json"
LOCAL_SOURCE = (
    "behavioral/research/joint_conv3_wang_native.py",
    "behavioral/research/descriptive_native_contract.py", "bridge/descriptive_native_capsule.py",
)
ARCHIVE_ROOT = "joint_conv3_portable_rates"
ACCOUNTS = {
    "yasharrs": "yasharrs", "yshahir": "yshahir", "aahm18766": "aahm18766",
    "yasharrshahir": "personal", "ibrainbytes": "ibrainbytes", "barekati77": "barekati77",
}
RESERVE = 512 * 2**20
OUTPUT_ALLOWANCE = 104 * 2**20
require = contract.require


def render_worker():
    original = render()
    require(sha256(original).hexdigest() == "75b4980446f7d51027b174bfebf03f770bfe9fb1fa1e5e67ab29c98061663f3e",
            "The verified worker template changed")
    changes = {
        "Goal38 full-corpus native worker": "Weighted Conv3 and intrinsic Wang joint worker",
        "behavioral.research.descriptive_native_contract": "behavioral.research.joint_conv3_wang_native",
        "goal38_descriptive_native_gpu_report_v1": contract.WORKER_SCHEMA,
        "full_corpus_descriptive_connector=True": "weighted_Conv3_connector=True",
        "snn_training=False, recurrent_fitting=False": "snn_training=False, recurrent_fitting=True",
        "Goal38 shared-head full-corpus R0 on two physical devices": "Joint Conv3 and Wang on two physical devices",
        "model.run_args(RateSchedule(schedule), physical)": "model.run_args(RateSchedule(schedule), physical_parameters(plan, batch))",
        "executed_physical_parameters=physical.to_dict()":
            "executed_physical_parameters=physical_parameters(plan, batch).to_dict()",
    }
    source = original.decode()
    for old, new in changes.items():
        require(source.count(old) == 1, f"Expected one adaptation in the verified worker: {old}")
        source = source.replace(old, new)
    compile(source, WORKER, "exec")
    return source.encode()


def engine_for(phase, delivery=None):
    if phase == "confirm":
        return binned_confirmation if delivery else confirmation
    require(phase == "screen", "Unknown joint protocol phase")
    return binned if delivery else contract


def render_phase_worker(phase, delivery=None):
    source = render_worker()
    if delivery is not None:
        require(delivery in binned.DELIVERY, "Unknown binned delivery")
        engine = engine_for(phase, delivery)
        worker = BINNED_WORKER if phase == "screen" else BINNED_CONFIRM_WORKER
        adapted = source.decode().replace(contract.__name__, engine.__name__)
        changes = {
            contract.WORKER_SCHEMA: engine.WORKER_SCHEMA,
            "load_archive, load_capsule, physical_parameters, preflight_job":
                "load_archive, load_capsule, physical_parameters, event_payload, attach_pair, preflight_job",
            "        model.run()": "        event_array, rate_array = attach_pair(model)\n        model.run()",
            "            run_verified_argument_transport(":
                "            event_values, rate_values = event_payload(capsule, batch, cfg, job, e * gain)\n"
                "            arguments = model.run_args(RateSchedule(schedule), physical_parameters(plan, batch))\n"
                "            arguments.update({event_array: event_values, rate_array: rate_values})\n"
                "            run_verified_argument_transport(",
            "br.device, model.run_args(RateSchedule(schedule), physical_parameters(plan, batch)), receipt_path=receipt,":
                "br.device, arguments, receipt_path=receipt,",
            "weighted_Conv3_connector=True, cpu_fallback=False":
                "weighted_Conv3_connector=True, binned_delivery=job['binned_delivery'], cpu_fallback=False",
        }
        for old, new in changes.items():
            require(adapted.count(old) == 1, f"The binned worker adaptation differs: {old}")
            adapted = adapted.replace(old, new)
        if phase == "confirm":
            mark = "            native_end = time.monotonic()"
            require(adapted.count(mark) == 1, "Binned confirmation receipt location changed")
            adapted = adapted.replace(mark, mark + "\n"
                "            if batch['phase'] == DATA and batch['setting']['evidence_case'] != 'protected_reference':\n"
                "                np.savez_compressed(receipt.with_suffix('.input.npz'),\n"
                "                                    values=event_values if job['binned_delivery']=='events' else rate_values)")
        compile(adapted, worker, "exec")
        sources = (*LOCAL_SOURCE, "behavioral/research/joint_conv3_wang_binned.py", "decision/conv3_binned_event_input.py")
        if phase == "confirm":
            sources = (*sources, "behavioral/research/joint_conv3_wang_confirm.py",
                       "behavioral/research/joint_conv3_wang_binned_confirm.py")
        return worker, adapted.encode(), sources
    if phase == "screen":
        return WORKER, source, LOCAL_SOURCE
    adapted = source.decode().replace("behavioral.research.joint_conv3_wang_native",
                                      "behavioral.research.joint_conv3_wang_confirm")
    require(adapted.count(contract.WORKER_SCHEMA) == 1, "Joint worker report schema changed")
    adapted = adapted.replace(contract.WORKER_SCHEMA, confirmation.WORKER_SCHEMA)
    compile(adapted, CONFIRM_WORKER, "exec")
    return CONFIRM_WORKER, adapted.encode(), (*LOCAL_SOURCE, "behavioral/research/joint_conv3_wang_confirm.py")


def rates_payload(task, panel_path, connector_path, direct_fraction=1., direct_gain=1., phase="screen"):
    require(np.isfinite(direct_fraction) and 0 <= direct_fraction <= 1.
            and np.isfinite(direct_gain) and direct_gain > 0., "Invalid direct Conv3 mixing parameters")
    panel, receipt = read(panel_path), read(connector_path)
    require(panel["schema"] == "goal47_regional_timing_train_panel_v1"
            and panel["status"] == "locked_before_candidate_features" and receipt["task"] == task
            and receipt["schema"] == "joint_conv3_connector_v1" and receipt["status"] == "connector_inputs_verified"
            and receipt["panel"] == bind(panel_path), "Exact locked panel and verified direct connector required")
    source = contract.load_archive(checked(receipt["rates"]))
    indices = source["index"]
    expected = np.sort(np.asarray(panel["tasks"][task][phase + "_indices"], dtype=np.int64))
    complete = np.sort(np.asarray(panel["tasks"][task]["screen_indices"] + panel["tasks"][task]["confirm_indices"], dtype=np.int64))
    require(np.array_equal(indices, complete) or np.array_equal(indices, expected),
            "Connector rates differ from the exact registered stimulus support")
    contract.validate_rates(source, indices, int(task[0]))
    rows = np.searchsorted(indices, expected)
    reference = source["reference_hz"][rows]
    direct = source["direct_hz"][rows]
    candidate = (1. - direct_fraction) * reference + direct_fraction * direct_gain * direct
    selected = dict(index=expected, tick_edges=source["tick_edges"],
                    reference_hz=reference, direct_hz=candidate)
    contract.validate_rates(selected, expected, int(task[0]))
    return selected


def make_plan(old, rates, variant, program, audit=None, *, fitted_circuit=None):
    old_plan = read(checked(old["plan"]))
    task = old_plan["task"]
    require(old["plan"]["sha256"] == OLD_PLAN_SHA[task], "Exact protected reference plan required")
    plan = deepcopy(old_plan)
    plan.pop("plan_sha256")
    plan.pop("full_corpus_descriptive_scope")
    reference = plan["reference_candidate"]
    intrinsic = contract.candidate_parameters(task, variant, fitted_circuit).to_dict()
    if fitted_circuit is not None:
        plan["joint_fitted_circuit"] = intrinsic
    candidate = dict(reference, id="joint-"+variant+"-"+program[:10], gain=1., contrast=1.,
                     evidence_case=contract.CASE, mapping_sha256=program, circuit=intrinsic)
    batches = plan["batches"][:4]
    for batch in batches[:2]:
        batch["setting"] = dict(reference, circuit=intrinsic)
    selected = set(rates["index"])
    if audit is not None:
        return make_confirmation_plan(plan, reference, candidate, batches, old_plan["batches"][4:], selected, variant, audit)
    for batch in old_plan["batches"][4:]:
        items = [item if item and item["index"] in selected else None for item in batch["items"]]
        if any(items):
            batches.append(dict(batch, index=len(batches), phase=contract.DATA, setting=candidate, items=items))
    plan.update(stage=contract.DATA, native_execution=contract.BACKEND, candidates=[candidate], batches=batches,
                joint_variant=variant, coverage=dict(image_indices=rates["index"].tolist(),
                    native_data_paths=len(selected), native_repeats_per_image=1, panel_phase="screen"))
    plan["plan_sha256"] = fingerprint(plan)
    contract.dispatch(plan)
    return plan


def make_confirmation_plan(plan, reference, candidate, batches, original, indices, variant, audit):
    records = {(r["index"], r["repeat"]): r for r in audit["matched_streams"]}
    require(set(records) == {(i, repeat) for i in indices for repeat in confirmation.REPEATS}
            and len(records) == len(audit["matched_streams"]), "Exact confirmation stream coverage required")
    missing = {key for key,row in records.items() if row["cached_reference"] is None}
    require(len(missing) == audit["missing_reference_paths"] and audit["archive_paths_verified"] == len(records) - len(missing),
            "Original confirmation missing reference census changed")
    for setting in (candidate, reference):
        for repeat in confirmation.REPEATS:
            for batch in original:
                items = [None] * 20
                for old_slot, item in enumerate(batch["items"]):
                    if item is None or item["index"] not in indices:
                        continue
                    key = item["index"], repeat
                    if setting == reference and key not in missing:
                        continue
                    stream = records[key]
                    slot = stream["slot"]
                    require(slot == (old_slot + repeat) % 20 and stream["seed"] == confirmation.SEED
                            and items[slot] is None, "Confirmation source differs from the audited stream")
                    items[slot] = dict(item, repeat=repeat, expected_slot=slot, original_slot=old_slot)
                if any(items):
                    batches.append(dict(batch, index=len(batches), phase=confirmation.DATA, setting=setting,
                                        paired_repeat=repeat, items=items))
    plan.update(stage=confirmation.DATA, native_execution=confirmation.BACKEND, candidates=[candidate], batches=batches,
                joint_variant=variant, coverage=dict(image_indices=sorted(map(int,indices)),
                    native_data_paths=len(records)+len(missing), candidate_paths=len(records),
                    new_reference_paths=len(missing), missing_reference_pairs=sorted(map(list,missing)),
                    native_repeats_per_image=3, panel_phase="confirm"))
    plan["plan_sha256"] = fingerprint(plan)
    confirmation.dispatch(plan)
    return plan


def select_events(connector, rates, task):
    data = binned.load_archive(checked(read(connector)["events"]))
    indices = rates["index"]
    rows = np.searchsorted(data["index"], indices)
    require(np.array_equal(data["index"][rows], indices), "Binned input stimulus IDs differ from the recorded panel")
    selected = dict(data, index=indices, event_counts=data["event_counts"][rows])
    binned.validate_events(selected, rates, int(task[0]))
    return selected


def write_archive(destination, base, portable, metadata, old, phase="screen", delivery=None, events=None):
    parent = Path(base["bundle_path"])
    require(sha(parent) == base["bundle_sha256"], "Pinned parent bundle changed")
    worker, source, local_sources = render_phase_worker(phase, delivery)
    additions = {
        worker: source,
        **{name: (ROOT / name).read_bytes() for name in local_sources},
        f"{ARCHIVE_ROOT}/manifest.json": metadata,
        f"{ARCHIVE_ROOT}/evidence.npz": portable.read_bytes(),
        **{old["protected_anchor"][name]["relative_path"]: checked(old["anchor_sources"][name]).read_bytes()
           for name in ("raw", "readout")},
    }
    if events is not None:
        additions[f"{ARCHIVE_ROOT}/events.npz"] = events.read_bytes()
    flags = ("contains_human_data", "human_outcomes_included", "contains_vision_weights", "human_response_targets_included")
    with ZipFile(parent) as archive, ZipFile(destination, "x", compression=ZIP_DEFLATED, compresslevel=6) as out:
        parent_manifest = json.loads(archive.read("source_manifest.json"))
        files = parent_manifest["files"]
        require(len(archive.namelist()) == len(set(archive.namelist()))
                and set(archive.namelist()) == set(files) | {"source_manifest.json"}
                and all(parent_manifest[key] is False for key in flags), "Unexpected pinned parent content")
        result = {}
        for name, digest in sorted(files.items()):
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts, "Unsafe pinned parent path")
            if path.parts[0] in DROP_EXPERIMENT_DATA:
                continue
            value = archive.read(name)
            require(sha256(value).hexdigest() == digest and name not in additions, f"Pinned member changed: {name}")
            out.writestr(name, value)
            result[name] = digest
        for name, value in sorted(additions.items()):
            out.writestr(name, value)
            result[name] = sha256(value).hexdigest()
        spec = dict(schema=SOURCE_SCHEMA, task=base["tasks"][0], files=result,
                    pinned_parent_sha256=base["bundle_sha256"], **dict.fromkeys(flags, False))
        encoded = json.dumps(spec, sort_keys=True).encode()
        out.writestr("source_manifest.json", encoded)
    return bind(destination), sha256(encoded).hexdigest()


def verify_package(path, prep, job):
    phase = prep["phase"]
    delivery = prep.get("binned_delivery")
    engine = engine_for(phase, delivery)
    worker, worker_source, _ = render_phase_worker(phase, delivery)
    with TemporaryDirectory(prefix="joint_conv3_check_", dir=path.parent) as temp:
        root = Path(temp).resolve()
        with ZipFile(checked(prep["source_bundle"])) as archive:
            manifest = json.loads(archive.read("source_manifest.json"))
            require(archive.testzip() is None and manifest["schema"] == SOURCE_SCHEMA
                    and manifest["files"][worker] == sha256(worker_source).hexdigest(), "Portable ZIP changed")
            for name in manifest["files"]:
                if name.startswith((ARCHIVE_ROOT+"/", "protected_descriptive_anchor/")):
                    archive.extract(name, root)
        plan = job["native_plan"]
        engine.preflight_job(job, root)
        capsule = engine.load_capsule(job, root)
        cfg = WangConfig(job["n_choices"], batch_size=20, seed=contract.SEED, stim_on_ms=50., stim_off_ms=1050.)
        maximum_hz, maximum_route = 0., 0.
        for batch in plan["batches"]:
            evidence, gain, _, _, schedule = engine.batch_input(capsule, batch, cfg, job, root)
            maximum_hz = max(maximum_hz,float(schedule.max()))
            if delivery:
                payload = engine.event_payload(capsule,batch,cfg,job,evidence*gain)
                maximum_route = max(maximum_route,*[float(values.max()) for values in payload])
    return dict(schema=REVIEW_SCHEMA, status="verified", preparation=bind(path), task=prep["task"],
                native_data_paths=prep["native_paths_planned"], canonical_batches=len(plan["batches"]),
                same_seed_and_slot_verified=True, raw_human_rows_included=False, max_schedule_hz=maximum_hz,
                source_bundle=prep["source_bundle"], varied_Wang_parameters=job["changed_parameters"],
                actual_Conv3_events_replayed=delivery == "events",
                binned_delivery=delivery, max_binned_route_argument=maximum_route)


def selected_screen(screen_path, score_path, task, panel_path, connector_path):
    from tools.collect_joint_conv3_wang_native import check_preparation
    from tools.score_joint_conv3_wang import REPORT_FIELDS, TOL

    screen, _, _, _ = check_preparation(screen_path, sha(screen_path))
    score = read(score_path)
    bank = read(checked(score["bank"]))
    gains = score.get("normalized_gain", {})
    require(screen["phase"] == "screen" and screen["task"] == task
            and screen["panel"] == bind(panel_path) and screen["rate_package"] == bind(connector_path)
            and score["task"] == task and score["phase"] == "screen" and score["panel"] == screen["panel"]
            and score["status"] == "measured_joint_objectives" and gains.keys() == REPORT_FIELDS.keys()
            and all(np.isfinite(value) and value > TOL for value in gains.values())
            and bank["status"] == "verified" and bank["preparation"] == bind(screen_path)
            and bank["readout_eligible"] is True, "A measured improvement in each of the five endpoints is required")
    return screen


def build(panel_path, connector_path, task, account, stamp, variant, direct_fraction=1., direct_gain=1., *,
          phase="screen", selected_preparation=None, qualification=None, delivery=None, fitted_circuit=None):
    require(re.fullmatch(r"\d{8}t\d{6}z", stamp) is not None, "Fresh UTC screen run stamp required")
    panel_path, connector_path = (Path(p).resolve(strict=True) for p in (panel_path, connector_path))
    audit_ref = audit = None
    require(delivery is None or delivery in binned.DELIVERY, "Unknown binned delivery")
    if phase == "confirm":
        require(selected_preparation is not None and qualification is not None,
                "Confirmation requires exact screen preparation and qualification")
        selected_preparation, qualification = map(lambda p: Path(p).resolve(strict=True), (selected_preparation, qualification))
        screen = selected_screen(selected_preparation, qualification, task, panel_path, connector_path)
        require(delivery is None or delivery == screen.get("binned_delivery"),
                "Confirmation must use the selected screen's delivery")
        delivery = screen.get("binned_delivery")
        variant, direct_fraction, direct_gain = screen["variant"], screen.get("direct_fraction", 1.), screen.get("direct_gain", 1.)
        require(fitted_circuit is None or fitted_circuit == screen.get("fitted_circuit"),
                "Confirmation must use the screened circuit")
        fitted_circuit = screen.get("fitted_circuit")
        configured_audit = read(CONFIRM_AUDIT)
        require(configured_audit["schema"] == "goal47_confirmation_reference_streams_v1"
                and configured_audit["status"] == "verified_archive_coverage"
                and configured_audit["panel"] == bind(panel_path)
                and configured_audit["behavioral_rows_read"] is False, "Prospective exact confirmation stream audit required")
        audit = configured_audit["tasks"][task]
        audit_ref = bind(CONFIRM_AUDIT)
    engine = engine_for(phase, delivery)
    if fitted_circuit is not None:
        require(delivery is None and direct_fraction > 0., "Fitted circuits require weighted Conv3 rates")
        identity = dict(circuit=fitted_circuit, connector=bind(connector_path)["sha256"], fraction=float(direct_fraction),
                        gain=float(direct_gain))
        fitted_name = "fit" + fingerprint(identity)[:8]
        require(variant is None or variant == fitted_name, "Fitted variant and physical settings differ")
        variant = fitted_name
    contract.candidate_parameters(task, variant, fitted_circuit)
    require(direct_fraction > 0. or (variant != "w0" and delivery is None),
            "Zero direct input is valid only for a circuit intervention")
    portable = rates_payload(task, panel_path, connector_path, direct_fraction, direct_gain, phase)
    old = read(OLD_INPUTS)["tasks"][task]
    base, parent_proof = parent_job(task)
    profile = ACCOUNTS[account]
    name = f"joint-c3w-{task}-{variant}"
    if delivery:
        name += "-" + delivery.replace("_", "-")
    run_id = f"{name}-{stamp}" if phase == "screen" else f"{name}-confirm-{stamp}"
    work = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    require(disk_usage(WORK).free >= RESERVE + 2*OUTPUT_ALLOWANCE + 24*2**20,
            "Insufficient storage for paired source, output and save reserve")
    with state_lock(work.with_suffix(".lock")):
        require(not work.exists() and not dist.exists(), "Use a fresh immutable run ID")
        work.mkdir()
        dist.mkdir(parents=True)
        rates_file = work / "portable_rates.npz"
        with rates_file.open("xb") as stream:
            np.savez_compressed(stream, **portable)
        program = sha(rates_file)
        plan = make_plan(old, portable, variant, program, audit, fitted_circuit=fitted_circuit)
        events_file = None
        if delivery:
            events_file = work / "portable_events.npz"
            with events_file.open("xb") as stream:
                np.savez_compressed(stream, **select_events(connector_path, portable, task))
            plan.pop("plan_sha256")
            plan.update(stage=engine.DATA, native_execution=engine.BACKEND)
            plan["coverage"]["delivery"] = delivery
            for batch in plan["batches"][4:]:
                batch["phase"] = engine.DATA
            plan["plan_sha256"] = fingerprint(plan)
            engine.dispatch(plan)
        if phase == "screen":
            checked_reference(plan, portable, old["input_review"])
        else:
            from tools.audit_goal47_confirmation_streams import rows_for, verify_artifacts

            refs = audit["original_archives"]
            indices = set(portable["index"].tolist())
            archive = rows_for(refs["reference"], indices, (0,))
            archive.update(rows_for(refs["extra"], indices, (1,2)))
            require(all(row["cached_reference"] == archive[(row["index"], row["repeat"])]["physical_native_path"]
                        for row in audit["matched_streams"] if row["cached_reference"] is not None),
                    "Cached neutral trajectories changed")
            verify_artifacts(task, dict(zip(portable["index"], portable["reference_hz"], strict=True)),
                             archive, audit["exact_inventories"])
        metadata = dict(schema="joint_conv3_wang_portable_v1", task=task,
                        reference_mapping_sha256=contract.PROTECTED[task]["mapping"],
                        frozen_checkpoint_sha256=contract.PROTECTED[task]["checkpoint"],
                        evidence_sha256=program, raw_human_rows_included=False, target_counts_included=False)
        encoded = json.dumps(metadata, sort_keys=True).encode()
        bundle, bundle_manifest = write_archive(work/"source.zip", base, rates_file, encoded, old, phase, delivery, events_file)
        key = f"wang-jc3-{task[0]}c-{variant}" + ("-r3" if phase == "confirm" else "")
        if delivery:
            key += "-e" if delivery == "events" else "-p"
        directory = dist / key
        directory.mkdir()
        slug = "jc3-src-" + bundle["sha256"][:12]
        count = plan["coverage"]["native_data_paths"]
        job = {field: base[field] for field in REQUIREMENTS}
        readout = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50.,
                       gate_fraction=contract.PROTECTED[task]["gate"])
        before, after = contract.physical_parameters(plan), contract.physical_parameters(plan, plan["batches"][0])
        changed = [f.name for f in fields(SynapticCircuit) if getattr(before, f.name) != getattr(after, f.name)]
        job.update(job=key, account=account, profile=profile, directory=str(directory), run_id=run_id,
                   round_id=ROUND, stage=engine.DATA, kernel_slug=f"{account}/{key}-{stamp}",
                   family="Weighted direct Conv3 and intrinsic full Wang, joint objectives",
                   operation="paired_joint_conv3_wang_R3" if phase == "confirm" else "paired_joint_conv3_wang_R0",
                   circuit_variant=engine.CIRCUIT_VARIANT,
                   native_execution=engine.BACKEND, native_plan=plan, changed_parameters=changed,
                   direct_fraction=direct_fraction, direct_gain=direct_gain,
                   native_seed=contract.SEED, decision_readout=readout, required_GPU_workers=2,
                   new_native_image_paths=count, native_control_paths=40, native_anchor_paths=30, expected_version_number=1,
                   stimulus_envelope_ms=1050., sensory_kind="prepared_evidence_capsule", protected_anchor=old["protected_anchor"],
                   descriptive_evidence=dict(relative_directory=ARCHIVE_ROOT, manifest_sha256=sha256(encoded).hexdigest()),
                   connector_weights_changed=True, varied_sensory_parameters=["weighted_Conv3_rate_schedule"],
                   human_data_uploaded=False, raw_human_records_included=False, recurrent_fitting=True,
                   coupling_fitting=True, snn_training=False, human_fitting=False, no_automatic_next_stage=True,
                   software_gpu_account_cap_seconds=None, software_notebook_cap_seconds=None,
                   platform_notebook_limit_seconds=43200, bundle_path=bundle["path"], bundle_sha256=bundle["sha256"],
                   source_manifest_sha256=bundle_manifest,
                   bundle_input=dict(ref=f"{account}/{slug}", file_name="joint_conv3_wang_source.bin",
                                     sha256=bundle["sha256"], is_private=True, version=1),
                   expected_input_versions={slug: dict(owner=account, version=1)})
        if delivery:
            job.update(binned_delivery=delivery, varied_sensory_parameters=["same_target_routed_Conv3", delivery],
                       conv3_events=dict(delivery=delivery, gain=direct_fraction*direct_gain,
                           relative_path=f"{ARCHIVE_ROOT}/events.npz", sha256=sha(events_file)))
        doc = bootstrap_notebook(base, job)
        cell, = (row for row in doc["cells"] if row["cell_type"] == "code")
        old_import = "import behavioral.research.goal38_descriptive_native_gpu as worker"
        require(cell["source"].count(old_import) == 1, "Unexpected pinned notebook import")
        worker_module = render_phase_worker(phase, delivery)[0][:-3].replace("/", ".")
        cell["source"] = cell["source"].replace(old_import, f"import {worker_module} as worker")
        if doc["cells"][0]["cell_type"] == "markdown":
            doc["cells"][0]["source"] = "# Full-Wang joint fit pilot\nWeighted Conv3 rates and changed intrinsic Wang parameters."
        nb = directory/"native_images.ipynb"
        write_json(nb, doc)
        job["notebook_sha256"] = sha(nb)
        kernel, _, _ = prepare_job(base)
        kernel.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1], code_file=nb.name,
                      dataset_sources=[job["bundle_input"]["ref"]])
        require(kernel["is_private"] is True and kernel["enable_gpu"] is True
                and kernel["docker_image"] == job["required_docker_image"], "Exact pinned private GPU metadata required")
        metadata_path = directory/"kernel-metadata.json"
        write_json(metadata_path, kernel)
        write_json(directory/"job-spec.json", job)
        verify_notebook_job(nb, job)
        validate(job)
        prepare_job(job)
        jobs = dist/"jobs_manifest.json"
        write_json(jobs, dict(schema="parallel_vision_jobs_v1", run_id=run_id, round_id=ROUND, stage=engine.DATA, jobs=[job]))
        state = work/"deployment.json"
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs),
                               jobs={key: dict(ref=job["kernel_slug"], account=account, profile=profile,
                                               version_number=None, status="PREPARED_NOT_SUBMITTED")}))
        proof = work/"preparation.json"
        prep = dict(schema=SCHEMA, status="prepared_not_submitted", task=task, phase=phase, panel=bind(panel_path),
                    recorded_at=datetime.now(timezone.utc).isoformat(), builder=bind(Path(__file__)),
                    pinned_parent=bind(parent_proof), input_review=old["input_review"], variant=variant,
                    direct_fraction=direct_fraction, direct_gain=direct_gain,
                    rate_package=bind(connector_path), portable_rates=bind(rates_file), protected_plan=old["plan"],
                    jobs_manifest=bind(jobs), state=bind(state), initial_state=bind(state), notebook=bind(nb),
                    source_bundle=bundle, kernel_metadata={key: bind(metadata_path)}, native_paths_planned=count,
                    control_and_replay_batches=4,
                    remaining_forecast_bytes_including_512MiB_save_reserve=RESERVE+2*OUTPUT_ALLOWANCE,
                    new_remote_submissions=0, human_data_uploaded=False, goal_complete=False)
        if phase == "confirm":
            prep.update(confirmation_audit=audit_ref, selected_screen_preparation=bind(selected_preparation),
                        screen_qualification=bind(qualification), candidate_paths=plan["coverage"]["candidate_paths"],
                        missing_reference_paths=plan["coverage"]["new_reference_paths"])
        if fitted_circuit is not None:
            prep["fitted_circuit"] = fitted_circuit
        if delivery:
            prep.update(binned_delivery=delivery, portable_events=bind(events_file))
        write_json(proof, prep)
        write_json(work/"offline_package_review_01.json", verify_package(proof, prep, job))
    return bind(proof)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--connector", type=Path, required=True)
    parser.add_argument("--task", choices=contract.PROTECTED, required=True)
    parser.add_argument("--account", choices=ACCOUNTS, required=True)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--variant", choices=contract.VARIANTS)
    parser.add_argument("--direct-fraction", type=float, default=1.)
    parser.add_argument("--direct-gain", type=float, default=1.)
    parser.add_argument("--phase", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--selected-screen-preparation", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--binned-delivery", choices=binned.DELIVERY)
    args = parser.parse_args()
    print(json.dumps(build(args.panel, args.connector, args.task, args.account, args.stamp, args.variant,
                           args.direct_fraction, args.direct_gain, phase=args.phase,
                           selected_preparation=args.selected_screen_preparation, qualification=args.qualification,
                           delivery=args.binned_delivery)))


if __name__ == "__main__":
    main()
