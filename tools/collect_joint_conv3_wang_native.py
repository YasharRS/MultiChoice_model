"""Independently recover paired choice, latency and gap from a joint native worker."""

from argparse import ArgumentParser
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import FunctionType

import numpy as np

from behavioral.research import joint_conv3_wang_native as contract
from behavioral.research.control_eligibility import preferred_response
from decision.config import WangConfig
from tools import collect_goal47_regional_timing_native as prior
from tools.build_joint_conv3_wang_native import (
    ACCOUNTS, ARCHIVE_ROOT, REVIEW_SCHEMA, SCHEMA, SOURCE_SCHEMA,
    checked, checked_reference, engine_for, render_phase_worker,
)
from tools.collect_goal37_k4_constrained_native import embedded_job, safe_member
from tools.collect_goal37_temporal_contrast import OUTPUT, endpoint_rows
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.run_goal37_recurrence_native import WEIGHTS
from tools.upload_private_wang_bundles import validate
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


BANK_SCHEMA = "joint_conv3_wang_native_bank_v1"
PRIOR_COLLECTOR_SHA = "729e96a7ce50ab8534455239b08950feac7934c30d246137c5ed14bf8a702550"
LEGACY_CIRCUIT_SOURCES = {
    "behavioral/research/joint_conv3_wang_native.py": {
        "f2dfc6bafd5a2d4301b7bd29b0eefac655306711046ccdd34d7c97b3fc608f9d",
        "51b24b901befff6c470c5b89f6c061046ba35484c7cea6fca903f8583667d497",
    },
    "behavioral/research/joint_conv3_wang_confirm.py": {
        "7ba70d547a940c274bbd959d46597e7561dac2fdf8cd7acdbd6c85de8cdf9b4b",
    },
}
require = contract.require


def check_preparation(preparation, digest):
    require(sha(preparation) == digest, "Exact immutable joint preparation required")
    prep = read(preparation)
    task = prep["task"]
    phase = prep["phase"]
    jobs = checked(prep["jobs_manifest"])
    job, = read(jobs)["jobs"]
    engine = engine_for(phase, prep.get("binned_delivery"))
    require(prep["schema"] == SCHEMA and prep["status"] == "prepared_not_submitted" and phase in ("screen", "confirm")
            and job["tasks"] == [task] and job["new_native_image_paths"] == prep["native_paths_planned"]
            and job["profile"] == ACCOUNTS[job["account"]] and job["expected_version_number"] == 1
            and job["native_execution"] == engine.BACKEND and job["recurrent_fitting"] is True
            and job["connector_weights_changed"] is True and job["native_plan"]["joint_variant"] == prep["variant"]
            and job["native_plan"].get("joint_fitted_circuit") == prep.get("fitted_circuit")
            and job["human_data_uploaded"] is False and job["required_GPU_workers"] == 2,
            "Joint screen coverage, account or circuit settings differ")
    review_path = Path(prep["state"]["path"]).parent / "offline_package_review_01.json"
    review = read(review_path)
    require(review["schema"] == REVIEW_SCHEMA and review["status"] == "verified"
            and review["preparation"] == bind(preparation) and review["source_bundle"] == prep["source_bundle"]
            and review["native_data_paths"] == prep["native_paths_planned"] and review["same_seed_and_slot_verified"] is True
            and review["raw_human_rows_included"] is False
            and review["actual_Conv3_events_replayed"] == (prep.get("binned_delivery") == "events")
            and review.get("binned_delivery") == prep.get("binned_delivery") == job.get("binned_delivery")
            and review["varied_Wang_parameters"] == job["changed_parameters"], "Cold joint review differs")
    for ref in (prep["panel"], prep["rate_package"], prep["portable_rates"], prep["input_review"],
                prep["protected_plan"], prep["pinned_parent"], prep["source_bundle"]):
        checked(ref)
    if phase == "confirm":
        audit = read(checked(prep["confirmation_audit"]))
        require(audit["panel"] == prep["panel"] and audit["status"] == "verified_archive_coverage"
                and (prep["candidate_paths"], prep["missing_reference_paths"])
                == (90*int(task[0]), audit["tasks"][task]["missing_reference_paths"])
                and job["new_native_image_paths"] == prep["candidate_paths"] + prep["missing_reference_paths"],
                "Associated reference replay coverage is incomplete")
        checked(prep["selected_screen_preparation"])
        checked(prep["screen_qualification"])
    else:
        require(job["new_native_image_paths"] == 30*int(task[0]), "Joint screen scope differs")
    if prep.get("binned_delivery"):
        require(sha(checked(prep["portable_events"])) == job["conv3_events"]["sha256"],
                "The archived portable events differ")
    require(checked(prep["kernel_metadata"][job["job"]]) == Path(job["directory"]) / "kernel-metadata.json",
            "Wrong private notebook metadata")
    verify_notebook_job(checked(prep["notebook"]), job)
    validate(job)
    prepare_job(job)
    return prep, jobs, job, bind(review_path)


def terminal_auth(prep, job, terminal, server):
    work = Path(prep["state"]["path"]).resolve().parent
    require(terminal == work/"terminal_deployment_01.json" and server == work/"server_submission_validation_01.json",
            "Use exact work-local terminal manifest and official proof")
    state, proof_doc = read(terminal), read(server)
    saved = state["jobs"][job["job"]]
    proof, = proof_doc["jobs"]
    source = job["bundle_input"]
    access = saved["preflight"]["datasets"][source["ref"].split("/")[-1]]
    require(state["run_id"] == job["run_id"] and set(state["jobs"]) == {job["job"]}
            and Path(state["jobs_manifest"]).resolve() == checked(prep["jobs_manifest"])
            and proof_doc["schema"] == "official_private_GPU_exact_submission_review_v1" and proof_doc["status"] == "verified"
            and proof_doc["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"]
            and proof["ref"] == saved["ref"] == job["kernel_slug"] and proof["version"] == saved["version_number"] == 1
            and proof["is_private"] is True and proof["enable_gpu"] is True and proof["requested_machine"] == "NvidiaTeslaT4"
            and proof["source_fingerprint"] == saved["source_fingerprint"] == prepare_job(job)[2]
            and saved["preflight"]["ok"] is True and access["is_private"] is True and access["access"] == "ok"
            and source["is_private"] is True and source["version"] == access["version"] == 1
            and source["sha256"] == job["bundle_sha256"] and source["ref"].split("/")[0] == job["account"]
            and not any(job[key] for key in ("raw_human_records_included", "human_data_uploaded", "human_fitting", "snn_training"))
            and job["recurrent_fitting"] is True and job["connector_weights_changed"] is True,
            "Authenticated joint terminal job differs")
    inv = WindowsArtifactInventory(work/"artifact_inventory"/f"{job['job']}.json",job,saved,work)
    require(inv.value["backup_complete"] is True and inv.value["session_status"] == saved["status"]
            and not inv.unavailable and not inv.value.get("listing_stale"), "Complete exact-version preservation required")
    evidence = saved.get("completion_evidence")
    if evidence is not None:
        require(evidence.get("status", "COMPLETE") == saved["status"] and evidence == inv.value.get("completion_evidence")
                and evidence["source"] == "exact_version_published_joint_report"
                and evidence["report_name"] == OUTPUT+"report.json"
                and sha(inv.get(evidence["report_name"])) == evidence["sha256"],
                "Archived joint publication evidence differs")
    return work, saved, proof, inv


def frozen_checkpoint(inv, job, task, work):
    if inv.value.get("input_weights", {}).get("files"):
        return prior.frozen_checkpoint(inv, job, task, work)
    # Earlier joint-wave controllers archived notebook outputs before requesting
    # a local checkpoint copy. Bind the identical checkpoint at its already
    # preserved location instead of downloading or copying an unrelated file.
    from tools.vision_artifacts import sha256_file

    digest = contract.PROTECTED[task]["checkpoint"]
    require(job["expected_checkpoint_sha256"][task] == digest, "Protected vision identity differs")
    matches = [path for path in (WEIGHTS / task).glob(f"checkpoint-{digest}.*")
               if path.is_file() and sha256_file(path) == digest]
    require(len(matches) == 1, "Exactly one previously preserved frozen checkpoint is required")
    return bind(matches[0])


def source_proof(prep, job, inv, source, engine):
    require(sha(prior.__file__) == PRIOR_COLLECTOR_SHA, "Verified source checker changed")
    worker, generated, sources = render_phase_worker(prep["phase"],prep.get("binned_delivery"))
    if prep.get("fitted_circuit") is None:
        from zipfile import ZipFile

        with ZipFile(checked(prep["source_bundle"])) as archive:
            members = json.loads(archive.read("source_manifest.json"))["files"]
        # The original verifier still checks the published bytes of every archived member.
        sources = tuple(name for name in sources if members[name] not in LEGACY_CIRCUIT_SOURCES.get(name, ()))
    scope = dict(vars(prior), contract=engine, ARCHIVE_ROOT=ARCHIVE_ROOT, LOCAL_SOURCE=sources,
                 SOURCE_SCHEMA=SOURCE_SCHEMA, WORKER=worker, render_worker=lambda: generated)
    return FunctionType(prior.source_proof.__code__, scope)(prep, job, inv, source)


def verify_binned_receipt(original, inv, path, parameters, schedule, values, replay=None, saved_input=False):
    receipt = inv.json(path)
    dispatched = {name: value for name, value in zip(
        ("wang_conv3_event_values.values","wang_conv3_rate_values.values"), values, strict=True)}
    sent = {rec["variable"]: rec for rec in receipt["arrays"] if rec["variable"] in dispatched}
    require(sent.keys() == dispatched.keys(), "Binned arguments were not sent to the actual device")
    for name, value in dispatched.items():
        record = sent[name]
        require(record["kind"] == "TimedArray" and record["shape"] == list(value.shape)
                and record["dtype"] == "float64"
                and record["bytes"] == value.nbytes and record["exact_official_serialized_bytes"] is True,
                f"Binned argument transport differs at {path}")
        if record["sha256"] != sha256(value.tobytes()).hexdigest():
            require(value.any(), f"Binned zero argument bytes differ at {path}")
            if replay is not None:
                replay.verify(path, record["sha256"], value)
            elif saved_input:
                artifact = inv.get(str(Path(path).with_suffix(".input.npz").as_posix()))
                with np.load(artifact, allow_pickle=False) as arrays:
                    actual = arrays["values"]
                require(actual.shape == value.shape and actual.dtype == value.dtype
                        and sha256(actual.tobytes()).hexdigest() == record["sha256"],
                        f"Archived routed input bytes differ at {path}")
                np.testing.assert_array_equal(actual == 0., value == 0.)
                np.testing.assert_allclose(actual, value, rtol=1e-13, atol=0.)
            else:
                raise ValueError(f"Binned event or routed rate bytes differ at {path}")

    class RateReceipt:
        def json(self, location):
            if location != path:
                return inv.json(location)
            return dict(receipt, arrays=[rec for rec in receipt["arrays"] if rec["variable"] not in dispatched])

        def get(self, location):
            return inv.get(location)

    return original(RateReceipt(),path,parameters,schedule)


class BinnedArgumentReplay:
    """Bind alternate-platform roundoff to the actual GPU argument bytes."""

    def __init__(self, target, job):
        require(job.get("binned_delivery") in ("events", "routed_rate"), "Only binned arguments need replay")
        key = "jc3-routed-input-replay-" + ("e" if job["binned_delivery"] == "events" else "p")
        root = Path(target).resolve(strict=True)
        manifest, state = (read(root / name) for name in ("jobs_manifest.json", "deployment.json"))
        helper, = (row for row in manifest["jobs"] if row["job"] == key)
        saved = state["jobs"][key]
        metadata, _, fingerprint = prepare_job(helper)
        require(manifest["run_id"] == state["run_id"] == root.name and Path(state["jobs_manifest"]).resolve()
                == root/"jobs_manifest.json" and saved["status"] == "COMPLETE" and saved["version_number"] == 1
                and saved["ref"] == helper["kernel_slug"] and saved["source_fingerprint"] == fingerprint
                and helper["account"] == job["account"] and helper["expected_input_versions"] == job["expected_input_versions"]
                and metadata["is_private"] is True
                and (metadata["enable_gpu"] is False or metadata.get("docker_image") == job["required_docker_image"])
                and metadata["dataset_sources"] == [job["bundle_input"]["ref"]],
                "Replay must use the authenticated existing private input and exact notebook version")
        path = root/"artifact_inventory"/(key+".json")
        self.inventory = WindowsArtifactInventory(path, helper, saved, root)
        require(self.inventory.value["backup_complete"] is True and not self.inventory.unavailable
                and self.inventory.value["session_status"] == "COMPLETE", "Complete input replay inventory required")
        report_path = "replay_input/receipt_replay.json"
        report = self.inventory.json(report_path)
        require(report["status"] == "complete" and report["bundle_sha256"] == job["bundle_sha256"]
                and report["native_plan_sha256"] == job["native_plan"]["plan_sha256"]
                and report["delivery"] == job["binned_delivery"], "Exact binned replay source required")
        self.batches = {row["index"]: row for row in report["records"]}
        require(len(self.batches) == len(report["records"])
                and self.batches.keys() == {b["index"] for b in job["native_plan"]["batches"] if b["phase"] not in contract.TECHNICAL},
                "Replay batch census differs")
        self.proof = dict(notebook=saved["ref"], version=1, inventory=bind(path),
                          replay_report=bind(self.inventory.get(report_path)), exact_gpu_argument_hashes_replayed=[])

    def verify(self, receipt_path, digest, expected):
        index = int(Path(receipt_path).stem.removeprefix("batches__batch_"))
        row = self.batches[index]
        name = f"batch_{index:04d}.npz"
        require(row["file"] == name and row["input_sha256"] == digest, f"GPU and replay hashes differ for {name}")
        file = self.inventory.get("replay_input/" + name)
        require(sha(file) == row["output_sha256"], f"Replay artifact differs for {name}")
        with np.load(file, allow_pickle=False) as arrays:
            require(arrays.files == ["values"], f"Unrecognized replay payload for {name}")
            actual = arrays["values"]
        require(actual.shape == expected.shape and actual.dtype == expected.dtype
                and sha256(actual.tobytes()).hexdigest() == digest, f"Exact argument bytes differ for {name}")
        np.testing.assert_array_equal(actual == 0., expected == 0.)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.)
        self.proof["exact_gpu_argument_hashes_replayed"].append(dict(batch=index, sha256=digest))


def replay_verifiers(proof, engine=contract, binned_replay=None):
    old_verify, old_parallel = prior.replay_verifiers(proof)
    scope = dict(old_parallel.__globals__, contract=engine)
    # Protected anchors still use the frozen compiled configuration. Candidate
    # batches must prove the exact changed intrinsic arrays in device receipts.
    code = getsource(old_verify)
    old = 'contract.physical_parameters(job["native_plan"]).to_dict()'
    require(code.count(old) == 1, "The verified batch receipt checker changed")
    code = code.replace(old, 'contract.physical_parameters(job["native_plan"], batch).to_dict()')
    if hasattr(engine, "event_payload"):
        target = "verify_receipt(inv,receipt_path,[physical]*20,schedule)"
        require(code.count(target) == 1, "Pinned argument verifier source changed")
        code = code.replace(target, "verify_binned_receipt(verify_receipt, inv, receipt_path, [physical]*20,"
                            " schedule, contract.event_payload(capsule, batch, cfg, job, e*gain), binned_replay, saved_input)")
        scope.update(verify_binned_receipt=verify_binned_receipt, binned_replay=binned_replay,
                     saved_input=engine.DATA.endswith("_R3"))
    exec(compile(code, str(Path(__file__)), "exec"), scope)
    return scope["verify_batch"], FunctionType(old_parallel.__code__, scope)


def native_endpoints(job, task, batch, slots, decoded, engine):
    if "paired_repeat" not in batch:
        yield from endpoint_rows(job, task, batch, slots, decoded, engine.SEED)
        return
    from behavioral.research.case_locked_readout import row_metadata

    policy = job["decision_readout"]
    for slot in slots:
        item = batch["items"][slot]
        latency = float(decoded["neural_latency_ms"][slot])
        gap = float(decoded["confidence_rate_gap_hz"][slot])
        yield dict(task=task, candidate=batch["setting"]["id"], setting=batch["setting"],
                   phase=batch["phase"], batch=batch["index"], slot=slot, **item,
                   choice=int(decoded["choice"][slot]), tie=bool(decoded["tie"][slot]),
                   timeout=bool(decoded["timeout"][slot]), L_s=latency/1000. if np.isfinite(latency) else None,
                   gap_hz=gap if np.isfinite(gap) else None, native_seed=engine.SEED,
                   threshold_hz=policy["threshold_hz"], readout_gate_fraction=policy["gate_fraction"],
                   **row_metadata(policy), physical_native_path=dict(ref=job["kernel_slug"], version=1,
                        batch=batch["index"], slot=slot, seed=engine.SEED))


def confirmation_references(prep, portable):
    from tools.audit_goal47_confirmation_streams import rows_for, verify_artifacts

    task = prep["task"]
    audit = read(checked(prep["confirmation_audit"]))["tasks"][task]
    paths = audit["original_archives"]
    indices = set(portable["index"].tolist())
    rows = rows_for(paths["reference"], indices, (0,))
    rows.update(rows_for(paths["extra"], indices, (1,2)))
    stream = {(row["index"], row["repeat"]): row for row in audit["matched_streams"]}
    require(set(rows) == {key for key, row in stream.items() if row["cached_reference"] is not None}
            and all(row["physical_native_path"] == stream[key]["cached_reference"] for key, row in rows.items()),
            "Archived confirmation reference identities changed")
    verify_artifacts(task, dict(zip(portable["index"], portable["reference_hz"], strict=True)),
                     rows, audit["exact_inventories"])
    return rows, stream


def collect_completed(inv, job, prep, source, proof, engine, binned_replay=None):
    cfg = WangConfig(job["n_choices"], batch_size=20, seed=engine.SEED, stim_on_ms=50., stim_off_ms=1050.)
    plan = job["native_plan"]
    task = prep["task"]
    report = inv.json(OUTPUT+"report.json")
    published = {name[len(OUTPUT):] for name in inv.verified if name.startswith(OUTPUT)}-{"report.json"}
    require(report["schema"] == engine.WORKER_SCHEMA and report["status"] == "complete"
            and report["job"] == embedded_job(job) and report["config"] == cfg.to_dict() and report["worker_exit_code"] == 0
            and report["native_execution"] == engine.BACKEND and report["circuit_variant"] == engine.CIRCUIT_VARIANT
            and report["physical_parameters"] == engine.physical_parameters(plan).to_dict()
            and report["cpu_fallback"] is False and report["gpu_preflight"]["status"] == "passed"
            and len(report["gpu_preflight"]["gpu"].strip().splitlines()) >= 2
            and report["weighted_Conv3_connector"] is True and report["recurrent_fitting"] is True
            and report.get("binned_delivery") == prep.get("binned_delivery")
            and report["human_data_uploaded"] is False and set(report["artifacts"]) == published,
            "Published joint native worker differs")
    for name, ref in report["artifacts"].items():
        inv.bound(OUTPUT+str(safe_member(name)), ref)
    engine.preflight_job(job, source)
    capsule = engine.load_capsule(job, source)
    verify_batch, verify_parallel = replay_verifiers(proof, engine, binned_replay)
    data, workers, parallel_proof = verify_parallel(inv, job, cfg, capsule, source, report)
    portable = engine.load_archive(checked(prep["portable_rates"]))
    if prep["phase"] == "screen":
        cached = checked_reference(plan, portable, prep["input_review"],
                                   decode=lambda raw: prior.prior.decode(raw, cfg.n_choices, job["decision_readout"])[1])
        baseline, streams = {(i, 0): row for i, row in cached.items()}, None
    else:
        baseline, streams = confirmation_references(prep, portable)
    candidates = {}
    controls = {}
    for entry in data["batches"]:
        i = entry["index"]
        batch = plan["batches"][i]
        slots, decoded, schedule, _, _ = verify_batch(inv, OUTPUT+f"batches/batch_{i:04d}/",
                                                       job, batch, cfg, capsule, source)
        if i == 0:
            controls["background_crossings"] = int(np.count_nonzero(~decoded["timeout"]))
        elif i == 1:
            controls["preferred"] = preferred_response(batch["items"], decoded["choice"], cfg.n_choices)
            equal_slots = [slot for slot, item in enumerate(batch["items"]) if item["control"] == "equal"]
            controls["equal"] = dict(n=len(equal_slots), choices=decoded["choice"][equal_slots].tolist(),
                                     ties=int(np.count_nonzero(decoded["tie"][equal_slots])),
                                     timeouts=int(np.count_nonzero(decoded["timeout"][equal_slots])))
        elif batch["phase"] == engine.DATA:
            for row in native_endpoints(job, task, batch, slots, decoded, engine):
                key = row["index"], row["repeat"]
                row["input_mean_hz"] = schedule[500:10500,row["slot"]].mean(axis=0).tolist()
                if batch["setting"]["evidence_case"] == engine.REFERENCE_CASE:
                    require(streams is not None and key not in baseline and streams[key]["cached_reference"] is None
                            and row["slot"] == streams[key]["slot"] and row["native_seed"] == streams[key]["seed"],
                            "New reference escaped exact missing streams")
                    baseline[key] = row
                else:
                    require(key not in candidates, "Duplicate native candidate path")
                    candidates[key] = row
    for key, row in candidates.items():
        old = baseline[key]
        fields = ("slot", "native_seed", "repeat", "source_id", "noise_level", "label")
        require(all(row[f] == old[f] for f in fields) and row["native_seed"] == engine.SEED,
                "Candidate and reference stimuli or physical streams differ")
        row["paired_baseline_native_path"] = old["physical_native_path"]
    nominal = {name: controls[name] for name in ("background_crossings","preferred")}
    eligible = nominal["background_crossings"] <= 1 and nominal["preferred"]["eligible"]
    count = len(candidates)
    reference_count = prep.get("missing_reference_paths", 0)
    require(inv.json(OUTPUT+"parallel_workers/gpu0/nominal_gate.json") == {"background_crossings":nominal["background_crossings"]}
            and inv.json(OUTPUT+"parallel_workers/gpu1/nominal_gate.json") == {"preferred":nominal["preferred"]}
            and all(w["nominal_controls"] == nominal and w["scientific_nominal_ineligible"] == (not eligible) for w in workers)
            and data["scientific_nominal_ineligible"] == (not eligible)
            and data["actual_native_image_paths"] == (count + reference_count if eligible else 0)
            and count == (prep["native_paths_planned"] - reference_count if eligible else 0)
            and (not eligible or candidates.keys() == baseline.keys())
            and report["scientific_status"] == ("native_paths_complete" if eligible else "native_control_infeasible"),
            "Joint controls, changed parameters or native coverage differ")
    details = dict(scientific_status=report["scientific_status"], parallel=parallel_proof, nominal_controls=controls,
                   readout_eligible=eligible, native_data_paths=len(candidates), paired_baseline_paths=len(candidates),
                   new_reference_paths=reference_count if eligible else 0,
                   native_repetitions_per_image=plan["coverage"]["native_repeats_per_image"] if eligible else 0,
                   final_R10_confirmation=False, worker_wall_seconds=report["wall_seconds"],
                   image_indices=sorted({index for index, _ in baseline}))
    return details, {key: prior.normalized_row(row) for key,row in candidates.items()}, {
        key: prior.normalized_row(row) for key,row in baseline.items()}


def collect(preparation, digest, terminal, server, output, *, binned_input_replay=None):
    started, cpu = time.monotonic(), time.process_time()
    preparation, terminal, server, output = (Path(p).resolve() for p in (preparation,terminal,server,output))
    prep, _, job, package_review = check_preparation(preparation, digest)
    task = prep["task"]
    engine = engine_for(prep["phase"], prep.get("binned_delivery"))
    work, saved, proof, inv = terminal_auth(prep, job, terminal, server)
    require(output.parent == work and not output.exists(), "Fresh comparison must stay inside the exact run")
    fraction = prep.get("direct_fraction", 1.)
    delivery = {"events":"binned_Conv3_weighted_AMPA", "routed_rate":"rate_matched_per_target_Poisson"}.get(
        prep.get("binned_delivery"), "weighted_Conv3_rate_Poisson")
    result = dict(schema=BANK_SCHEMA, task=task, phase=prep["phase"], variant=prep["variant"],
                  panel=prep["panel"], preparation=bind(preparation), package_review=package_review,
                  terminal_state=bind(terminal), official_submission=bind(server), collector=bind(__file__),
                  jobs_manifest=prep["jobs_manifest"], rate_package=prep["rate_package"],
                  stimulus_program_sha256=prep["portable_rates"]["sha256"], inventory=bind(inv.path),
                  stimulus_delivery=delivery, direct_fraction=fraction,
                  direct_gain=prep.get("direct_gain", 1.), changed_Wang_parameters=job["changed_parameters"],
                  published_files_rehashed=len(inv.verified),
                  published_bytes=sum(row["downloaded_bytes"] for row in inv.files.values()),
                  frozen_checkpoint=frozen_checkpoint(inv, job, task, work), terminal_status=saved["status"],
                  human_fit_accepted=False, held_generalization_established=False)
    if saved["status"] != "COMPLETE":
        result.update(status="verified_terminal_technical_failure", readout_eligible=False,
                      native_data_paths=None, paired_baseline_paths=0, native_repetitions_per_image=0)
    else:
        result["pinned_runtime"] = verify_pinned_worker(job, proof, inv)
        replay = BinnedArgumentReplay(binned_input_replay, job) if binned_input_replay else None
        if replay is None and prep["phase"] == "screen" and prep.get("binned_delivery") == "routed_rate":
            # Existing routed screening inputs can be reused when the only
            # change is the intrinsic circuit. Each new receipt still proves
            # its own exact argument digest in verify().
            from tools.run_joint_conv3_wang_wave import RECORD
            previous = RECORD.with_name("execution_binned_kinetics_retry.json")
            archived_replay = RECORD.parent / "input_replay_20261113t151223z"
            if previous.is_file() and archived_replay.is_dir():
                for row in read(previous)["waves"][0]["jobs"]:
                    old = read(checked(row["preparation"]))
                    if old.get("binned_delivery") != "routed_rate":
                        continue
                    old_job, = read(checked(row["manifest"]))["jobs"]
                    same_inputs = all(old[key]["sha256"] == prep[key]["sha256"]
                                      for key in ("portable_events", "portable_rates"))
                    same_slots = [b["items"] for b in old_job["native_plan"]["batches"][4:]] == [
                        b["items"] for b in job["native_plan"]["batches"][4:]]
                    if same_inputs and same_slots:
                        replay = BinnedArgumentReplay(archived_replay, old_job)
        with TemporaryDirectory(prefix="joint_conv3_verify_", dir=work) as temp:
            source = Path(temp).resolve()
            result["source_proof"] = source_proof(prep, job, inv, source, engine)
            body, candidates, reference = collect_completed(inv, job, prep, source, result["source_proof"], engine, replay)
            result.update(status="verified", **body)
        if replay is not None:
            result["binned_input_replay"] = replay.proof
    with state_lock(output):
        output.mkdir()
        if result["readout_eligible"]:
            result["candidate_endpoint"] = prior.prior.write_rows(output/"candidate_endpoints.jsonl", candidates)
            result["reference_endpoint"] = prior.prior.write_rows(output/"reference_endpoints.jsonl", reference)
        result.update(actual_process_seconds=time.process_time()-cpu, actual_wall_seconds=time.monotonic()-started)
        path = output/"comparison.json"
        write_json(path, result)
    return bind(path)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("preparation","terminal","server","output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--preparation-sha256", required=True)
    parser.add_argument("--binned-input-replay", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.preparation, args.preparation_sha256, args.terminal, args.server, args.output,
                             binned_input_replay=args.binned_input_replay)))


if __name__ == "__main__":
    main()
