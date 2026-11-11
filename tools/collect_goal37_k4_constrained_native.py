"""Verify and collect the protected-paired K4 constrained native pilot."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np

from behavioral.pilot.common import THRESHOLDS
from behavioral.research import constrained_brier_native_gpu as native
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.dual_gpu import native_equal
from decision.config import WangConfig
from decision.protected_kinetic_validation import load_index
from decision.readout import causal_rates, threshold_readout
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_goal37_sensory_composition import frozen_checkpoint, write_rows
from tools.collect_goal37_temporal_contrast import OUTPUT, arrays, cpu_cuda_gate, endpoint_rows, same_arrays
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_goal37_sensory_composition_choices import checked, endpoints, require
from tools.review_synaptic_precision_readback import verify_receipt
from tools.score_goal37_k4_constrained_native import BANK_SCHEMA, scope
from tools.verify_paired_parallel_native import concurrent_interval, replay_equal
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


ROOT = Path(__file__).resolve().parents[1]
CHECK_SOURCES = (
    "behavioral/research/constrained_brier_native_gpu.py", "bridge/constrained_brier_capsule.py",
    "behavioral/research/case_parallel_gpu.py", "behavioral/research/case_locked_readout.py",
    "behavioral/research/dual_gpu.py", "behavioral/research/connector_gpu.py", "bridge/schedule.py",
    "decision/protected_kinetic_validation.py", "decision/cuda_toolchain.py", "decision/readout.py",
    "decision/synaptic_precision.py", "decision/standalone_argument_readback.py",
)
EXTRACT_PREFIXES = ("evidence_inputs/", "constrained_evidence/", "validation_evidence/protected_kinetics/",
                    "protected_connector_anchor/")
BATCH_FILES = ("activity.npz", "readout.npz", "selected_readout.npz", "batch.json",
               "protected_anchor_verification.json")
REFERENCE_SHA = "43478151524cdf44b4913fec496b5bb1a8878fed657c1f96920b8a168e522a7c"


def safe_member(name):
    path = PurePosixPath(name)
    require(path.parts and not path.is_absolute() and str(path) == name
            and all(part not in (".", "..") and ":" not in part and chr(92) not in part for part in path.parts),
            "Unsafe source member")
    return path


def verify_source(prep, job, temporary, inv):
    prefix = "wang_code/" + job["bundle_sha256"][:16] + "/"
    require(prep["source_bundle"] == dict(path=job["bundle_path"],sha256=job["bundle_sha256"]),
            "Immutable source ZIP identity differs")
    with ZipFile(checked(prep["source_bundle"])) as archive:
        names = archive.namelist()
        payload = archive.read("source_manifest.json")
        manifest = json.loads(payload)
        files = manifest["files"]
        require(len(names) == len(set(names)) and set(names) == set(files) | {"source_manifest.json"}
                and manifest["schema"] == "goal37_k4_constrained_connector_immutable_source_v1"
                and manifest["independent_input_review_sha256"] == prep["input_review"]["sha256"]
                and manifest["contains_human_TRAIN_learned_evidence"] is True
                and all(manifest[k] is False for k in ("contains_human_data","human_outcomes_included",
                                                      "contains_vision_weights","human_response_targets_included"))
                and sha256(payload).hexdigest() == job["source_manifest_sha256"]
                and files["evidence_inputs/manifest.json"] == job["evidence_capsule"]["manifest_sha256"]
                and files["constrained_evidence/manifest.json"] == job["constrained_evidence"]["manifest_sha256"],
                "Private immutable source manifest differs")
        require(inv.get(prefix+"source_manifest.json").read_bytes() == payload,"Published source manifest differs")
        published = 0
        for name, expected in files.items():
            member = safe_member(name)
            with archive.open(name) as stream:
                require(file_digest(stream,"sha256").hexdigest() == expected,"Source ZIP bytes changed: "+name)
            if not name.startswith("wheelhouse/"):
                require(sha(inv.get(prefix+name)) == expected,"Published source bytes changed: "+name)
                published += 1
            if name.startswith(EXTRACT_PREFIXES):
                dst = temporary.joinpath(*member.parts)
                dst.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(name) as source, dst.open("xb") as target:
                    shutil.copyfileobj(source,target)
        require(all(files[name] == sha(ROOT/name) for name in CHECK_SOURCES),
                "Local replay implementation differs from the frozen submitted sources")
    return dict(bundle=prep["source_bundle"],manifest_sha256=job["source_manifest_sha256"],
                bundled_files=len(files),published_source_files_rehashed=published)


def terminal_authority(preparation,prep,job,terminal,server_path):
    work = Path(prep["state"]["path"]).resolve().parent
    require(terminal == work/"terminal_deployment_01.json" and server_path == work/"server_submission_validation_01.json",
            "Use the controller's exact terminal records")
    state, server = read(terminal),read(server_path)
    name = job["job"]
    saved = state["jobs"][name]
    proof, = server["jobs"]
    control_path = work/"constrained_connector_controller.json"
    controller = read(control_path)
    source = job["bundle_input"]
    access = saved["preflight"]["datasets"][source["ref"].split("/")[-1]]
    require(state["schema"] == "parallel_vision_deployment_v1" and state["run_id"] == job["run_id"]
            and set(state["jobs"]) == {name} and Path(state["jobs_manifest"]).resolve() == checked(prep["jobs_manifest"])
            and controller["schema"] == "goal37_k4_constrained_connector_controller_v1"
            and controller["preparation"] == bind(preparation) and controller["terminal"] == bind(terminal)
            and controller["official_server_audit"] == bind(server_path)
            and controller["status"] == ("native_artifacts_preserved" if saved["status"] == "COMPLETE" else "technical_failure_preserved")
            and all(a["status"] == "terminal" for a in controller["attempts"])
            and server["schema"] == "official_private_GPU_exact_submission_review_v1" and server["status"] == "verified"
            and server["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"]
            and saved["account"] == job["account"] and saved["profile"] == job["profile"]
            and saved["ref"] == proof["ref"] == job["kernel_slug"]
            and saved["version_number"] == proof["version"] == job["expected_version_number"] == 1
            and proof["is_private"] is True and proof["enable_gpu"] is True
            and proof["requested_machine"] == job["requested_machine_shape"] == "NvidiaTeslaT4"
            and proof["source_fingerprint"] == saved["source_fingerprint"] == prepare_job(job)[2]
            and source["is_private"] is True and source["version"] == 1 and source["sha256"] == job["bundle_sha256"]
            and source["ref"].split("/")[0] == job["account"] and saved["preflight"]["ok"] is True
            and access["is_private"] is True and access["version"] == 1 and access["access"] == "ok"
            and not any(job[k] for k in ("snn_training","recurrent_fitting","human_data_uploaded",
                                        "raw_human_records_included","human_fitting")),
            "Exact authenticated private terminal run differs")
    inv = WindowsArtifactInventory(work/"artifact_inventory"/f"{name}.json",job,saved,work)
    require(inv.value["backup_complete"] is True and inv.value["session_status"] == saved["status"]
            and not inv.value.get("listing_stale") and not inv.unavailable,"Exact published inventory incomplete")
    return work,saved,proof,inv,bind(control_path)




def decode(raw):
    native.validate_counts(raw,4)
    verify_rasters(raw,raw["pool_counts"],4)
    rates = causal_rates(raw["pool_counts"],dt_ms=.1,pool_size=240,window_ms=50.)
    return rates,apply_policy(rates,raw["time_ms"],native.READOUT,window_ms=1000.)


def anchor_proof(inv,folder,raw,chosen,slots,job,source,masked):
    spec = job["protected_anchor"]
    old = arrays(source/spec["raw"]["relative_path"])
    saved = arrays(source/spec["readout"]["relative_path"])
    _,expected = decode(old)
    require(same_arrays(saved,expected),"Archived selected readout does not replay from original spikes")
    keep = slots if masked else list(range(20))
    omitted = sorted(set(range(20))-set(keep))
    require(not masked or keep == spec["retained_slots"] and 0 in keep,"Protected retained slots changed")
    checks = native_equal(dict(old,pool_counts=old["pool_counts"][keep]),dict(raw,pool_counts=raw["pool_counts"][keep]))
    readouts = {n:same_arrays({n:saved[n][keep]},{n:chosen[n][keep]}) for n in saved}
    require(checks["passed"] and all(readouts.values()) and np.array_equal(old["gain_hz"],raw["gain_hz"])
            and np.array_equal(old["input_evidence"][keep],raw["input_evidence"][keep])
            and not np.any(raw["input_evidence"][omitted]),"Actual full/masked protected replay differs")
    expected = dict(status="verified",source_ref=native.REFERENCE_REF,source_version=1,source_batch=2,
        anchor_sha256=native.RAW_SHA,anchor_selected_readout_sha256=native.READOUT_SHA,checks=checks,
        selected_readout_checks=readouts,retained_slots=keep,masked_slots=omitted,raster_slot=0,
        technical_anchor_not_a_scored_new_trial=True)
    require(inv.json(folder+"protected_anchor_verification.json") == expected,"Protected anchor proof differs")
    return expected


def verify_batch(inv,folder,job,batch,cfg,capsule,source):
    metadata = inv.json(folder+"batch.json")
    e,gain,slots,parameters,schedule = native.batch_input(capsule,batch,cfg)
    technical = batch["phase"] in (native.ANCHOR,native.MASKED)
    artifacts = set(BATCH_FILES)-{"batch.json"}
    if not technical:
        artifacts.remove("protected_anchor_verification.json")
    physical = native.physical_parameters().to_dict()
    require(all(metadata[k] == v for k,v in batch.items()) and metadata["valid_slots"] == slots
            and metadata["padded_slots"] == sorted(set(range(20))-set(slots))
            and metadata["native_seed"] == native.SEED and metadata["raster_slot"] == 0
            and metadata["circuit_parameters"] == parameters.to_dict() and metadata["executed_physical_parameters"] == physical
            and metadata["decision_readout_policy"] == native.READOUT
            and metadata["selected_readout_backend"] == "exact_case_locked_policy_v1"
            and metadata["input_window_ms"] == [50.,1050.]
            and metadata["bin_boundaries_ms"] == (np.rint(np.linspace(50.,1050.,31)/.1)*.1).tolist()
            and metadata["model_sha256"] == batch["setting"]["mapping_sha256"]
            and metadata["evidence_case"] == batch["setting"]["evidence_case"]
            and metadata["evidence_capsule_sha256"] == job["evidence_capsule"]["manifest_sha256"]
            and metadata["constrained_evidence_sha256"] == job["constrained_evidence"]["manifest_sha256"]
            and set(metadata["artifacts"]) == artifacts,"Batch metadata, slot identity or physical model differs")
    for name,artifact in metadata["artifacts"].items():
        inv.bound(folder+name,artifact)
    receipt = metadata["runtime_argument_receipt"]
    receipt_path = OUTPUT+str(safe_member(receipt["relative_path"]))
    require(receipt["relative_path"].startswith("argument_receipts/") and sha(inv.get(receipt_path)) == receipt["sha256"],
            "Native device argument receipt differs")
    verify_receipt(inv,receipt_path,[physical]*20,schedule)
    raw = arrays(inv.get(folder+"activity.npz"))
    require(np.array_equal(raw["input_evidence"],e) and np.array_equal(raw["gain_hz"],np.asarray(gain)),
            "Raw sensory input or scale differs from the fixed capsule")
    rates,selected = decode(raw)
    diagnostic = {f"h{h:g}_{k}":v for h in THRESHOLDS
                  for k,v in threshold_readout(rates,raw["time_ms"],threshold_hz=h,stimulus_on_ms=50.).items()}
    require(same_arrays(arrays(inv.get(folder+"selected_readout.npz")),selected)
            and same_arrays(arrays(inv.get(folder+"readout.npz")),diagnostic),
            "Independent selected or diagnostic readout from raw spike counts differs")
    anchor = anchor_proof(inv,folder,raw,selected,slots,job,source,batch["phase"] == native.MASKED) if technical else None
    return slots,selected,schedule,raw,anchor


def protected_endpoints(inputs,job,capsule,fold):
    plan = job["native_plan"]
    require(inputs["protected_endpoints"]["sha256"] == REFERENCE_SHA,"Exact protected endpoint archive differs")
    expected = endpoints(checked(inputs["protected_endpoints"]),set(plan["coverage"]["image_indices"]))
    old_jobs = {j["kernel_slug"]:j for j in read(checked(inputs["protected_jobs"]))["jobs"] if j["tasks"] == ["4class"]}
    specs = {(r["ref"],r["batch"]):r for r in inputs["verified_batches"]}
    require(len(specs) == len(inputs["verified_batches"]) == 36,"Original protected groups differ")
    rows,sources = {},set()
    for batch in plan["batches"][4:]:
        ref,index = batch["protected_ref"],batch["protected_batch"]
        spec = specs[ref,index]
        raw = arrays(checked(spec["raw"]))
        _,decoded = decode(raw)
        old = old_jobs[ref]["native_plan"]["batches"][index]
        require(old_jobs[ref]["native_plan"]["neural_seed"] == native.SEED and old["setting"] == inputs["protected_setting"]
                and batch["protected_version"] == 1 and float(raw["gain_hz"]) == capsule.gain_hz(native.REFERENCE_CASE,native.GAIN),
                "Protected run, seed or input scale differs")
        group_ids = []
        for slot,item in enumerate(batch["items"]):
            if item is None:
                continue
            i = item["index"]
            previous = expected[i]
            original = old["items"][slot]
            group_ids.append(i)
            fields = ("source_id","label","noise_level","split","index","repeat","expected_slot")
            physical = dict(ref=ref,version=1,batch=index,slot=slot,seed=native.SEED)
            latency = decoded["neural_latency_ms"][slot]
            gap = decoded["confidence_rate_gap_hz"][slot]
            require(i not in rows and item["source_id"] in fold["train_ids"]
                    and all(item[k] == original[k] == previous[k] for k in fields)
                    and previous["physical_native_path"] == physical and previous["native_seed"] == native.SEED
                    and previous["slot"] == slot and previous["batch"] == index and previous["setting"] == old["setting"]
                    and previous["threshold_hz"] == native.READOUT["threshold_hz"]
                    and previous["readout_rule"] == native.READOUT["rule"]
                    and previous["readout_dwell_ms"] == native.READOUT["dwell_ms"]
                    and previous["readout_margin_hz"] == native.READOUT["margin_hz"]
                    and previous["readout_gate_fraction"] == native.READOUT["gate_fraction"]
                    and np.array_equal(raw["input_evidence"][slot],capsule.evidence(native.REFERENCE_CASE,item))
                    and previous["choice"] == int(decoded["choice"][slot]) and previous["tie"] == bool(decoded["tie"][slot])
                    and previous["timeout"] == bool(decoded["timeout"][slot])
                    and previous["L_s"] == (float(latency)/1000. if np.isfinite(latency) else None)
                    and previous["gap_hz"] == (float(gap) if np.isfinite(gap) else None),
                    "Protected physical path, raw trajectory or locked endpoint differs")
            rows[i] = previous
            sources.add(item["source_id"])
        require(sorted(group_ids) == spec["images"],"Protected physical group image support differs")
    require(set(rows) == set(expected) and len(rows) == 200 and len(sources) == 40,"All 200 protected R0 paths required")
    return rows




def embedded_job(job):
    # The notebook embeds this dictionary before the host can hash the notebook.
    return {key: value for key, value in job.items() if key != "notebook_sha256"}


def verify_parallel(inv,job,cfg,capsule,source,report):
    plan = job["native_plan"]
    execution = inv.json(OUTPUT+"parallel_execution.json")
    result = inv.json(OUTPUT+"result.json")
    allocation = native.dispatch(plan)
    require(execution["schema"] == native.BACKEND and execution["status"] == result["status"] == "complete"
            and execution["dispatch"] == inv.json(OUTPUT+"parallel_dispatch.json") == allocation
            and inv.json(OUTPUT+"native_plan.json") == plan and result == report["result"]
            and result["schema"] == "human_pilot_native_result_v1" and result["stage"] == native.DATA
            and result["planned_batches"] == 40 and result["native_plan_sha256"] == plan["plan_sha256"]
            and result["evidence_capsule_sha256"] == job["evidence_capsule"]["manifest_sha256"]
            and result["constrained_evidence_sha256"] == job["constrained_evidence"]["manifest_sha256"]
            and result["full_neurons_per_replica"] == 2000 and result["human_rows_used"] is False
            and result["snn_training"] is False and execution["actual_extra_replay_paths_used_as_data"] == 0,
            "Exact native plan and completed two-device execution required")
    workers = execution["workers"]
    canonical = native.merge_worker_results(plan,workers,complete=True)
    require(canonical == result["batches"] and result["trial_count"] == sum(r["n"] for r in canonical),
            "Canonical coverage differs from physical-device records")
    root = (source/job["synaptic_CPU_reference"]["relative_directory"]).resolve()
    require(root.is_relative_to(source),"CPU fixture escaped exact source")
    index,task = load_index(root,4)
    require(sha(root/"index.json") == job["CPU_portable_index_sha256"]
            and index["original_report"]["sha256"] == job["synaptic_CPU_reference"]["manifest_sha256"],
            "Pinned CPU fixture identity differs")
    first = OUTPUT+"parallel_workers/gpu0/"
    _,_,_,serial,serial_proof = verify_batch(inv,first+"replay_serial/",job,plan["batches"][2],cfg,capsule,source)
    serial_interval = inv.json(first+"replay_serial.json")
    devices,checks,intervals,masks,gates = [],{},[],{},[]
    for gpu,worker in enumerate(workers):
        folder = OUTPUT+f"parallel_workers/gpu{gpu}/"
        compiled = inv.json(folder+"compiled.json")
        payload = inv.json(OUTPUT+f"parallel_payload{gpu}.json")
        gate_path = "gpu_validation" if gpu == 0 else f"parallel_workers/gpu{gpu}/gpu_validation"
        require(worker == inv.json(folder+"result.json") and worker["status"] == "complete"
                and worker["config"] == cfg.to_dict() == compiled["config"]
                and compiled["physical_pci"] == worker["physical_pci"] and worker["gate_path"] == gate_path
                and compiled["physical_parameters"] == report["physical_parameters"]
                and payload["gpu"] == gpu and payload["job"] == embedded_job(job),"Compiled circuit or device assignment differs")
        compiler = compiled["compile_check"]
        require(compiler["passed"] is True and compiler["nvcc_cxx17_switches"] == 2 and compiler["cxx11_switches"] == 0,
                "Effective C++17 CUDA compile proof required")
        # This worker records the gate digest in result.json rather than compiled.json.
        gate = cpu_cuda_gate(inv,job,worker,dict(compiled,gate_sha256=worker["gate_sha256"]),(root,index,task,None))
        gates.append(dict(device=gpu,gate_sha256=worker["gate_sha256"],cases=len(gate["cases"])))
        devices.append(worker["physical_pci"])
        interval = inv.json(folder+"replay_parallel.json")
        masked_interval = inv.json(folder+"replay_masked.json")
        require(interval["index"] == serial_interval["index"] == 2 and masked_interval["index"] == 3
                and serial_interval["native_end"] <= interval["native_start"] <= interval["native_end"] <= masked_interval["native_start"],
                "Serial, concurrent and masked actual native replay order differs")
        intervals.append(interval)
        _,_,_,raw,_ = verify_batch(inv,folder+"replay_parallel/",job,plan["batches"][2],cfg,capsule,source)
        replay_equal(serial,raw,4)
        checks[str(gpu)] = native_equal(serial,raw)
        _,_,_,_,masked = verify_batch(inv,folder+"replay_masked/",job,plan["batches"][3],cfg,capsule,source)
        proof_path = inv.get(folder+"replay_masked/protected_anchor_verification.json")
        require(sha(proof_path) == execution["masked_replay_proof_sha256"][str(gpu)],"Device masked replay hash differs")
        masks[str(gpu)] = masked
    require(len(set(devices)) == 2 and all(isinstance(pci,str) and pci for pci in devices),
            "Two distinct physically probed CUDA devices required")
    approval_path = OUTPUT+"parallel_replay_approved.json"
    approval = inv.json(approval_path)
    require(sha(inv.get(approval_path)) == execution["replay_proof_sha256"] and approval["status"] == "verified"
            and approval["checks"] == checks and approval["physical_devices"] == devices and approval["actual_input_batch"] == 2
            and approval["replay_paths_not_counted_as_extra_repetitions"] is True,"Physical two-device replay proof differs")
    for idx,device in ((2,first+"replay_parallel/"),(3,OUTPUT+"parallel_workers/gpu1/replay_masked/")):
        canonical_path = OUTPUT+f"batches/batch_{idx:04d}/"
        for name in BATCH_FILES:
            require(sha(inv.get(canonical_path+name)) == sha(inv.get(device+name)),
                    "Canonical anchor differs from its physical device replay")
    return result,workers,dict(physical_devices=devices,physical_overlap_seconds=concurrent_interval(intervals),
        CPU_CUDA_fixtures=gates,full_anchor=serial_proof,masked_anchors=masks,exact_cross_device_replay=checks)


def verify_completed(inv,job,source,capsule,cfg,inputs,fold):
    report = inv.json(OUTPUT+"report.json")
    actual = {name[len(OUTPUT):] for name in inv.verified if name.startswith(OUTPUT)}-{"report.json"}
    require(report["schema"] == "goal37_K4_constrained_connector_gpu_report_v1" and report["status"] == "complete"
            and report["job"] == embedded_job(job) and report["config"] == cfg.to_dict() and report["worker_exit_code"] == 0
            and report["native_execution"] == native.BACKEND and report["circuit_variant"] == native.CIRCUIT_VARIANT
            and report["physical_parameters"] == native.physical_parameters().to_dict()
            and report["cpu_fallback"] is False and report["gpu_preflight"]["status"] == "passed"
            and len(report["gpu_preflight"]["gpu"].strip().splitlines()) >= 2
            and report["human_TRAIN_connector"] is True and report["human_data_uploaded"] is False
            and set(report["artifacts"]) == actual,"Worker report, physical model or complete artifacts differ")
    for name,spec in report["artifacts"].items():
        inv.bound(OUTPUT+str(safe_member(name)),spec)
    result,workers,parallel = verify_parallel(inv,job,cfg,capsule,source,report)
    plan = job["native_plan"]
    comparator = protected_endpoints(inputs,job,capsule,fold)
    rows,nominal = {},{}
    for entry in result["batches"]:
        i = entry["index"]
        batch = plan["batches"][i]
        folder = OUTPUT+f"batches/batch_{i:04d}/"
        slots,decoded,schedule,_,_ = verify_batch(inv,folder,job,batch,cfg,capsule,source)
        if i == 0:
            nominal["background_crossings"] = int(np.count_nonzero(~decoded["timeout"]))
        elif i == 1:
            nominal["preferred"] = preferred_response(batch["items"],decoded["choice"],4)
        elif batch["phase"] == native.DATA:
            for row in endpoint_rows(job,"4class",batch,slots,decoded,native.SEED):
                old = comparator[row["index"]]
                require(row["index"] not in rows and row["slot"] == old["slot"]
                        and row["native_seed"] == old["native_seed"] and row["repeat"] == old["repeat"] == 0,
                        "Candidate and protected physical path pairing differs")
                row["input_mean_hz"] = np.mean(schedule[500:10500,row["slot"]],axis=0).tolist()
                row["paired_baseline_native_path"] = old["physical_native_path"]
                rows[row["index"]] = row
    eligible = nominal["background_crossings"] <= 1 and nominal["preferred"]["eligible"]
    require(inv.json(OUTPUT+"parallel_workers/gpu0/nominal_gate.json") == {"background_crossings":nominal["background_crossings"]}
            and inv.json(OUTPUT+"parallel_workers/gpu1/nominal_gate.json") == {"preferred":nominal["preferred"]}
            and all(w["nominal_controls"] == nominal and w["scientific_nominal_ineligible"] == (not eligible) for w in workers)
            and result["scientific_nominal_ineligible"] == (not eligible)
            and result["actual_native_image_paths"] == len(rows) == (200 if eligible else 0)
            and (not eligible or set(rows) == set(comparator))
            and report["scientific_status"] == ("native_paths_complete" if eligible else "native_control_infeasible"),
            "Nominal control or actual native coverage differs")
    return dict(scientific_status=report["scientific_status"],parallel=parallel,nominal_controls=nominal,
                readout_eligible=eligible,native_data_paths=len(rows),scoreable_native_paths=len(rows),
                pilot_scope_images=200,paired_baseline_paths=len(rows),native_repeats_per_image=int(eligible),
                final_R10_confirmation=False,image_indices=sorted(comparator),protected_endpoints=inputs["protected_endpoints"],
                native_worker_wall_seconds=report["wall_seconds"]),rows,comparator




def collect(preparation,digest,terminal,server,output):
    cpu,wall = time.process_time(),time.monotonic()
    preparation,terminal,server,output = (Path(p).resolve() for p in (preparation,terminal,server,output))
    prep,job,inputs,context,_,fold = scope(preparation,digest)
    work,saved,proof,inv,controller = terminal_authority(preparation,prep,job,terminal,server)
    require(output.is_relative_to(work) and output.parent.is_dir() and not output.exists(),
            "Use a fresh collection directory inside the exact run")
    checkpoint = frozen_checkpoint(inv,job,work)
    refit = read(checked(inputs["refit"]))
    for key in ("protected_lock","protected_jobs","independent_refit_review"):
        checked(inputs[key])
    checked(context["model"])
    common = dict(schema=BANK_SCHEMA,preparation=bind(preparation),terminal_state=bind(terminal),
        official_submission=bind(server),controller=controller,collector=bind(__file__),jobs_manifest=prep["jobs_manifest"],
        input_review=prep["input_review"],refit=inputs["refit"],protocol=inputs["protocol"],prior_costs=prep["prior_costs"],
        frozen_checkpoint=checkpoint,frozen_case_identity=refit["fixed_case_identity"],
        visual_mapping_sha256=native.REFERENCE_MAPPING,qualified_context="source_0",
        inventory=bind(inv.path),published_files_rehashed=len(inv.verified),held_human_outcomes_read=False,
        raw_human_rows_opened=False,new_human_fits=0,human_fit_accepted=False,goal_complete=False)
    if saved["status"] != "COMPLETE":
        result = dict(common,status="verified_terminal_technical_failure",technical_status=saved["status"],
                      native_data_paths=None,scoreable_native_paths=0)
    else:
        runtime = verify_pinned_worker(job,proof,inv)
        with TemporaryDirectory(prefix="verify_source_",dir=work) as tmp:
            source = Path(tmp).resolve()
            source_proof = verify_source(prep,job,source,inv)
            cfg = WangConfig(4,batch_size=20,seed=native.SEED,stim_on_ms=50.,stim_off_ms=1050.)
            native.preflight_job(job,source)
            capsule = native.load_capsule(job,source)
            require(capsule.manifest["identity"] == refit["fixed_case_identity"]
                    and capsule.manifest["frozen_visual_q95"] == refit["frozen_q95"]
                    and capsule.manifest["mapping_sha256"] == context["model"]["sha256"],
                    "Frozen SNN/RFF basis or trained connector identity differs")
            body,rows,comparator = verify_completed(inv,job,source,capsule,cfg,inputs,fold)
        result = dict(common,status="verified",pinned_runtime=runtime,source_proof=source_proof,**body)
    with state_lock(output.with_suffix(".lock")):
        require(not output.exists(),"Preserve previous native collection")
        output.mkdir()
        if result.get("readout_eligible"):
            result["candidate_endpoint"] = write_rows(output/"candidate_endpoints.jsonl",[rows[i] for i in sorted(rows)])
            result["protected_endpoint"] = write_rows(output/"protected_R0_endpoints.jsonl",[comparator[i] for i in sorted(comparator)])
        result.update(actual_process_seconds=time.process_time()-cpu,actual_wall_seconds=time.monotonic()-wall)
        path = output/"comparison.json"
        write_json(path,result)
    return bind(path)


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ("preparation","terminal","server","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--preparation-sha256",required=True)
    args = cli.parse_args()
    print(json.dumps(collect(args.preparation,args.preparation_sha256,args.terminal,args.server,args.output)))


if __name__ == "__main__":
    main()

