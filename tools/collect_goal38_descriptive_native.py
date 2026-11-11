"""Collect one Goal38 full-corpus exact paired native R0 job."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np

from behavioral.pilot.common import THRESHOLDS
from behavioral.research import descriptive_native_contract as contract
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.case_parallel_gpu import validate_counts
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.dual_gpu import native_equal
from decision.config import WangConfig
from decision.protected_kinetic_validation import load_index
from decision.readout import causal_rates, threshold_readout
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_goal37_k4_constrained_native import BATCH_FILES, embedded_job, safe_member
from tools.collect_goal37_temporal_contrast import OUTPUT, arrays, cpu_cuda_gate, endpoint_rows, same_arrays
from tools.goal38_native_worker_source import MODULE, render
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt
from tools.score_goal38_descriptive_native import BANK_SCHEMA, checked, endpoints, require
from tools.verify_paired_parallel_native import concurrent_interval, replay_equal
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


ROOT = Path(__file__).resolve().parents[1]
REPLAY_FILES = ("behavioral/research/descriptive_native_contract.py","bridge/descriptive_native_capsule.py",
    "behavioral/research/case_parallel_gpu.py","behavioral/research/case_locked_readout.py",
    "behavioral/research/dual_gpu.py","bridge/schedule.py","decision/protected_kinetic_validation.py",
    "decision/readout.py","decision/synaptic_precision.py","decision/standalone_argument_readback.py")
EXTRACT = ("descriptive_evidence/","validation_evidence/protected_kinetics/","protected_descriptive_anchor/")


def setup(preparation,digest):
    require(sha(preparation) == digest,"Exact packaged native preparation required")
    prep = read(preparation)
    task = prep["task"]
    job, = read(checked(prep["jobs_manifest"]))["jobs"]
    inputs = read(checked(prep["input_preparation"]))
    selected = inputs["tasks"][task]
    input_review = read(checked(prep["input_review"]))
    plan = read(checked(prep["native_plan"]))
    require(prep["schema"] == "goal38_descriptive_native_preparation_v1" and prep["status"] == "prepared_not_submitted"
            and inputs["schema"] == "goal38_descriptive_native_inputs_v1" and inputs["status"] == "inputs_verified_not_submitted"
            and prep["input_review"] == selected["input_review"] and prep["native_plan"] == selected["plan"]
            and input_review["plan"] == selected["plan"] and input_review["status"] == "verified_offline"
            and input_review["task"] == task and job["tasks"] == [task] and job["native_plan"] == plan
            and prep["source_bundle"] == dict(path=job["bundle_path"],sha256=job["bundle_sha256"])
            and job["descriptive_evidence"]["manifest_sha256"] == selected["manifest"]["sha256"]
            and job["native_execution"] == contract.BACKEND
            and selected["paths"] == prep["native_paths_planned"] == job["new_native_image_paths"] == contract.PROTECTED[task]["images"],
            "Exact Goal38 offline scope or package changed")
    require(inputs["held_pipeline_changed"] is False and job["full_corpus_descriptive_scope"] is True,
            "Original held procedure is separate from this descriptive pilot")
    for ref in (inputs["independent_fit_review"],prep["notebook"],*prep["prior_costs"]):
        checked(ref)
    contract.dispatch(plan)
    return prep,job,task,selected,input_review


def terminal_auth(preparation,prep,job,terminal,server):
    work = Path(prep["state"]["path"]).resolve().parent
    require(terminal == work/"terminal_deployment_01.json" and server == work/"server_submission_validation_01.json",
            "Exact controller terminal files required")
    state = read(terminal)
    proof_doc = read(server)
    proof, = proof_doc["jobs"]
    ctrl = work/"descriptive_native_controller.json"
    controller = read(ctrl)
    saved = state["jobs"][job["job"]]
    source = job["bundle_input"]
    access = saved["preflight"]["datasets"][source["ref"].split("/")[-1]]
    expected_status = "native_artifacts_preserved" if saved["status"] == "COMPLETE" else "technical_failure_preserved"
    require(state["run_id"] == job["run_id"] and set(state["jobs"]) == {job["job"]}
            and Path(state["jobs_manifest"]).resolve() == checked(prep["jobs_manifest"])
            and controller["schema"] == "goal38_descriptive_native_controller_v1" and controller["status"] == expected_status
            and controller["preparation"] == bind(preparation) and controller["terminal"] == bind(terminal)
            and controller["official_server_audit"] == bind(server) and all(a["status"] == "terminal" for a in controller["attempts"])
            and proof_doc["schema"] == "official_private_GPU_exact_submission_review_v1" and proof_doc["status"] == "verified"
            and proof_doc["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"]
            and proof["ref"] == saved["ref"] == job["kernel_slug"] and proof["version"] == saved["version_number"] == 1
            and proof["is_private"] is True and proof["enable_gpu"] is True and proof["requested_machine"] == "NvidiaTeslaT4"
            and proof["source_fingerprint"] == saved["source_fingerprint"] == prepare_job(job)[2]
            and saved["preflight"]["ok"] is True and access["is_private"] is True and access["access"] == "ok"
            and source["is_private"] is True and source["version"] == access["version"] == 1
            and source["sha256"] == job["bundle_sha256"] and source["ref"].split("/")[0] == job["account"]
            and not any(job[key] for key in ("raw_human_records_included","human_data_uploaded","human_fitting",
                                            "snn_training","recurrent_fitting")),
            "Authenticated terminal job differs")
    inv = WindowsArtifactInventory(work/"artifact_inventory"/f"{job['job']}.json",job,saved,work)
    require(inv.value["backup_complete"] is True and inv.value["session_status"] == saved["status"]
            and not inv.unavailable and not inv.value.get("listing_stale"),"Complete exact-version preservation required")
    return work,saved,proof,inv,bind(ctrl)




def source_and_checkpoint(prep,job,task,input_spec,inv,work,temp):
    weights = inv.value["input_weights"]
    require(weights["backup_complete"] is True and weights["role"] == "frozen_input"
            and weights["generated"] is False and weights["checkpoint_sha256"] == job["expected_checkpoint_sha256"]
            and len(weights["files"]) == 1,"Preserved frozen weights required")
    item, = weights["files"]
    checkpoint = Path(item["local_path"]).resolve()
    require(checkpoint.is_relative_to(work/"input_weights") and item["task"] == task and item["role"] == "frozen_input"
            and item["generated"] is False and item["backup_status"] == "verified"
            and item["sha256"] == weights["checkpoint_sha256"][task] == contract.PROTECTED[task]["checkpoint"]
            and checkpoint.stat().st_size == item["size_bytes"] and sha(checkpoint) == item["sha256"],
            "Frozen checkpoint bytes or ownership differ")
    if temp is None:
        return bind(checkpoint),None
    prefix = "wang_code/"+job["bundle_sha256"][:16]+"/"
    with ZipFile(checked(prep["source_bundle"])) as archive:
        raw = archive.read("source_manifest.json")
        manifest = json.loads(raw)
        members = manifest["files"]
        names = archive.namelist()
        require(len(names) == len(set(names)) and set(names) == set(members)|{"source_manifest.json"}
                and manifest["schema"] == "goal38_descriptive_native_source_v1" and manifest["task"] == task
                and manifest["full_corpus_descriptive_scope"] is True
                and manifest["input_review"] == prep["input_review"]["sha256"]
                and all(manifest[key] is False for key in ("contains_human_data","human_outcomes_included",
                    "contains_vision_weights","human_response_targets_included"))
                and members["descriptive_evidence/manifest.json"] == input_spec["manifest"]["sha256"]
                and members["descriptive_evidence/evidence.npz"] == input_spec["evidence"]["sha256"]
                and sha256(raw).hexdigest() == job["source_manifest_sha256"]
                and inv.get(prefix+"source_manifest.json").read_bytes() == raw,"Immutable private bundle differs")
        for name,digest in members.items():
            member = safe_member(name)
            with archive.open(name) as stream:
                require(file_digest(stream,"sha256").hexdigest() == digest,"Invalid source ZIP member "+name)
            if not name.startswith("wheelhouse/"):
                require(sha(inv.get(prefix+name)) == digest,"Published source member differs "+name)
            if name.startswith(EXTRACT):
                dest = temp.joinpath(*member.parts)
                dest.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(name) as source,dest.open("xb") as target:
                    shutil.copyfileobj(source,target)
        require(all(sha(ROOT/name) == members[name] for name in REPLAY_FILES)
                and sha256(render()).hexdigest() == members[MODULE],"Replayed and submitted numerical source differ")
    return bind(checkpoint),dict(published_source_files_rehashed=sum(not n.startswith("wheelhouse/") for n in members),
        bundle=prep["source_bundle"],manifest_sha256=job["source_manifest_sha256"],generated_worker_sha256=members[MODULE])


def decode(raw,k,readout):
    validate_counts(raw,k)
    verify_rasters(raw,raw["pool_counts"],k)
    rates = causal_rates(raw["pool_counts"],dt_ms=.1,pool_size=240,window_ms=50.)
    return rates,apply_policy(rates,raw["time_ms"],readout,window_ms=1000.)


def verify_batch(inv,folder,job,batch,cfg,capsule,source):
    meta = inv.json(folder+"batch.json")
    e,gain,slots,parameters,schedule = contract.batch_input(capsule,batch,cfg,job,source)
    anchor = batch["phase"] in (contract.ANCHOR,contract.MASKED)
    artifacts = set(BATCH_FILES)-{"batch.json"}
    if not anchor:
        artifacts.remove("protected_anchor_verification.json")
    physical = contract.physical_parameters(job["native_plan"]).to_dict()
    digest = job["descriptive_evidence"]["manifest_sha256"]
    require(all(meta[k] == v for k,v in batch.items()) and meta["valid_slots"] == slots
            and meta["padded_slots"] == sorted(set(range(20))-set(slots))
            and meta["native_seed"] == contract.SEED and meta["raster_slot"] == 0
            and meta["circuit_parameters"] == parameters.to_dict() and meta["executed_physical_parameters"] == physical
            and meta["decision_readout_policy"] == job["decision_readout"]
            and meta["selected_readout_backend"] == "exact_case_locked_policy_v1"
            and meta["input_window_ms"] == [50.,1050.]
            and meta["bin_boundaries_ms"] == (np.rint(np.linspace(50.,1050.,31)/.1)*.1).tolist()
            and meta["model_sha256"] == batch["setting"]["mapping_sha256"] and meta["evidence_case"] == batch["setting"]["evidence_case"]
            and meta["evidence_capsule_sha256"] == meta["descriptive_evidence_sha256"] == digest
            and set(meta["artifacts"]) == artifacts,"Batch physical schedule, slots, or provenance differs")
    for name,spec in meta["artifacts"].items():
        inv.bound(folder+name,spec)
    receipt = meta["runtime_argument_receipt"]
    receipt_path = OUTPUT+str(safe_member(receipt["relative_path"]))
    require(receipt["relative_path"].startswith("argument_receipts/") and sha(inv.get(receipt_path)) == receipt["sha256"],
            "Actual device argument transport differs")
    verify_receipt(inv,receipt_path,[physical]*20,schedule)
    raw = arrays(inv.get(folder+"activity.npz"))
    require(np.array_equal(raw["input_evidence"],e) and np.array_equal(raw["gain_hz"],np.asarray(gain)),
            "Actual saved sensory evidence or scale differs")
    rates,selected = decode(raw,cfg.n_choices,job["decision_readout"])
    diag = {f"h{h:g}_{key}":v for h in THRESHOLDS
            for key,v in threshold_readout(rates,raw["time_ms"],threshold_hz=h,stimulus_on_ms=50.).items()}
    require(same_arrays(arrays(inv.get(folder+"selected_readout.npz")),selected)
            and same_arrays(arrays(inv.get(folder+"readout.npz")),diag),
            "Locked or diagnostic readout does not reproduce from full raw counts")
    proof = None
    if anchor:
        proof = contract.verify_anchor(raw,selected,job,source,slots if batch["phase"] == contract.MASKED else None)
        require(inv.json(folder+"protected_anchor_verification.json") == proof,"Protected readout replay differs")
    return slots,selected,schedule,raw,proof




def parallel(inv,job,cfg,capsule,source,report):
    plan = job["native_plan"]
    allocation = contract.dispatch(plan)
    execution = inv.json(OUTPUT+"parallel_execution.json")
    result = inv.json(OUTPUT+"result.json")
    require(execution["schema"] == contract.BACKEND and execution["status"] == result["status"] == "complete"
            and execution["dispatch"] == inv.json(OUTPUT+"parallel_dispatch.json") == allocation
            and inv.json(OUTPUT+"native_plan.json") == plan and result == report["result"]
            and result["schema"] == "human_pilot_native_result_v1" and result["stage"] == contract.DATA
            and result["planned_batches"] == len(plan["batches"]) and result["native_plan_sha256"] == plan["plan_sha256"]
            and result["descriptive_evidence_sha256"] == job["descriptive_evidence"]["manifest_sha256"]
            and result["full_neurons_per_replica"] == 2000 and result["human_rows_used"] is False
            and result["snn_training"] is False and execution["actual_extra_replay_paths_used_as_data"] == 0,
            "Completed exact native plan and two-device execution required")
    workers = execution["workers"]
    require(len(workers) == 2,"Two physical CUDA workers required")
    rows = {}
    for gpu,worker in enumerate(workers):
        allowed = allocation["batches_by_gpu"][str(gpu)]
        require(worker["gpu"] == gpu and worker["status"] == "complete"
                and worker["assigned_batches"] == allowed,"Actual physical dispatch changed")
        for row in worker["batches"]:
            i = row["index"]
            batch = plan["batches"][i]
            require(i in allowed and i not in rows and row["phase"] == batch["phase"]
                    and row["candidate"] == batch["setting"]["id"]
                    and row["n"] == sum(item is not None for item in batch["items"]),
                    "Duplicate or mismatched canonical batch")
            rows[i] = dict(row,gpu=gpu)
    expected = 4 if result["scientific_nominal_ineligible"] else len(plan["batches"])
    require(set(rows) == set(range(expected)) and [rows[i] for i in range(expected)] == result["batches"]
            and result["trial_count"] == sum(r["n"] for r in rows.values()),"Canonical trial coverage differs")
    root = (source/job["synaptic_CPU_reference"]["relative_directory"]).resolve()
    require(root.is_relative_to(source),"Original CPU fixture escaped source")
    index,task = load_index(root,cfg.n_choices)
    require(sha(root/"index.json") == job["CPU_portable_index_sha256"]
            and index["original_report"]["sha256"] == job["synaptic_CPU_reference"]["manifest_sha256"],
            "Pinned CPU fixture differs")
    first = OUTPUT+"parallel_workers/gpu0/"
    _,_,_,serial,serial_proof = verify_batch(inv,first+"replay_serial/",job,plan["batches"][2],cfg,capsule,source)
    serial_time = inv.json(first+"replay_serial.json")
    devices,checks,intervals,masks,gates = [],{},[],{},[]
    for gpu,worker in enumerate(workers):
        folder = OUTPUT+f"parallel_workers/gpu{gpu}/"
        compiled = inv.json(folder+"compiled.json")
        payload = inv.json(OUTPUT+f"parallel_payload{gpu}.json")
        gate_path = "gpu_validation" if gpu == 0 else f"parallel_workers/gpu{gpu}/gpu_validation"
        require(worker == inv.json(folder+"result.json") and worker["config"] == cfg.to_dict() == compiled["config"]
                and compiled["physical_pci"] == worker["physical_pci"] and worker["gate_path"] == gate_path
                and compiled["physical_parameters"] == report["physical_parameters"]
                and payload["gpu"] == gpu and payload["job"] == embedded_job(job),"Compiled circuit or device identity differs")
        compiler = compiled["compile_check"]
        require(compiler["passed"] is True and compiler["nvcc_cxx17_switches"] == 2 and compiler["cxx11_switches"] == 0,
                "Effective CUDA C++17 compile proof required")
        gate = cpu_cuda_gate(inv,job,worker,dict(compiled,gate_sha256=worker["gate_sha256"]),(root,index,task,None))
        gates.append(dict(device=gpu,gate_sha256=worker["gate_sha256"],cases=len(gate["cases"])))
        devices.append(worker["physical_pci"])
        interval = inv.json(folder+"replay_parallel.json")
        masked_interval = inv.json(folder+"replay_masked.json")
        require(interval["index"] == serial_time["index"] == 2 and masked_interval["index"] == 3
                and serial_time["native_end"] <= interval["native_start"] <= interval["native_end"] <= masked_interval["native_start"],
                "Serial, concurrent and masked actual execution order differs")
        intervals.append(interval)
        _,_,_,raw,_ = verify_batch(inv,folder+"replay_parallel/",job,plan["batches"][2],cfg,capsule,source)
        replay_equal(serial,raw,cfg.n_choices)
        checks[str(gpu)] = native_equal(serial,raw)
        _,_,_,_,masked = verify_batch(inv,folder+"replay_masked/",job,plan["batches"][3],cfg,capsule,source)
        proof_path = inv.get(folder+"replay_masked/protected_anchor_verification.json")
        require(sha(proof_path) == execution["masked_replay_proof_sha256"][str(gpu)],"Physical masked replay proof differs")
        masks[str(gpu)] = masked
    require(len(set(devices)) == 2 and all(isinstance(pci,str) and pci for pci in devices),
            "Distinct physically probed CUDA devices required")
    approval_path = OUTPUT+"parallel_replay_approved.json"
    approval = inv.json(approval_path)
    require(sha(inv.get(approval_path)) == execution["replay_proof_sha256"] and approval["status"] == "verified"
            and approval["checks"] == checks and approval["physical_devices"] == devices and approval["actual_input_batch"] == 2
            and approval["replay_paths_not_counted_as_extra_repetitions"] is True,"Actual two-device replay proof differs")
    for i,device in ((2,first+"replay_parallel/"),(3,OUTPUT+"parallel_workers/gpu1/replay_masked/")):
        canonical = OUTPUT+f"batches/batch_{i:04d}/"
        require(all(sha(inv.get(canonical+n)) == sha(inv.get(device+n)) for n in BATCH_FILES),
                "Canonical anchor differs from its physical device replay")
    return result,workers,dict(physical_devices=devices,physical_overlap_seconds=concurrent_interval(intervals),
        CPU_CUDA_fixtures=gates,full_anchor=serial_proof,masked_anchors=masks,exact_cross_device_replay=checks)


def verify_protected(job,task,review,capsule):
    plan = job["native_plan"]
    count = plan["coverage"]["native_data_paths"]
    policy = job["decision_readout"]
    expected = endpoints(review["endpoints"],task,set(range(count)))
    jobs = {j["kernel_slug"]:j for j in read(checked(review["jobs"]))["jobs"] if j["tasks"] == [task]}
    specs = {(r["protected_ref"],r["protected_batch"]):r for r in review["actual_old_raw_groups"]}
    require(len(specs) == len(review["actual_old_raw_groups"]) == contract.PROTECTED[task]["groups"],
            "Original protected groups differ")
    paired = {}
    for batch in plan["batches"][4:]:
        ref,index = batch["protected_ref"],batch["protected_batch"]
        group = specs[ref,index]
        raw = arrays(checked(group["activity"]))
        _,decoded = decode(raw,job["n_choices"],policy)
        archive = jobs[ref]["native_plan"]
        old = archive["batches"][index]
        require(archive["neural_seed"] == contract.SEED and group["protected_version"] == batch["protected_version"] == 1
                and float(raw["gain_hz"]) == capsule.gain_hz(contract.REFERENCE_CASE,old["setting"]["gain"]),
                "Protected physical seed, scale, or version differs")
        seen = []
        for slot,item in enumerate(batch["items"]):
            i = item["index"]
            row,source = expected[i],old["items"][slot]
            physical = dict(ref=ref,version=1,batch=index,slot=slot,seed=contract.SEED)
            latency,gap = decoded["neural_latency_ms"][slot],decoded["confidence_rate_gap_hz"][slot]
            fields = ("index","source_id","label","noise_level","split","repeat","expected_slot")
            evidence = capsule.evidence(contract.REFERENCE_CASE,item)
            contrast = old["setting"]["contrast"]
            if contrast != 1.:
                evidence = contrast*evidence+(1.-contrast)*evidence.mean(axis=-1,keepdims=True)
            require(i not in paired and all(row[k] == source[k] == item[k] for k in fields)
                    and row["setting"] == old["setting"] and row["physical_native_path"] == physical
                    and row["slot"] == slot and row["batch"] == index and row["native_seed"] == contract.SEED
                    and np.array_equal(raw["input_evidence"][slot],evidence)
                    and row["choice"] == int(decoded["choice"][slot]) and row["tie"] == bool(decoded["tie"][slot])
                    and row["timeout"] == bool(decoded["timeout"][slot])
                    and row["L_s"] == (float(latency)/1000. if np.isfinite(latency) else None)
                    and row["gap_hz"] == (float(gap) if np.isfinite(gap) else None),
                    "Protected physical R0 data or locked readout differs")
            paired[i] = row
            seen.append(i)
        require(sorted(seen) == group["indices"],"Protected group support differs")
    require(set(paired) == set(expected) and len(paired) == count,"Exact full protected R0 coverage required")
    return paired




def collect_completed(inv,job,task,prep,source,capsule,review):
    cfg = WangConfig(job["n_choices"],batch_size=20,seed=contract.SEED,stim_on_ms=50.,stim_off_ms=1050.)
    report = inv.json(OUTPUT+"report.json")
    published = {name[len(OUTPUT):] for name in inv.verified if name.startswith(OUTPUT)}-{"report.json"}
    require(report["schema"] == "goal38_descriptive_native_gpu_report_v1" and report["status"] == "complete"
            and report["job"] == embedded_job(job) and report["config"] == cfg.to_dict() and report["worker_exit_code"] == 0
            and report["native_execution"] == contract.BACKEND and report["circuit_variant"] == contract.CIRCUIT_VARIANT
            and report["physical_parameters"] == contract.physical_parameters(job["native_plan"]).to_dict()
            and report["cpu_fallback"] is False and report["gpu_preflight"]["status"] == "passed"
            and len(report["gpu_preflight"]["gpu"].strip().splitlines()) >= 2
            and report["full_corpus_descriptive_connector"] is True and report["human_data_uploaded"] is False
            and set(report["artifacts"]) == published,"Complete physical worker or published archive differs")
    for name,ref in report["artifacts"].items():
        inv.bound(OUTPUT+str(safe_member(name)),ref)
    data,workers,parallel_proof = parallel(inv,job,cfg,capsule,source,report)
    protected = verify_protected(job,task,review,capsule)
    choices,nominal = {},{}
    plan = job["native_plan"]
    for entry in data["batches"]:
        i = entry["index"]
        batch = plan["batches"][i]
        folder = OUTPUT+f"batches/batch_{i:04d}/"
        slots,decoded,schedule,_,_ = verify_batch(inv,folder,job,batch,cfg,capsule,source)
        if i == 0:
            nominal["background_crossings"] = int(np.count_nonzero(~decoded["timeout"]))
        elif i == 1:
            nominal["preferred"] = preferred_response(batch["items"],decoded["choice"],cfg.n_choices)
        elif batch["phase"] == contract.DATA:
            for row in endpoint_rows(job,task,batch,slots,decoded,contract.SEED):
                old = protected[row["index"]]
                require(row["index"] not in choices and row["slot"] == old["slot"]
                        and row["native_seed"] == old["native_seed"] and row["repeat"] == old["repeat"] == 0,
                        "Candidate and protected physical slots or streams differ")
                row["input_mean_hz"] = np.mean(schedule[500:10500,row["slot"]],axis=0).tolist()
                row["paired_baseline_native_path"] = old["physical_native_path"]
                choices[row["index"]] = row
    eligible = nominal["background_crossings"] <= 1 and nominal["preferred"]["eligible"]
    require(inv.json(OUTPUT+"parallel_workers/gpu0/nominal_gate.json") == {"background_crossings":nominal["background_crossings"]}
            and inv.json(OUTPUT+"parallel_workers/gpu1/nominal_gate.json") == {"preferred":nominal["preferred"]}
            and all(w["nominal_controls"] == nominal and w["scientific_nominal_ineligible"] == (not eligible) for w in workers)
            and data["scientific_nominal_ineligible"] == (not eligible)
            and data["actual_native_image_paths"] == len(choices) == (prep["native_paths_planned"] if eligible else 0)
            and (not eligible or set(choices) == set(protected))
            and report["scientific_status"] == ("native_paths_complete" if eligible else "native_control_infeasible"),
            "Nominal gate or full coverage differs")
    return dict(scientific_status=report["scientific_status"],parallel=parallel_proof,nominal_controls=nominal,
        readout_eligible=eligible,native_data_paths=len(choices),paired_baseline_paths=len(choices),
        native_repetitions_per_image=int(eligible),final_R10_confirmation=False,
        worker_wall_seconds=report["wall_seconds"],image_indices=sorted(protected)),choices,protected


def write_rows(path,rows):
    with path.open("x",encoding="utf-8") as stream:
        for i in sorted(rows):
            stream.write(json.dumps(rows[i],separators=(",",":"),allow_nan=False)+"\n")
    return bind(path)


def collect(preparation,digest,terminal,server,output):
    cpu,wall = time.process_time(),time.monotonic()
    preparation,terminal,server,output = (Path(p).resolve() for p in (preparation,terminal,server,output))
    prep,job,task,input_spec,review = setup(preparation,digest)
    work,saved,proof,inv,controller = terminal_auth(preparation,prep,job,terminal,server)
    require(output.is_relative_to(work) and output.parent.is_dir() and not output.exists(),
            "Use a fresh output under the exact native run")
    common = dict(schema=BANK_SCHEMA,task=task,preparation=bind(preparation),controller=controller,
        terminal_state=bind(terminal),official_submission=bind(server),collector=bind(__file__),
        jobs_manifest=prep["jobs_manifest"],input_preparation=prep["input_preparation"],input_review=prep["input_review"],
        plan=prep["native_plan"],prior_costs=prep["prior_costs"],inventory=bind(inv.path),
        published_files_rehashed=len(inv.verified),published_bytes=sum(v["downloaded_bytes"] for v in inv.files.values()),
        original_held_pipeline_changed=False,held_generalization_established=False,new_human_fits=0,human_fit_accepted=False)
    if saved["status"] != "COMPLETE":
        checkpoint,_ = source_and_checkpoint(prep,job,task,input_spec,inv,work,None)
        result = dict(common,status="verified_terminal_technical_failure",terminal_status=saved["status"],
                      frozen_checkpoint=checkpoint,native_data_paths=None,paired_baseline_paths=0)
    else:
        runtime = verify_pinned_worker(job,proof,inv)
        with TemporaryDirectory(prefix="verify_source_",dir=work) as tmp:
            source = Path(tmp).resolve()
            checkpoint,source_proof = source_and_checkpoint(prep,job,task,input_spec,inv,work,source)
            contract.preflight_job(job,source)
            capsule = contract.load_capsule(job,source)
            body,rows,protected = collect_completed(inv,job,task,prep,source,capsule,review)
        result = dict(common,status="verified",frozen_checkpoint=checkpoint,source_proof=source_proof,pinned_runtime=runtime,**body)
    with state_lock(output.with_suffix(".lock")):
        require(not output.exists(),"Preserve earlier collection")
        output.mkdir()
        if result.get("readout_eligible"):
            result["candidate_endpoint"] = write_rows(output/"candidate_endpoints.jsonl",rows)
            result["protected_endpoint"] = write_rows(output/"protected_R0_endpoints.jsonl",protected)
        result.update(actual_process_seconds=time.process_time()-cpu,actual_wall_seconds=time.monotonic()-wall)
        path = output/"comparison.json"
        write_json(path,result)
    return bind(path)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("preparation","terminal","server","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--preparation-sha256",required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.preparation,args.preparation_sha256,args.terminal,args.server,args.output)))


if __name__ == "__main__":
    main()

