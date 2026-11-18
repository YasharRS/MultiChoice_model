"""Measure one locked final circuit on full paired zero-sensory DATA R10."""
from __future__ import annotations

from pathlib import Path
import time

from behavioral.pilot.common import read,sha,write
from tools.filtered_wang_native import require,validate_gain_spec
from tools.zero_sensory_wang_native import BINDING_SCHEMA,identity_extra,validate_request,ROLE,EVIDENCE_IDENTITY
from tools.final_wang_kaggle_gpu import native_geometry,protocol_for_job
from tools.staged_wang_native_runner import StagedNativeRunner
from tools.adaptive_filtered_wang_hosted_entry import emit_progress


def run(code,output,*,deadline,package_sha256):
    code,output=Path(code),Path(output)
    job=read(code/"base_job.json");request=read(code/"accuracy_dt_native_request.json");binding=read(code/"adaptive_execution_binding.json")
    task,=job["tasks"]
    geometry=native_geometry(job,task);protocol=protocol_for_job(job,geometry)
    repeats=validate_request(request,binding["finalist_profile"])
    require(binding["schema"]==BINDING_SCHEMA and binding["task"]==request["task"]==task and binding["version_number"]==1
            and binding["native_request_sha256"]==sha(code/"accuracy_dt_native_request.json")
            and sha(code/"paired_plan.json")==request["paired_plan_sha256"] and protocol["threshold_hz"]==25.
            and geometry["geometry_sha256"]==request["geometry_sha256"] and protocol["protocol_sha256"]==request["protocol_sha256"],
            "Exact full-native zero-DATA input/clock binding required")
    require(not (code/"import_native_cache.json").exists() and binding["cache_manifest_sha256"] is None and binding["cached_data_batches"]==0,
            "This prospective zero-DATA executor admits fresh DATA only; image/technical cache is ineligible")
    identity=dict(schema="filtered_wang_native_identity_v1",task=task,package_sha256=package_sha256,
        request_sha256=sha(code/"accuracy_dt_native_request.json"),phase="all",full_images=540 if task=="3class" else 720,**identity_extra(request,binding))
    output.mkdir(parents=True,exist_ok=True)
    if (output/"source_identity.json").exists():
        require(read(output/"source_identity.json")==identity,"Zero-DATA output belongs to another final identity")
    else:write(output/"source_identity.json",identity)
    write(output/"progress.json",dict(status="fresh_technical_gates",phase="fresh_technical_gates",identity=identity))
    measurements={}
    with StagedNativeRunner(code,output/"native",deadline) as native:
        # The overlaid core preserves ORIGINAL anchors and nominal controls.
        for repeat in repeats:native._pair(native.plan["repeats"][repeat]["seed"])
        fresh=[]
        for repeat in repeats:
            seed=native.plan["repeats"][repeat]["seed"]
            approval=native.work/str(seed)/"replay/approved.json"
            fresh.append(dict(seed=seed,approval=approval.relative_to(output).as_posix(),sha256=sha(approval)))
        write(output/"fresh_technical_gate_receipt.json",dict(schema="adaptive_filtered_wang_fresh_gates_v1",request_sha256=identity["request_sha256"],
            ref=binding["ref"],version_number=1,sessions=fresh))
        trial=request["trials"][0]
        require(time.monotonic()<deadline-60,"Save zero-DATA continuation before native work")
        native.class_gain_spec=validate_gain_spec(trial["class_gain_spec"],int(task[0]))
        result=native.run_stage(trial["parameters"],repeats,"all",[25.])
        require(result["input_role"]==ROLE and result["zero_evidence_identity_sha256"]==EVIDENCE_IDENTITY
                and result["physical_identity"]==request["zero_physical_trial_identity"]
                and result["readouts"]["25.0"]["native_controls_eligible"],
                "Full actual zero-DATA with eligible nominal controls required")
        measurements[trial["id"]]=result
        write(output/"native_stage_measurements.json",measurements)
        emit_progress(code,output/"native")
    stage=dict(schema="filtered_wang_native_stage_v1",status="native_stage_measured",identity=identity,
        measurements_sha256=sha(output/"native_stage_measurements.json"),trials=list(measurements),accepted=False,recommended=None,
        human_outcomes_uploaded=False,input_role=ROLE,zero_evidence_identity_sha256=EVIDENCE_IDENTITY)
    write(output/"stage_result.json",stage);write(output/"progress.json",dict(stage,phase="native_stage_measured"))
    return stage
