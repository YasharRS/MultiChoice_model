"""Offline input review and approved raw-native verification core for K3 rank one.

This module does not launch, collect remotely, fit, or declare a native bank.
Its input review is distinct from actual CUDA/control/endpoint verification.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import numpy as np
from threadpoolctl import threadpool_limits
from tools import export_shared_K3_connector_native_input as exported

require, pin, checked, read, digest, encoded = (getattr(exported,n) for n in ("require","pin","checked","read","digest","encoded"))


def check_arrays(manifest,direction,phi,base_head,head,candidate,technical):
    """Reconstruct every value; metadata flags alone cannot admit an asset."""
    require(phi.shape==(540,30,256) and base_head.shape==head.shape==(256,3)
            and candidate.shape==(540,30,3) and all(a.dtype==np.float64 for a in (phi,base_head,head,candidate)),
            "Exact float64 K3 feature/head/evidence geometry required")
    a,b=np.asarray(direction["a"],dtype=float),np.asarray(direction["b"],dtype=float)
    require(a.shape==(256,) and np.array_equal(b,[0.,1.,-1.]) and np.isfinite(a).all(),"One shared fixed Dog-Horse direction required")
    require(np.array_equal(head,base_head+a[:,None]*b),"Saved head does not equal the registered rank-one update")
    require(np.linalg.norm(base_head.T@a)<=1e-10*max(1.,np.linalg.norm(base_head)*np.linalg.norm(a)),"Column-span projection lost")
    with np.load(BytesIO(technical),allow_pickle=False) as arrays:
        original,index,gain=(arrays[n].copy() for n in ("input_evidence","index","gain_hz"))
    require(original.dtype==gain.dtype==np.float64 and index.dtype==np.int64 and gain.shape==()
            and np.array_equal(index,np.arange(540)),"Original technical tensor/index/gain changed")
    old=exported.evidence_from_head(phi,base_head,.25)
    predicted=exported.evidence_from_head(phi,head,.25)
    require(np.array_equal(original,old) and np.array_equal(candidate,predicted),
            "Evidence does not reconstruct from its shared head or has class scaling already baked in")
    identity=manifest["identity"]
    require(digest(candidate.tobytes(order="C"))==identity["candidate_evidence_canonical_float64_C_order_sha256"]
            and digest(head.tobytes(order="C"))==identity["candidate_head_canonical_float64_C_order_sha256"]
            and digest(index.tobytes(order="C"))==identity["original_index_canonical_int64_sha256"],"Canonical array readback differs")
    delta=phi@head-phi@base_head
    bound=direction["bound"]
    require(np.max(np.abs(delta[:,:6]))<=bound["early_action_limit"]*(1+1e-9)
            and np.max(np.abs(delta))<=bound["whole_schedule_action_limit"]*(1+1e-9),"Registered full schedule action bound exceeded")
    require(np.array_equal(exported.evidence_from_head(np.zeros((1,30,256)),head,.25),np.zeros((1,30,3))),"Zero input is no longer zero")
    domain=exported.scheduled_domain(candidate,float(gain),identity["native_protocol"],[0.,.05,-.05])
    require(domain==manifest["full_schedule_domain"] and float(gain)==identity["gain_hz"],"Exact native dose/readback differs")
    return dict(original_evidence=original,candidate_evidence=candidate,gain_hz=float(gain),domain=domain)


def load_export(manifest_path):
    path=Path(manifest_path).resolve();manifest=read(path);folder=path.parent
    require(manifest["schema"]=="local_shared_K3_rank_one_native_input_export_v1"
            and manifest["accepted"] is False and manifest["candidate_stage"]=="after_relu_and_frozen_contrast_BEFORE_working_class_scaling"
            and manifest["working_class_scaling_already_applied"] is False
            and manifest["future_DATA_scaling_application_count_required"]==1
            and manifest["raw_human_rows_or_targets_exported"] is False
            and manifest["per_image_fitted_parameters"] is False,"Distinct unaccepted pre-class-scaling local input export required")
    identity=manifest["identity"]
    require(digest(encoded(identity))==manifest["input_identity_sha256"]
            and identity["task"]=="3class" and identity["geometry"]["total_neurons"]==3000
            and identity["DT_slope"]==1. and identity["DT_offset_s"]==.59814051609296
            and identity["contrast"]==.25 and identity["global_gain"]==16.,"Current K3 physical/clock/input identity required")
    expected={"original_technical_evidence":"original_technical_evidence.npz",
              "candidate_DATA_evidence":"candidate_DATA_evidence.npy","candidate_shared_head":"candidate_shared_head.npy"}
    require(set(manifest["payloads"])==set(expected),"Unexpected local payload")
    payloads={}
    for key,name in expected.items():
        receipt=manifest["payloads"][key]
        require(Path(receipt["path"]).resolve()==folder/name,"Local payload escapes its immutable export")
        payloads[key]=checked(receipt)
    technical=payloads["original_technical_evidence"].read_bytes()
    require(digest(technical)==identity["original_technical_evidence"]
            and pin(payloads["candidate_DATA_evidence"])["sha256"]==identity["candidate_evidence"]
            and pin(payloads["candidate_shared_head"])["sha256"]==identity["candidate_head"],"File/hash intervention identity differs")
    pins=manifest["pins"]
    diagnostic=read(checked(pins["diagnostic"]));direction=read(checked(pins["direction"]))
    require(diagnostic["direction"]["sha256"]==pins["direction"]["sha256"]==identity["direction"]
            and diagnostic["diagnostic"]["qualified"] is True and diagnostic["accepted"] is False,"Saved diagnostic/direction provenance differs")
    exported.reviewed_direction(read(checked(pins["independent_direction_review"])),pins["diagnostic"],pins["direction"])
    for key in ("base_head","basis","feature_array"):
        require(direction[key]["sha256"]==identity["base_head" if key=="base_head" else key],"Head, basis or feature identity changed")
        checked(direction[key])
    method=read(checked(pins["method"]));checked(method["source"])
    require(direction["prospective_method"]["sha256"]==pins["method"]["sha256"]==diagnostic["prospective_method"]["sha256"],"Prospective method linkage differs")
    with ZipFile(checked(pins["original_capsule"])) as archive:
        require(archive.read("final_wang_frozen_inputs/evidence.npz")==technical,"Original technical tensor is not capsule-byte-exact")
    plan=read(checked(pins["paired_plan"]))
    require(digest(encoded(plan))==identity["paired_plan"],"Paired native schedule changed")
    feature_plan=read(checked(pins["feature_plan"]))
    samples=feature_plan["features"]["samples"]
    first=plan["repeats"][0]
    items=[item for batch in first["batches"] for item in (batch["items"] if isinstance(batch,dict) else batch) if item is not None]
    require(len(items)==len(samples)==540 and {x["index"] for x in items}==set(range(540))
            and all(all(item[k]==samples[item["index"]][k] for k in ("source_id","label","noise_level")) for item in items),
            "Native image/source/noise order differs from the feature tensor")
    lock=read(checked(pins["reference_lock"]))
    require(lock["geometry"]==identity["geometry"] and lock["native_protocol"]==identity["native_protocol"]
            and lock["intrinsic_parameters"]==identity["intrinsic_parameters"],"Original frozen circuit changed")
    with threadpool_limits(limits=1):
        data=check_arrays(manifest,direction,np.load(checked(direction["feature_array"]),allow_pickle=False,mmap_mode="r"),
            np.load(checked(direction["base_head"]),allow_pickle=False),np.load(payloads["candidate_shared_head"],allow_pickle=False),
            np.load(payloads["candidate_DATA_evidence"],allow_pickle=False),technical)
    return dict(manifest_pin=pin(path),manifest=manifest,identity=identity,input_identity_sha256=manifest["input_identity_sha256"],
                plan=plan,**data)


def verify_python_overlay(overlay,expected):
    """Do not treat a self-consistent uploaded package as approved numerical code."""
    actual={k:v for k,v in overlay.items() if k.endswith(".py")}
    require(set(actual)==set(expected) and all(actual[k]==expected[k] for k in expected),
            "Uploaded Python sources differ from the explicitly approved complete overlay")


@contextmanager
def arm_identities(audit,support,native,request,role):
    gpu=audit.gpu;original=gpu.batch_identity,gpu.trial_identity,audit.scan_identity
    spec=request["input_identity"]["class_gain_spec"]
    def batch(mode,*args,**kwargs):
        value=support.gain_identity(original[0](mode,*args,**kwargs),
            support.zero_gain_spec(3) if mode=="anchor" else spec,mode=mode)
        return native.head_identity(value,request,"technical-anchor" if mode=="anchor" else role,mode=mode)
    gpu.batch_identity=batch
    gpu.trial_identity=lambda *a,**kw:native.head_identity(support.gain_identity(original[1](*a,**kw),spec),request,role)
    audit.scan_identity=lambda *a,**kw:native.head_identity(support.gain_identity(original[2](*a,**kw),spec),request,role)
    try:
        yield
    finally:
        gpu.batch_identity,gpu.trial_identity,audit.scan_identity=original


def verify_streams(rows,plan,repeats):
    require(repeats==[0],"This prospective rank-one experiment is R1 only")
    expected={(r,item["index"]):(plan["repeats"][r]["seed"],slot)
        for r in repeats for batch in plan["repeats"][r]["batches"]
        for slot,item in enumerate(batch["items"] if isinstance(batch,dict) else batch) if item is not None}
    require(len(rows)==len(expected)==540 and len({(x["repeat"],x["index"]) for x in rows})==540
            and {(x["repeat"],x["index"]) for x in rows}=={(0,i) for i in range(540)}
            and all((x["native_seed"],x["slot"])==expected[x["repeat"],x["index"]] for x in rows),
            "Exact full540 matched seed/slot rows required")


def raw_trial_core(*,request,role,inputs,deployment,archive,overlay,approved_python_sources,audit,support,native,raw_loader=None):
    """Re-decode one arm with the approved native audit, never producer scores.

    The future outer collector must authenticate the exact private deployment,
    complete inventory/bootstrap and the COMPLETE approved source mapping.
    This core intentionally does not turn an arbitrary directory into a bank.
    """
    native.validate_request(request)
    require(role in ("reference","candidate") and request["task"]=="3class"
            and request["repeat_ids"]==[0] and request["accepted"] is False
            and request["input_identity"]==inputs["identity"]
            and request["input_identity_sha256"]==inputs["input_identity_sha256"],"Registered exact K3 rank-one R1 arm required")
    require(deployment["request"]==request and deployment["job"]["kernel_slug"]==request["ref"]
            and request["version_number"]==1,"Raw deployment belongs to another request/ref/version")
    verify_python_overlay(overlay,approved_python_sources)
    require(approved_python_sources.get("tools/shared_rank_one_wang_native.py")==Path(native.__file__).read_bytes(),
            "Reviewed portable identity/dispatch source missing")
    asset=overlay.get("candidate_evidence.npy")
    require(asset is not None and digest(asset)==request["input_identity"]["candidate_evidence"]
            and json.loads(overlay["shared_K3_connector_request.json"])==request,"Foreign or missing candidate asset/request")
    with BytesIO(asset) as stream:
        received=np.load(stream,allow_pickle=False)
        require(received.dtype==np.float64 and np.array_equal(received,inputs["candidate_evidence"]),"Uploaded DATA evidence changed")
    if raw_loader is None:
        from behavioral.research.final_wang_native import load_archive
        raw_loader=load_archive
    _,job,plan,original,gain=audit.archived_inputs(deployment["preflight"]["path"],"3class",deployment["plan"])
    require(plan==inputs["plan"] and job["geometry"]==inputs["identity"]["geometry"]
            and job["native_protocol"]==inputs["identity"]["native_protocol"]
            and np.array_equal(original,inputs["original_evidence"]) and gain==inputs["gain_hz"],
            "Original technical inputs/physical plan or native clock changed")
    spec=support.validate_gain_spec(request["input_identity"]["class_gain_spec"],3)
    expected=inputs["candidate_evidence"] if role=="candidate" else original
    parameters=request["input_identity"]["intrinsic_parameters"]
    with arm_identities(audit,support,native,request,role),threadpool_limits(limits=1):
        # Anchors MUST use the original tensor and original technical role.
        approvals=audit.sized.audit_seed_replay(archive,job,plan,original,gain,
            audit.verified_kinetic_sources(overlay),required_seeds={plan["repeats"][0]["seed"]})
        physical,protocols,arms=audit.verify_trial(archive,approvals,parameters,(0,),"all",[25.],job,plan,
            support.scale_data_evidence(expected,spec),gain)
        arm=arms[25.]
        require(len(arm["controls"])==1 and all(x["eligible"] for x in arm["controls"]),"Nominal native controls failed")
        rows=audit.verify_rows(arm["outputs"],arm["streams"],job["geometry"],(0,))
        verify_streams(rows,plan,[0])
        prefix=f"wang_fit/native/trials/{physical}/repeat-00/"
        names={name for name in archive.verified if name.startswith(prefix)}
        required={prefix+f"batch-{i:04d}/verified.json" for i in range(27)}
        required.update(prefix+f"control-{i}/verified.json" for i in range(2))
        require({name for name in names if name.endswith('/verified.json')}==required,
                "All27 DATA batches and BOTH nominal controls required")
        for name in sorted(required):
            proof=read(archive.verified[name]);mode="control" if "/control-" in name else "data"
            metadata=native.proof_metadata(request,role,mode)
            require(all(proof.get(k)==v for k,v in metadata.items()) and proof["class_gain_spec"]==spec,
                    "Raw proof head/evidence/role or class-scale identity differs")
            activity=name.removesuffix("verified.json")+proof["activity"]
            require(activity in archive.verified,"Raw native activity missing")
            raw=raw_loader(archive.verified[activity])
            for k,v in native.raw_metadata(request,role,mode).items():
                value=np.asarray(raw.get(k))
                require(value.shape==() and value.dtype==np.asarray(v).dtype and np.array_equal(value,v),
                        "Raw native head/evidence/role metadata differs: "+k)
            require(np.array_equal(raw["class_log_gains"],spec["class_log_gains"])
                    and np.array_equal(raw["class_multipliers"],spec["multipliers"]),"Raw working scaling differs")
    return dict(rows=rows,physical_trial_identity=physical,protocol=protocols[25.],approved_seed_replay=approvals,
        proof_names=sorted(required),source_files_verified=len(approved_python_sources),role=role,
        intervention_sha256=native.digest(request),input_identity_sha256=inputs["input_identity_sha256"],
        strict_25_Hz_redecoded=True,nominal_controls_eligible=True,full540_seedslots_verified=True,
        accepted=False,native_bank_emitted=False)


def review_export(manifest_path,output):
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    start,cpu=time.monotonic(),time.process_time()
    with numerical_slot(state_lock,Path(__file__).resolve().parents[2]/"work/native_intrinsic_observer_coordination"):
        data=load_export(manifest_path)
    result=dict(schema="shared_K3_rank_one_input_artifact_review_v1",status="passed_local_artifact_only",
        recorded_at=datetime.now(timezone.utc).isoformat(),input_manifest=data["manifest_pin"],
        input_identity_sha256=data["input_identity_sha256"],shape=[540,30,3],dtype="float64",
        full_shared_head_reconstruction=True,original_technical_tensor_byte_exact=True,
        row_source_noise_order_verified=True,working_class_scaling_not_baked_in=True,domain=data["domain"],
        no_raw_human_or_target_reads=True,new_fits=0,API_calls=0,native_runs=0,
        native_control_or_endpoint_verification_performed=False,accepted=False,
        cost=dict(CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,threads=1),source=pin(__file__))
    return exported.save_bytes(output,json.dumps(result,indent=2,allow_nan=False).encode()+b"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();print(json.dumps(review_export(a.input_manifest,a.output)))


if __name__=="__main__":
    main()
