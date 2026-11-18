"""Offline terminal collector for the distinct shared K3 connector R1 family.

--base-repo APPROVED --deployment DEPLOYMENT --inventory INVENTORY --output NEW
No network, fitting, submission, history mutation, or acceptance authority.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

for _name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[_name]="1"
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools import review_shared_rank_one_wang_native as core
from tools import shared_rank_one_wang_native as native
from tools import adaptive_filtered_wang_gpu as adaptive
from tools import filtered_wang_native as support

read,pin,checked,require,encoded,digest=(getattr(core,n) for n in ("read","pin","checked","require","encoded","digest"))
GUARDS=("accuracy_mae","choice_jsd","max_response_bias","tie_fraction","timeout_fraction")
BANK_SCHEMA="shared_K3_connector_verified_native_bank_v1"
APPROVED_AUDIT_SHA256="2a80f11558a87ae59e74517a69a91a6f9b795b7e716d55a9ff02452d46e624a5"


def rank_one_uploaded_overlay(audit,sealed):
    """Adapt ONLY the approved parser's exact request-member dictionary key."""
    require(pin(audit.__file__)["sha256"]==APPROVED_AUDIT_SHA256,"Approved uploaded-overlay implementation changed")
    source=inspect.getsource(audit.verified_uploaded_overlay)
    before='hashes["accuracy_dt_native_request.json"]'
    after='hashes["shared_K3_connector_request.json"]'
    require(source.count(before)==1 and after not in source,"Approved request-member parser boundary changed")
    adapted=source.replace(before,after,1)
    require(adapted.replace(after,before,1)==source,"Overlay parser changed outside its request dictionary key")
    namespace=dict(audit.__dict__)
    exec(compile(adapted,__file__+":rank_one_uploaded_overlay","exec"),namespace)
    return namespace["verified_uploaded_overlay"](sealed)


def save(path,value):
    return core.exported.save_bytes(path,json.dumps(value,indent=2,allow_nan=False).encode()+b"\n")


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def compare(candidate,reference):
    deltas={name:candidate["metrics"][name]-reference["metrics"][name]
            if finite(candidate["metrics"].get(name)) and finite(reference["metrics"].get(name)) else None for name in GUARDS}
    left,right=(candidate.get("objective") or {}).get("J"),(reference.get("objective") or {}).get("J")
    return dict(guard_deltas=deltas,all_five_point_guards_nonworse=all(finite(x) and x<=1e-12 for x in deltas.values()),
        J_delta=left-right if finite(left) and finite(right) else None,
        actual_R1_J_improved=bool(finite(left) and finite(right) and left<right-1e-12),
        paired_R3_or_R10_uncertainty_available=False,promotion_qualified=False)


def expected_overlay(base_repo,deploy,sealed,preparation,inputs):
    """Rebuild the complete source/data overlay from approved local bytes."""
    prepared=read(checked(preparation["prepared_run"]));lock=read(checked(prepared["tasks"]["3class"]["reference_lock"]))
    baseline=read(checked(lock["native_bank"]));old=read(checked(baseline["requests"]));preflight=read(checked(old["preflight"]))
    result={name:(Path(base_repo)/name).read_bytes() for name in deploy.NATIVE_FILES}
    result["tools/final_wang_kaggle_gpu.py"]=adaptive.telemetry_overlay(native.worker_overlay(result["tools/final_wang_kaggle_gpu.py"].decode())).encode()
    result["tools/staged_wang_native_runner.py"]=native.staged_overlay(result["tools/staged_wang_native_runner.py"].decode()).encode()
    for name in ("filtered_wang_native.py","adaptive_filtered_wang_hosted_entry.py","shared_rank_one_wang_native.py","shared_rank_one_wang_hosted_entry.py"):
        result["tools/"+name]=(ROOT/"tools"/name).read_bytes()
    result["tools/accuracy_dt_wang_hosted_entry.py"]=b"from tools.shared_rank_one_wang_hosted_entry import run\n"
    result.update({"base_job.json":checked(preflight["files"]["3class"]["native_job"]).read_bytes(),
        "paired_plan.json":checked(baseline["paired_plan"]).read_bytes(),
        "candidate_evidence.npy":checked(inputs["manifest"]["payloads"]["candidate_DATA_evidence"]).read_bytes(),
        "shared_K3_connector_request.json":encoded(sealed["request"])})
    result["adaptive_execution_binding.json"]=encoded(dict(schema="shared_K3_connector_progress_binding_v1",task="3class",
        ref=sealed["request"]["ref"],version_number=1,cached_data_batches=0,total_data_batches=54,
        native_request_sha256=sealed["request_content_sha256"]))
    return result


def verify_bootstrap(deploy,sealed,uploaded,inputs):
    source=inspect.getsource(deploy.notebook);marker='    with path.open("x", encoding="utf-8") as out:'
    require(source.count(marker)==1,"Approved bootstrap constructor boundary changed")
    source=source[:source.index(marker)]+"    return package, source\n"
    namespace=dict(deploy.__dict__);exec(compile(source,__file__+":bootstrap_reader","exec"),namespace)
    package,expected=namespace["notebook"](Path("RAM_ONLY_NEVER_WRITTEN.ipynb"),inputs["manifest"]["pins"]["original_capsule"],
        uploaded,"3class",inputs["identity"]["geometry"])
    book=read(checked(sealed["notebook"]));cells=[c["source"] for c in book["cells"] if c["cell_type"]=="code"]
    require(len(cells)==1 and "".join(cells[0])==expected and package==sealed["package_sha256"],
            "Notebook bootstrap changed outside the approved complete overlay")


def intake(base_repo,deployment):
    deploy,audit=adaptive.modules(base_repo)
    sealed=read(deployment);preparation=read(Path(deployment).with_name("local_preparation.json"))
    request=native.validate_request(sealed["request"])
    require(preparation["schema"]=="shared_K3_connector_local_preparation_v1"
            and preparation["raw_human_uploaded"] is False and preparation["new_filtered_targets_in_overlays"] is False
            and sealed["status"]=="exact_private_v1" and deploy.exact_version(sealed)==1
            and sealed["task"]=="3class" and sealed["phase"]=="all" and sealed["parents"]==[]
            and sealed["job"]["kernel_slug"]==sealed["submission"]["ref"]==request["ref"]
            and request["paired_plan_sha256"]==sealed["plan"]["sha256"]
            and request["registration_sha256"]==preparation["study"]["sha256"]
            and sealed["request_content_sha256"]==digest(encoded(request)),"Exact private-v1 fresh registered rank-one deployment required")
    for name in ("builder","worker","hosted_entry"):
        checked(preparation[name])
    require(preparation["worker"]["sha256"]==pin(native.__file__)["sha256"],"Portable worker differs from the prepared worker")
    study=read(checked(preparation["study"]))
    require(study["schema"]=="shared_K3_connector_native_study_v1" and study["accepted"] is False
            and study["first_native_comparison"]["expected_owner"]==sealed["job"]["account"],"Prospective owner/study changed")
    inputs=core.load_export(checked(preparation["candidate_input"]))
    require(inputs["identity"]==request["input_identity"] and inputs["input_identity_sha256"]==request["input_identity_sha256"]
            and study["local_diagnostic"]["direction_sha256"]==inputs["identity"]["direction"],"Registered direction/input identity differs")
    publication=read(checked(preparation["private_input_readback"]));plan=publication["plan"]
    require(publication["status"]=="verified_private_v1" and plan["account"]==plan["profile"]==sealed["job"]["account"]
            and publication["readback"]==plan["file"]==sealed["original_payload"]
            and publication["remote"]==dict(dataset=sealed["dataset"]["ref"],version=1,is_private=True,pages=1,files=1),
            "Same-owner private original capsule lacks exact full readback")
    attestation_path=Path(deployment).with_name("official_start_attestation.json");attestation=read(attestation_path)
    require(attestation["ref"]==request["ref"] and attestation["version_number"]==1
            and attestation["source_fingerprint"]==sealed["source_fingerprint"]==sealed["submission"]["source_fingerprint"]
            and attestation["is_private"] is True and attestation["enable_gpu"] is True and attestation["enable_tpu"] is False
            and attestation["machine_shape"]=="NvidiaTeslaT4","Official exact private source/T4 attestation required")
    metadata,_,fp=deploy.kaggle.prepare_job(sealed["job"])
    require(fp==sealed["source_fingerprint"] and metadata["is_private"] is True and metadata["enable_gpu"] is True
            and metadata["enable_tpu"] is False and metadata["machine_shape"]=="NvidiaTeslaT4"
            and metadata["kernel_sources"]==[] and metadata["dataset_sources"]==[sealed["dataset"]["ref"]],"Local private source/input routing changed")
    uploaded=rank_one_uploaded_overlay(audit,sealed);expected=expected_overlay(base_repo,deploy,sealed,preparation,inputs)
    require(set(uploaded)==set(expected) and all(uploaded[k]==expected[k] for k in expected)
            and preparation["overlay_hashes"]=={k:digest(v) for k,v in expected.items()},"Full uploaded source/data allowlist differs from approved bytes")
    verify_bootstrap(deploy,sealed,uploaded,inputs)
    remote=dict(ref=request["ref"],version=1,owner=sealed["job"]["account"],job=sealed["job"]["job"])
    return dict(deploy=deploy,audit=audit,sealed=sealed,preparation=preparation,request=request,inputs=inputs,
                uploaded=uploaded,expected=expected,remote=remote,attestation=pin(attestation_path))


def verify_stage(archive,ctx):
    request,sealed=ctx["request"],ctx["sealed"]
    stage=read(archive.verified["wang_fit/stage_result.json"])
    identity=read(archive.verified["wang_fit/source_identity.json"])
    expected=dict(schema="shared_K3_connector_native_stage_identity_v1",task="3class",package_sha256=sealed["package_sha256"],
        request_sha256=sealed["request_content_sha256"],phase="all",full_images=540,input_identity_sha256=request["input_identity_sha256"],
        geometry_sha256=request["geometry_sha256"],protocol_sha256=request["protocol_sha256"])
    require(stage["schema"]=="shared_K3_connector_native_stage_v1" and stage["status"]=="native_stage_measured"
            and stage["accepted"] is False and stage["raw_human_outcomes_uploaded"] is False
            and stage["identity"]==identity==expected and stage["trials"]==["reference","candidate"]
            and stage["measurements_sha256"]==archive.files["wang_fit/native_stage_measurements.json"]["sha256"],
            "Completed producer stage/source/measurement identity differs")
    published=read(archive.verified["wang_fit/native_stage_measurements.json"])
    require(set(published)=={"reference","candidate"},"Both actual native roles required")
    gate=read(archive.verified["wang_fit/fresh_technical_gate_receipt.json"])
    seed=ctx["inputs"]["plan"]["repeats"][0]["seed"]
    require(gate["schema"]=="shared_K3_connector_fresh_technical_gate_v1" and gate["request_sha256"]==sealed["request_content_sha256"]
            and gate["ref"]==request["ref"] and gate["version_number"]==1 and gate["seed"]==seed,
            "Mandatory fresh seed/technical-gate receipt differs")
    name="wang_fit/"+gate["original_anchor_approval"]
    require(name in archive.verified and archive.files[name]["sha256"]==gate["original_anchor_approval_sha256"],"Fresh technical approval is missing or foreign")
    return published,gate,identity


def references(ctx):
    from tools import route_filtered_wang_bayesian as route
    prep_pin=ctx["preparation"]["prepared_run"];prepared=read(checked(prep_pin))
    state=route.frozen._target_state(prepared,"3class");target,clock=state[1],state[2]
    for receipt in target["input_pins"].values():checked(receipt)
    diagnostic=read(checked(ctx["inputs"]["manifest"]["pins"]["diagnostic"]))
    history=diagnostic["input_pins"]["history"]
    auth=route._authenticate(prep_pin,prepared,"3class",history,state,cache={},deadline=time.monotonic()+120)
    refs={}
    for name,logs in (("working",[0.,.05,-.05]),("original_neutral",[0.,0.,0.])):
        found=[x for x in auth["actual"].values() if x["record"]["repeat_ids"]==[0,1,2]
               and x["record"]["class_gain_spec"]["class_log_gains"]==logs]
        require(len(found)==1,"One independently verified matching archived R3 reference required")
        rows=[x for x in found[0]["rebuilt"]["rows"] if x["repeat"]==0]
        core.verify_streams(rows,ctx["inputs"]["plan"],[0])
        refs[name]=dict(rows=rows,native_bank=found[0]["record"]["native_bank"],endpoints=found[0]["record"]["endpoints"])
    require(clock["DT_slope"]==ctx["inputs"]["identity"]["DT_slope"]==1.
            and clock["DT_offset_s"]==ctx["inputs"]["identity"]["DT_offset_s"],"Scoring clock differs from native input identity")
    return target,clock,refs,auth["costs"]


def device_seconds(proof):
    a,b=proof["native_start"],proof["native_end"]
    require(finite(a) and finite(b) and 0<=a<=b,"Actual verified native device interval required")
    return b-a


def decode_role(ctx,archive,role):
    """Capture, without modifying, the approved audit's existing arm summary."""
    audit=ctx["audit"];original=audit.verify_trial;captured={}
    def remember(*args,**kwargs):
        result=original(*args,**kwargs)
        require(not captured,"One native trial audit per role required")
        captured["arm"]=result[2][25.]
        return result
    audit.verify_trial=remember
    try:
        result=core.raw_trial_core(request=ctx["request"],role=role,inputs=ctx["inputs"],deployment=ctx["sealed"],
            archive=archive,overlay=ctx["uploaded"],approved_python_sources={k:v for k,v in ctx["expected"].items() if k.endswith(".py")},
            audit=audit,support=support,native=native)
    finally:
        audit.verify_trial=original
    require("arm" in captured,"Approved raw audit did not return its arm")
    return dict(result,arm=captured["arm"])


def collect(base_repo,deployment,inventory_path,output):
    from behavioral.research.filtered_wang_target import score_native
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    output=Path(output);require(not output.exists(),"Preserve every previous collector output")
    start,cpu=time.monotonic(),time.process_time()
    with numerical_slot(state_lock,ROOT.parent/"work/native_intrinsic_observer_coordination"):
        ctx=intake(base_repo,deployment);audit=ctx["audit"]
        archive,inventory_pin=audit.complete_inventory(inventory_path,Path(deployment).parent,ctx["remote"])
        published,gate,identity=verify_stage(archive,ctx)
        target,clock,refs,old_costs=references(ctx)
        results={};seconds=0.
        for role in ("reference","candidate"):
            result=decode_role(ctx,archive,role)
            require(len(result["proof_names"])==29 and len(result["rows"])==540,"Independent full R1 role proof/row count differs")
            seed=ctx["inputs"]["plan"]["repeats"][0]["seed"]
            root=("wang_fit/"+gate["original_anchor_approval"]).removesuffix("/replay/approved.json")
            require(root in result["approved_seed_replay"][seed],"Fresh approval does not belong to independently verified seed replay")
            with core.arm_identities(audit,support,native,ctx["request"],role):
                audit.verify_producer_summary(published,25.,result["arm"],result["physical_trial_identity"],role,
                    ctx["request"]["input_identity"]["intrinsic_parameters"],result["protocol"],(0,),"all",list(range(540)),
                    ctx["inputs"]["identity"]["geometry"],ctx["inputs"]["plan"])
            require(all(published[role].get(k)==v for k,v in native.proof_metadata(ctx["request"],role,"data").items()),
                    "Published head role/input metadata changed")
            seconds+=sum(device_seconds(read(archive.verified[name])) for name in result["proof_names"])
            results[role]=result
        require(results["reference"]["rows"]==refs["working"]["rows"],"Fresh working reference is not the exact archived matched R0 replay")
        scores={role:score_native(target,result["rows"],clock["DT_offset_s"],reference_rows=results["reference"]["rows"])
                for role,result in results.items()}
        original_score=score_native(target,refs["original_neutral"]["rows"],clock["DT_offset_s"],reference_rows=results["reference"]["rows"])
        comparisons={role:dict(paired_working_reference=compare(scores[role],scores["reference"]),
                               archived_original_neutral_R0=compare(scores[role],original_score)) for role in results}
        output.mkdir(parents=True)
        cost=save(output/"cost_ledger.json",dict(schema="shared_K3_connector_actual_native_cost_v1",remote=ctx["remote"],inventory=inventory_pin,
            authoritative_job_wall_seconds=None,wall_seconds_status="pending_authoritative_remote_runtime",native_device_seconds=seconds,
            device_seconds_scope="fresh_verified_DATA_and_nominal_controls_excludes_compile_and_technical_replay",reused_device_seconds=0.,
            archived_reference_costs_retained=old_costs,synthetic=False,fantasy=False))
        records=[]
        for role,result in results.items():
            endpoint=save(output/(role+"_endpoints.json"),result["rows"]);score=save(output/(role+"_score.json"),scores[role])
            validation=save(output/(role+"_native_validation.json"),dict(schema="shared_K3_connector_trial_native_validation_v1",role=role,
                native_validation_source=pin(__file__),input_identity_sha256=ctx["request"]["input_identity_sha256"],
                intervention_sha256=native.digest(ctx["request"]),physical_trial_identity=result["physical_trial_identity"],
                complete_27_DATA_plus_two_nominal_controls=True,kinetic_and_dual_GPU_replay_verified=True,
                original_technical_replay_verified=True,strict25_and_runtime_and_seedslots_verified=True,
                fresh_working_R0_replay_verified=True,actual_native_execution=True,synthetic=False,fantasy=False,
                source_identity=identity,inventory=inventory_pin,accepted=False))
            records.append(dict(role=role,repeat_ids=[0],task="3class",physical_trial_identity=result["physical_trial_identity"],
                intrinsic_parameters=ctx["request"]["input_identity"]["intrinsic_parameters"],class_gain_spec=ctx["request"]["input_identity"]["class_gain_spec"],
                input_identity_sha256=ctx["request"]["input_identity_sha256"],endpoints=endpoint,score=score,native_validation=validation,
                native_validation_sha256=validation["sha256"],comparisons=comparisons[role],
                objective_defined=scores[role]["actual_native_objective"],
                both_HH_components_within_bounds=all(finite((scores[role].get("objective") or {}).get("normalized",{}).get(name))
                    and scores[role]["objective"]["normalized"][name]<=1. for name in ("accuracy_mae","DT_mean_mae_s"))))
        original_pin=save(output/"archived_original_neutral_R0_score.json",original_score)
        bank=dict(schema=BANK_SCHEMA,status="independently_verified_native_bank",scope="filtered_DT3_C1_full_cohort_fit",task="3class",
            source=pin(__file__),core_source=pin(core.__file__),deployment=pin(deployment),local_preparation=pin(Path(deployment).with_name("local_preparation.json")),
            official_attestation=ctx["attestation"],inventory=inventory_pin,source_identity=identity,cost_ledger=cost,
            input_manifest=ctx["preparation"]["candidate_input"],study=ctx["preparation"]["study"],prepared_run=ctx["preparation"]["prepared_run"],
            target=read(checked(ctx["preparation"]["prepared_run"]))["tasks"]["3class"]["target"],target_sha256=target["target_sha256"],
            archived_reference_provenance={k:{n:v for n,v in value.items() if n!="rows"} for k,value in refs.items()},
            archived_original_neutral_R0_score=original_pin,records=records,all_five_guards_reported=list(GUARDS),
            actual_R1_only_no_paired_uncertainty=True,R3_R10_and_final_controls_still_required=True,
            sampling_note="Only registered repeat0 is measured. Reused seed/slot streams across image schedules do not make540independent neural circuits.",
            accepted=False,final_identity_locked=False,raw_human_outcomes_uploaded=False,remote_submissions=0,new_native_runs_by_collector=0,
            collector_cost=dict(CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,threads=1))
        return save(output/"verified_bank.json",bank)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base-repo","deployment","inventory","output"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(collect(a.base_repo,a.deployment,a.inventory,a.output)))


if __name__=="__main__":main()
