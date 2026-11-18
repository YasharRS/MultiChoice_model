"""Prepare/independently collect true zero-sensory DATA; no remote authority.

The native circuit is unchanged. A checked DATA-only input overlay sets every
sensory rate to zero after frozen transforms, with a separate physical identity.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:sys.path.append(str(HERE.parent))
LEGACY_SHA256="f0259ef1fa32938b48b77e42b6b39e83982055a2345e17bb993f559cb16c848d"
SEALED={"final_native_r10_wang.py":"796a78969ab0c4b76e194adf3ffd35cb23f3a77b8031d9a39b70553cc2187f4e",
        "final_native_r10_contract.py":"eba062c6d5dae3618193569e0f77b175f5beb346bb2bd49f86d1a37d58bf8dd0"}


def load(name,expected=None):
    path=HERE/name
    if expected is not None and hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("Reviewed native helper changed: "+name)
    spec=importlib.util.spec_from_file_location("_zero_DATA_"+path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


legacy=load("exploratory_filtered_wang_gpu.py",LEGACY_SHA256)
adaptive,intrinsic=legacy.adaptive,legacy.intrinsic
native=load("zero_sensory_wang_native.py")
require,read,sha,pin,checked,encoded=(getattr(legacy,name) for name in ("require","read","sha","pin","checked","encoded"))


def verify_sources():
    for name,expected in {**SEALED,**legacy.SEALED,**intrinsic.FROZEN_ADAPTIVE,**adaptive.FROZEN}.items():
        require(sha(HERE/name)==expected,"Sealed zero-DATA admission/numerical dependency changed: "+name)


def intake(request_pin):
    """Authenticate final R3 lock/protocol/request in an isolated read-only child."""
    checked(request_pin)
    script="import json,sys; from tools import score_zero_sensory_wang as a; p,e,l,x,t,r=a.read_request(sys.argv[1]); print(json.dumps({'request_sha256':p['sha256'],'final_lock_sha256':l['sha256']}))"
    env=dict(os.environ);env.update({name:"1" for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS")})
    result=subprocess.run([sys.executable,"-B","-c",script,request_pin["path"]],cwd=HERE.parent,env=env,capture_output=True,text=True,timeout=120)
    require(result.returncode==0,"Actual locked zero-DATA request authentication failed: "+result.stderr[-1600:])
    require(json.loads(result.stdout)["request_sha256"]==request_pin["sha256"],"Authenticated zero-DATA request changed")


def context(prepared_path,request_path,lock_path,support):
    verify_sources()
    prepared_pin,request_pin,lock_pin=pin(prepared_path),pin(request_path),pin(lock_path)
    prepared,envelope,lock=read(prepared_path),read(request_path),read(lock_path)
    native.validate_flags(envelope)
    require(envelope["schema"]==native.ENVELOPE_SCHEMA and envelope["final_lock"]==lock_pin
            and lock["prepared_run"]==prepared_pin and prepared["schema"]=="filtered_DT3_C1_native_fitting_run_v1"
            and prepared["scope"]==lock["scope"]=="filtered_DT3_C1_full_cohort_fit" and lock["accepted"] is False
            and envelope["actual_native_measurements_required"] is True and envelope["remote_submissions"]==0,
            "One actual locked final circuit and prospective zero-DATA request required")
    intake(request_pin)
    request=envelope["native_request"];task=lock["task"]
    profile={name:lock["trial_profiles"]["finalist"][name] for name in ("parameters","class_gain_spec","head_sha256","physical_trial_identity")}
    native.validate_request(request,profile)
    require(all(envelope["source_pins"][i]["sha256"]==sha(envelope["source_pins"][i]["path"]) for i in range(len(envelope["source_pins"]))),
            "Locked zero-DATA scientific request source changed")
    clock=checked(lock["reference_lock"]);baseline=checked(lock["original_baseline_bank"])
    base=checked(baseline["registration"])["tasks"][task]
    require(request["filtered_target_sha256"]==lock["target_sha256"] and request["filtered_target_file_sha256"]==lock["target"]["sha256"]
            and request["paired_plan_sha256"]==lock["paired_plan"]["sha256"] and request["baseline_bank_sha256"]==lock["original_baseline_bank"]["sha256"]
            and request["base_bridge_sha256"]==lock["base_bridge_sha256"] and request["base_evidence_sha256"]==lock["base_evidence_sha256"]
            and request["registration"]==lock["registration"] and request["geometry_sha256"]==base["geometry"]["geometry_sha256"]
            and request["protocol_sha256"]==base["native_protocol"]["protocol_sha256"] and request["fixed_clock_sha256"]==lock["fixed_clock_sha256"]
            and clock["DT_offset_s"]==lock["DT_offset_s"] and clock["DT_slope"]==lock["DT_slope"]==1.,
            "Zero-DATA changed the original final input/target/readout/clock or geometry")
    return dict(prepared=prepared_pin,next_request=request_pin,history=lock["source_history"],target=lock["target"],task=task,
        request=request,lock=clock,baseline=baseline,base=base,final_lock=lock_pin,final=lock,profile=profile,envelope=envelope)


def expected_sources(base_repo,*,zero_DATA):
    """Reconstruct only the declared input overlay over approved core bytes."""
    sources={name:(Path(base_repo)/name).read_bytes() for name in adaptive.PHYSICS if name!="tools/filtered_wang_native.py"}
    support=adaptive.load_file("filtered_wang_native.py")
    wrapper=native if zero_DATA else support
    sources["tools/final_wang_kaggle_gpu.py"]=wrapper.worker_overlay(sources["tools/final_wang_kaggle_gpu.py"].decode()).encode()
    sources["tools/staged_wang_native_runner.py"]=wrapper.staged_overlay(sources["tools/staged_wang_native_runner.py"].decode()).encode()
    sources["tools/filtered_wang_native.py"]=(HERE/"filtered_wang_native.py").read_bytes()
    return sources


def verify_physics(ctx,audit,base_repo,*,uploaded=None,expected_physics=None):
    """Bind numerical sources to actual qualifying R3 and approved zero hook."""
    original=checked(ctx["final"]["qualifying_R3_bank"])
    source_doc=checked(original["deployment"])
    require(source_doc["original_payload"]["sha256"]==ctx["base"]["capsule"]["sha256"],"Locked R3 used another native source capsule")
    actual_visual=audit.verified_uploaded_overlay(source_doc)
    require(adaptive.physics_hashes(actual_visual)==adaptive.physics_hashes(expected_sources(base_repo,zero_DATA=False)),
            "Qualifying R3 physics differs from the approved unchanged visual core")
    expected=adaptive.physics_hashes(expected_sources(base_repo,zero_DATA=True))
    if expected_physics is not None:
        require(expected_physics==expected,"Prepared zero-DATA changed more than the declared sensory-input overlay")
    if uploaded is not None:
        require(adaptive.physics_hashes(uploaded)==expected,"Uploaded zero-DATA numerical sources differ from the approved input-only overlay")
        helpers=("filtered_wang_native.py","intrinsic_filtered_wang_native.py","adaptive_filtered_wang_hosted_entry.py",
                 "zero_sensory_wang_native.py","zero_sensory_wang_hosted_entry.py")
        # Reject even unused extra source overrides: the frozen capsule supplies
        # all other numerical imports, including sensory/background generators.
        from_names=set(adaptive.modules(base_repo)[0].NATIVE_FILES)
        allowed=from_names|{"tools/"+name for name in helpers}|{"base_job.json","paired_plan.json","accuracy_dt_native_request.json","adaptive_execution_binding.json"}
        require(set(uploaded)==allowed,"Undeclared native source or cache override in zero-DATA package")
        for name in helpers:
            require(uploaded["tools/"+name]==(HERE/name).read_bytes(),"Zero-DATA portable source changed: "+name)
        require(uploaded["tools/accuracy_dt_wang_hosted_entry.py"]==b"from tools.zero_sensory_wang_hosted_entry import run\n",
                "Zero-DATA native entry was replaced")
        for name in from_names-set(adaptive.PHYSICS)-{"tools/accuracy_dt_wang_hosted_entry.py"}:
            require(uploaded[name]==(Path(base_repo)/name).read_bytes(),"Undeclared native transport change: "+name)
    return expected


def no_cache(ctx,owner,parent_banks,expected_physics,audit,support):
    require(not parent_banks,"No visual or technical fixture parent can supply zero-DATA; current executor is fresh-only")
    verify_physics(ctx,audit,Path(audit.__file__).resolve().parents[1],expected_physics=expected_physics)
    return dict(schema="wang_accuracy_dt_native_cache_v1",native_request_sha256=hashlib.sha256(encoded(ctx["request"])).hexdigest(),
        target_sha256=ctx["request"]["filtered_target_sha256"],physics_source_sha256=expected_physics,physical_prefixes={},parents=[]),[]


def prepare_function():
    source=inspect.getsource(adaptive.prepare)
    source=intrinsic.transformed(source,{
        'support.worker_overlay(':'native.worker_overlay(',
        'support.staged_overlay(':'native.staged_overlay(',
        'overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.adaptive_filtered_wang_hosted_entry import run\\n"':
            'overlays["tools/zero_sensory_wang_native.py"] = (HERE/"zero_sensory_wang_native.py").read_bytes()\n'
            '    overlays["tools/intrinsic_filtered_wang_native.py"] = (HERE/"intrinsic_filtered_wang_native.py").read_bytes()\n'
            '    overlays["tools/zero_sensory_wang_hosted_entry.py"] = (HERE/"zero_sensory_wang_hosted_entry.py").read_bytes()\n'
            '    overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.zero_sensory_wang_hosted_entry import run\\n"',
        '"-adaptive-class-"':'"-zero-DATA-R10-"',
        'schema="adaptive_filtered_wang_execution_binding_v1"':'schema=native.BINDING_SCHEMA',
        'overlays["adaptive_execution_binding.json"] = encoded(binding)':
            'binding.update(**{name:request[name] for name in native.FIELDS}, finalist_profile=ctx["profile"], **native.flags())\n'
            '    overlays["adaptive_execution_binding.json"] = encoded(binding)',
        'adaptive_next_request=ctx["next_request"]':'zero_sensory_request=ctx["next_request"]',
        'schema="adaptive_filtered_wang_local_preparation_v1"':'schema="zero_sensory_wang_local_preparation_v1"',
        'cache_parent_ancestry=ancestry, execution_binding=binding, storage=budget,':
            'cache_parent_ancestry=ancestry, execution_binding=binding, storage=budget, final_lock=ctx["final_lock"],\n'
            '        no_image_protocol=ctx["final"]["no_image_protocol"], independent_method_review=ctx["envelope"]["independent_method_review"], **native.flags(),',
        '(*FROZEN, "adaptive_filtered_wang_gpu.py", "adaptive_filtered_wang_hosted_entry.py")':
            '(*FROZEN, *intrinsic.FROZEN_ADAPTIVE, *SEALED, "intrinsic_filtered_wang_native.py", "zero_sensory_wang_native.py", "zero_sensory_wang_hosted_entry.py", "zero_sensory_wang_gpu.py", "score_zero_sensory_wang.py")',
    })
    namespace=dict(adaptive.__dict__,__file__=__file__,native=native,intrinsic=intrinsic,SEALED=SEALED,context=context,
        select_cache=no_cache,storage_forecast=intrinsic.storage_forecast)
    exec(compile(source,__file__+"::zero_DATA_prepare","exec"),namespace)
    return namespace["prepare"],source


def prepare(base_repo,final_lock,control_request,output,account,*,active_deployments=()):
    verify_sources()
    lock=read(final_lock)
    return prepare_function()[0](base_repo,lock["prepared_run"]["path"],control_request,final_lock,output,account,
        parent_banks=(),active_deployments=active_deployments)


def verify_input_metadata(proof,raw,spec,kind):
    """Extra zero-DATA proof; the approved raw verifier checks schedules/rates."""
    import numpy as np
    require(proof["class_gain_spec"]==spec and np.array_equal(raw["class_log_gains"],spec["class_log_gains"])
            and np.array_equal(raw["class_multipliers"],spec["multipliers"]),"Locked class-strength metadata changed")
    require(kind in ("data","control"),"Only DATA and nominal control proofs belong to this trial")
    if kind=="data":
        require(proof["input_role"]==native.ROLE and proof["zero_evidence_identity_sha256"]==native.EVIDENCE_IDENTITY
                and raw["zero_sensory_DATA"].shape==() and bool(raw["zero_sensory_DATA"]) is True
                and str(raw["zero_evidence_identity"])==native.EVIDENCE_IDENTITY
                and raw["input_evidence"].dtype==np.float64 and not raw["input_evidence"].any(),
                "All actual DATA input evidence must be zero; image/20-slot fixtures are ineligible")
    else:
        require(proof["input_role"]=="nominal_technical_fixture" and proof["zero_evidence_identity_sha256"] is None
                and raw["zero_sensory_DATA"].shape==() and not bool(raw["zero_sensory_DATA"])
                and str(raw["zero_evidence_identity"])=="","Nominal control was incorrectly ablated/reclassified")
    require(type(proof["native_start"]) in (int,float) and type(proof["native_end"]) in (int,float)
            and np.isfinite([proof["native_start"],proof["native_end"]]).all()
            and proof["native_end"]>=proof["native_start"],"Actual finite native device interval required")
    return proof["native_end"]-proof["native_start"]


def collect(base_repo,deployment,inventory_path,output):
    """Independent raw DATA/transport/controls verifier; no endpoint fantasies."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    from behavioral.research.final_wang_native import load_archive
    deploy,audit=adaptive.modules(base_repo)
    output=Path(output).resolve();require(not output.exists(),"Preserve existing zero-DATA review attempt")
    sealed=read(deployment);remote=audit.read_deployment(sealed)["remote"]
    preparation=read(Path(deployment).with_name("local_preparation.json"))
    ctx=context(preparation["prepared_run"]["path"],sealed["zero_sensory_request"]["path"],preparation["final_lock"]["path"],None)
    require(sealed["request"]==ctx["request"] and ctx["request"]["no_image_protocol_sha256"]==preparation["no_image_protocol"]["sha256"],
            "Zero-DATA package/request lost original final identity")
    require(sealed["original_payload"]["sha256"]==ctx["base"]["capsule"]["sha256"]
            and sealed["preflight"]==checked(ctx["baseline"]["requests"])["preflight"]
            and sealed["plan"]["sha256"]==ctx["final"]["paired_plan"]["sha256"],
            "Zero-DATA changed the locked source capsule, technical input or physical schedule")
    archive,inventory_pin=audit.complete_inventory(inventory_path,Path(deployment).parent,remote)
    uploaded=audit.verified_uploaded_overlay(sealed)
    verify_physics(ctx,audit,base_repo,uploaded=uploaded)
    for name in ("zero_sensory_wang_native.py","zero_sensory_wang_hosted_entry.py","intrinsic_filtered_wang_native.py","filtered_wang_native.py"):
        require(uploaded["tools/"+name]==(HERE/name).read_bytes(),"Zero-DATA uploaded source changed: "+name)
    adaptive._check_collected_package(sealed,uploaded,archive)
    binding=json.loads(uploaded["adaptive_execution_binding.json"])
    extra=native.identity_extra(ctx["request"],binding)
    identity=read(archive.verified["wang_fit/source_identity.json"])
    expected=dict(schema="filtered_wang_native_identity_v1",task=ctx["task"],package_sha256=sealed["package_sha256"],
        request_sha256=sealed["request_content_sha256"],phase="all",full_images=540 if ctx["task"]=="3class" else 720,**extra)
    stage=read(archive.verified["wang_fit/stage_result.json"]);published=read(archive.verified["wang_fit/native_stage_measurements.json"])
    require(identity==expected and stage["identity"]==identity and stage["accepted"] is False and stage["recommended"] is None
            and stage["status"]=="native_stage_measured" and stage["input_role"]==native.ROLE
            and stage["measurements_sha256"]==archive.files["wang_fit/native_stage_measurements.json"]["sha256"]
            and stage["trials"]==["zero-sensory-DATA"]==list(published),"Completed actual zero-DATA source/measurements are required")
    registration,job,plan,original_evidence,gain=audit.archived_inputs(sealed["preflight"]["path"],ctx["task"],sealed["plan"])
    support=adaptive.load_file("filtered_wang_native.py")
    gpu=audit.gpu;original_batch,original_trial,original_scan=gpu.batch_identity,gpu.trial_identity,audit.scan_identity
    spec=ctx["profile"]["class_gain_spec"];zero=support.zero_gain_spec(int(ctx["task"][0]))
    gpu.batch_identity=lambda mode,*a,**k:native.zero_data_identity(support.gain_identity(original_batch(mode,*a,**k),zero if mode=="anchor" else spec,mode=mode),mode=mode)
    gpu.trial_identity=lambda *a,**k:native.zero_data_identity(support.gain_identity(original_trial(*a,**k),spec))
    audit.scan_identity=lambda *a,**k:native.zero_data_identity(support.gain_identity(original_scan(*a,**k),spec))
    try:
        output.mkdir(parents=True)
        with threadpool_limits(limits=1):
            approvals=audit.sized.audit_seed_replay(archive,job,plan,original_evidence,gain,audit.verified_kinetic_sources(uploaded),
                required_seeds={plan["repeats"][repeat]["seed"] for repeat in native.REPEATS})
            trial=ctx["request"]["trials"][0]
            physical,protocols,arms=audit.verify_trial(archive,approvals,trial["parameters"],tuple(native.REPEATS),"all",[25.],job,plan,np.zeros_like(original_evidence),gain)
            arm=arms[25.]
            require(physical==ctx["request"]["zero_physical_trial_identity"] and all(row["eligible"] for row in arm["controls"]),
                    "Full actual zero-DATA and all nominal controls required")
            rows=audit.verify_rows(arm["outputs"],arm["streams"],job["geometry"],tuple(native.REPEATS))
            audit.verify_producer_summary(published,25.,arm,physical,trial["id"],trial["parameters"],protocols[25.],tuple(native.REPEATS),"all",list(range(expected["full_images"])),job["geometry"],plan)
            require(published[trial["id"]]["input_role"]==native.ROLE and published[trial["id"]]["zero_evidence_identity_sha256"]==native.EVIDENCE_IDENTITY,
                    "Technical fixtures are not behavioral DATA")
            seconds=0.;data_count=0;control_count=0
            for repeat in native.REPEATS:
                prefix=f"wang_fit/native/trials/{physical}/repeat-{repeat:02d}/"
                required={prefix+f"batch-{index:04d}/verified.json":"data" for index in range(len(plan["repeats"][repeat]["batches"]))}
                required.update({prefix+f"control-{index}/verified.json":"control" for index in range(2)})
                require({name for name in archive.verified if name.startswith(prefix) and name.endswith("/verified.json")}==set(required),
                        "Every full-schedule DATA and both control proofs are required")
                for name,kind in required.items():
                    proof=read(archive.verified[name]);raw=load_archive(archive.verified[name.removesuffix("verified.json")+proof["activity"]])
                    seconds+=verify_input_metadata(proof,raw,spec,kind)
                    if kind=="data":
                        data_count+=1
                    else:
                        control_count+=1
    finally:
        gpu.batch_identity,gpu.trial_identity,audit.scan_identity=original_batch,original_trial,original_scan
    require(pin(inventory_pin["path"])==inventory_pin,"Control inventory changed during raw review")
    endpoints=write_json_new(output/"endpoints_000.json",rows)
    validation=dict(schema=native.VALIDATION_SCHEMA,trial="zero-sensory-DATA",physical_trial_identity=physical,source_identity=identity,inventory=inventory_pin,
        intrinsic_parameters=trial["parameters"],class_gain_spec=spec,**{name:ctx["request"][name] for name in native.FIELDS},
        all_DATA_sensory_evidence_and_runtime_rates_zero=True,nominal_controls_and_original_anchors_preserved=True,fresh_technical_replay_passed=True,
        verified_DATA_proofs=data_count,verified_nominal_control_proofs=control_count,kinetic_and_dual_gpu_replay_passed=True,
        runtime_schedule_and_parameters_verified=True,strict_25_hz_redecoded=True,seed_slot_and_full_coverage_verified=True,
        actual_native_execution=True,synthetic=False,fantasy=False,**native.flags())
    validation_pin=write_json_new(output/"validation_000.json",validation)
    record=dict(task=ctx["task"],id="zero-sensory-DATA",intrinsic_parameters=trial["parameters"],class_gain_spec=spec,repeat_ids=list(native.REPEATS),
        physical_trial_identity=physical,input_role=native.ROLE,geometry_sha256=expected["geometry_sha256"],protocol_sha256=expected["protocol_sha256"],
        filtered_target_sha256=ctx["request"]["filtered_target_sha256"],native_validation=validation_pin,native_validation_sha256=validation_pin["sha256"],
        endpoints=endpoints,native_controls_eligible=True)
    cost=write_json_new(output/"cost_ledger.json",dict(schema="filtered_wang_actual_native_cost_v1",remote=remote,inventory=inventory_pin,
        authoritative_job_wall_seconds=None,wall_seconds_status="pending_authoritative_remote_runtime",native_device_seconds=seconds,
        native_device_seconds_scope="actual_zero_DATA_and_nominal_control_intervals_excludes_compilation_and_technical_replay",
        completed_full_corpus_trials=1,synthetic=False,fantasy=False))
    bank=dict(schema=native.BANK_SCHEMA,status="independently_verified_native_bank",final_lock=ctx["final_lock"],
        final_identity_sha256=ctx["request"]["final_identity_sha256"],zero_sensory_request=ctx["next_request"],no_image_protocol=ctx["final"]["no_image_protocol"],
        independent_method_review=ctx["envelope"]["independent_method_review"],records=[record],source=pin(__file__),source_identity=identity,
        inventory=inventory_pin,deployment=pin(deployment),cost_ledger=cost,raw_human_outcomes_used=False,remote_submissions=0,new_native_runs=0,**native.flags())
    write_json_new(output/"verified_bank.json",bank)
    return bank


def write_json_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write("\n")
    return pin(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base-repo","output"):parser.add_argument("--"+name,type=Path,required=True)
    for name in ("final-lock","control-request","collect","inventory"):parser.add_argument("--"+name,type=Path)
    parser.add_argument("--account",choices=legacy.ACCOUNTS);parser.add_argument("--active-deployment",type=Path,action="append",default=[])
    args=parser.parse_args()
    if args.collect:
        require(args.inventory is not None,"Exact complete control inventory required")
        result=collect(args.base_repo,args.collect,args.inventory,args.output)
    else:
        require(args.final_lock and args.control_request and args.account,"Final lock, zero-DATA request and owner required")
        result=prepare(args.base_repo,args.final_lock,args.control_request,args.output,args.account,active_deployments=args.active_deployment)
    print(json.dumps(result))


if __name__=="__main__":main()
