"""Local requests and paired reports for the registered zero-sensory DATA arm.

This is a causal input ablation at one final locked native circuit. Missing
unique decisions produce undefined DT/J; they never become measured penalties.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import final_native_r10_wang as final
from tools import final_native_r10_contract as final_contract
from tools import zero_sensory_wang_native as native

require,checked,pin,write_new,digest=final.require,final.checked,final.pin,final.write_new,final.digest
_load=final._load
METHOD_REVIEW=Path("C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project/output/filtered_wang_fit_20261118_01/zero_sensory_control_independent_method_review_01.json")
METHOD_REVIEW_SHA256="4cfe32ce1d7f71b507fb6be6997b393cc91e56c98d18f7eae1f02607dcdfe9b1"


def method_review():
    receipt,value=_load(METHOD_REVIEW)
    require(receipt["sha256"]==METHOD_REVIEW_SHA256 and value["schema"]=="independent_zero_sensory_behavioral_control_method_review_v1"
            and value["status"]=="PASS_PROSPECTIVE_METHOD_ONLY" and value["registration"]["sha256"]==native.PROTOCOL_SHA256,
            "Exact independent prospective zero-DATA method review required")
    return receipt


def _envelope(lock_pin,lock,review_pin):
    profile=final_contract.portable_profiles(lock["trial_profiles"])["finalist"]
    body=dict(lock["native_template"],schema=native.REQUEST_SCHEMA,final_lock_sha256=lock_pin["sha256"],
        final_identity_sha256=lock["final_identity_sha256"],no_image_protocol_sha256=native.PROTOCOL_SHA256,
        zero_evidence_identity_sha256=native.EVIDENCE_IDENTITY,zero_physical_trial_identity=native.zero_data_identity(profile["physical_trial_identity"]),
        geometry_sha256=lock["geometry"]["geometry_sha256"],protocol_sha256=lock["native_protocol"]["protocol_sha256"],
        fixed_clock_sha256=lock["fixed_clock_sha256"],**native.flags())
    body["trials"]=[dict(id="zero-sensory-DATA",parameters=profile["parameters"],class_gain_spec=profile["class_gain_spec"],
        repeat_ids=list(native.REPEATS),threshold_hz=25.,thresholds_hz=[25.])]
    native.validate_request(body,profile)
    return dict(schema=native.ENVELOPE_SCHEMA,task=lock["task"],scope=lock["scope"],final_lock=lock_pin,
        final_identity_sha256=lock["final_identity_sha256"],no_image_protocol=lock["no_image_protocol"],independent_method_review=review_pin,
        target_sha256=lock["target_sha256"],native_request=body,actual_native_measurements_required=True,
        remote_submissions=0,source_pins=[pin(__file__),pin(native.__file__),pin(final.__file__)],**native.flags())


def request(final_lock,output):
    lock_pin,lock,target,registry=final._read_final_lock(final_lock)
    review=method_review()
    return write_new(Path(output)/"zero_sensory_request.json",_envelope(lock_pin,lock,review))


def read_request(value):
    receipt,envelope=_load(value)
    lock_pin,lock,target,registry=final._read_final_lock(envelope["final_lock"])
    require(envelope==_envelope(lock_pin,lock,method_review()),"Zero-DATA request changed its final circuit/input/protocol/method/target identity")
    return receipt,envelope,lock_pin,lock,target,registry


def verify_control_bank(bank,final_lock):
    """Read an independently raw-verified complete zero-DATA collector bank."""
    lock_pin,lock,target,registry=final._read_final_lock(final_lock)
    receipt,value=_load(bank)
    native.validate_flags(value)
    require(value["schema"]==native.BANK_SCHEMA and value["status"]=="independently_verified_native_bank"
            and value["final_lock"]["sha256"]==lock_pin["sha256"] and value["final_identity_sha256"]==lock["final_identity_sha256"]
            and value["no_image_protocol"]["sha256"]==native.PROTOCOL_SHA256 and value["independent_method_review"]==method_review()
            and value["raw_human_outcomes_used"] is False,"An actual full locked zero-sensory DATA bank is required")
    source=value["source"]
    require(Path(source["path"]).resolve()==ROOT/"tools/zero_sensory_wang_gpu.py" and pin(source["path"])["sha256"]==source["sha256"],
            "Independent zero-DATA collector source changed")
    request_pin,envelope,rp,reference,_,_=read_request(value["zero_sensory_request"])
    require(rp==lock_pin,"Control bank refers to another final lock")
    deployment,inventory=checked(value["deployment"]),checked(value["inventory"])
    body=envelope["native_request"]
    require(deployment["request"]==body and deployment["request_content_sha256"]==digest(body)
            and deployment["status"]=="exact_private_v1" and inventory["backup_complete"] is True
            and inventory["status"]=="backed_up" and inventory["session_status"].upper()=="COMPLETE"
            and inventory["ref"]==deployment["job"]["kernel_slug"] and inventory["version_number"]==deployment["submission"]["version_number"]==1,
            "Exact complete private zero-DATA deployment/request/inventory required")
    attestation=final._read_json(Path(value["deployment"]["path"]).with_name("official_start_attestation.json"))
    require(attestation["ref"]==inventory["ref"] and attestation["version_number"]==1 and attestation["is_private"] is True
            and attestation["machine_shape"]=="NvidiaTeslaT4" and attestation["source_fingerprint"]==deployment["source_fingerprint"],
            "Exact official zero-DATA source attestation required")
    identity=value["source_identity"]
    native.validate_flags(identity)
    require(identity["schema"]=="filtered_wang_native_identity_v1" and identity["executor_schema"]==native.BINDING_SCHEMA
            and identity["task"]==lock["task"] and identity["phase"]=="all" and identity["full_images"]==len(target["image_ids"])
            and identity["request_sha256"]==deployment["request_content_sha256"] and identity["package_sha256"]==deployment["package_sha256"]
            and all(identity[name]==body[name] for name in native.FIELDS)
            and identity["finalist_profile"]==final_contract.portable_profiles(lock["trial_profiles"])["finalist"],
            "Actual zero-DATA execution identity differs from final image circuit")
    require(len(value["records"])==1,"One actual zero-DATA physical arm required")
    record=value["records"][0];profile=identity["finalist_profile"]
    require(record["id"]=="zero-sensory-DATA" and record["task"]==lock["task"] and record["repeat_ids"]==native.REPEATS
            and record["intrinsic_parameters"]==profile["parameters"] and record["class_gain_spec"]==profile["class_gain_spec"]
            and record["physical_trial_identity"]==body["zero_physical_trial_identity"]
            and record["filtered_target_sha256"]==lock["target_sha256"]
            and record["geometry_sha256"]==lock["geometry"]["geometry_sha256"] and record["protocol_sha256"]==lock["native_protocol"]["protocol_sha256"]
            and record["input_role"]==native.ROLE and record["native_controls_eligible"] is True,
            "A visual arm or technical fixture cannot be relabeled as no-image DATA")
    validation=checked(record["native_validation"])
    native.validate_flags(validation)
    require(record["native_validation_sha256"]==record["native_validation"]["sha256"]
            and validation["schema"]==native.VALIDATION_SCHEMA and validation["source_identity"]==identity
            and validation["trial"]==record["id"] and validation["physical_trial_identity"]==record["physical_trial_identity"]
            and validation["intrinsic_parameters"]==profile["parameters"] and validation["class_gain_spec"]==profile["class_gain_spec"]
            and all(validation[name]==body[name] for name in native.FIELDS)
            and validation["inventory"]["sha256"]==value["inventory"]["sha256"]
            and validation["all_DATA_sensory_evidence_and_runtime_rates_zero"] is True
            and validation["nominal_controls_and_original_anchors_preserved"] is True
            and validation["fresh_technical_replay_passed"] is True
            and validation["verified_DATA_proofs"]==len(target["image_ids"])//20*10
            and validation["verified_nominal_control_proofs"]==20
            and all(validation.get(name) is True for name in final.CONTROL_FLAGS)
            and validation["synthetic"] is False and validation["fantasy"] is False,
            "Actual raw zero evidence, transported schedule, all DATA/control proofs and fresh gates are required")
    rows=checked(record["endpoints"])
    design=final._coverage(rows,lock,target,checked(lock["paired_plan"]))
    cost=final.strict.bridge_advance._cost(value,inventory)
    return dict(lock_pin=lock_pin,lock=lock,target=target,registry=registry,bank_pin=receipt,bank=value,
        record=dict(record,rows=rows),rows=rows,sampling_design=design,cost=cost)


def _stats(values):
    require(values and all(value is None or isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value) for value in values),
            "Actual finite-or-undefined paired metrics required")
    defined=sum(value is not None for value in values)
    complete=defined==len(values)
    variance=statistics.variance(values) if complete and len(values)>1 else None
    return dict(values=list(values),defined_repeat_count=defined,total_repeats=len(values),complete=complete,
        mean=statistics.fmean(values) if complete else None,SD=math.sqrt(variance) if variance is not None else None,
        SEM=math.sqrt(variance/len(values)) if variance is not None else None)


def score_pair(target,image_rows,control_rows,offset):
    """Pure paired raw-outcome report; no finite DT/J is fabricated."""
    image=final.score_native(target,image_rows,offset,reference_rows=control_rows)
    control=final.score_native(target,control_rows,offset,reference_rows=image_rows)
    require(image["repeats"]==control["repeats"]==native.REPEATS,"Complete actual paired R10 required")
    designs={name:final.sampling.describe(rows,expected_image_ids=target["image_ids"],expected_repeat_ids=native.REPEATS)
             for name,rows in (("image",image_rows),("zero_sensory_DATA",control_rows))}
    require(all(value["complete_endpoint_coverage"] and value["all_images_have_distinct_actual_streams_across_repeats"] for value in designs.values()),
            "Every image schedule label needs ten actual distinct streams")
    names=("accuracy_mae","DT_mean_mae_s","choice_jsd","max_response_bias","tie_fraction","timeout_fraction","J")
    def metric(score,name):
        return (score["objective"]["J"] if score["objective"] is not None else None) if name=="J" else score["metrics"][name]
    per_repeat=[]
    for repeat in native.REPEATS:
        left=[row for row in image_rows if row["repeat"]==repeat];right=[row for row in control_rows if row["repeat"]==repeat]
        lscore=final.score_native(target,left,offset,reference_rows=right);rscore=final.score_native(target,right,offset,reference_rows=left)
        delta={name:(None if metric(lscore,name) is None or metric(rscore,name) is None else metric(lscore,name)-metric(rscore,name)) for name in names}
        per_repeat.append(dict(repeat=repeat,image=lscore,zero_sensory_DATA=rscore,image_minus_control=delta))
    aggregate={name:(None if metric(image,name) is None or metric(control,name) is None else metric(image,name)-metric(control,name)) for name in names}
    return dict(schema="paired_locked_native_zero_sensory_DATA_report_v1",task=target["task"],target_sha256=target["target_sha256"],
        image=image,zero_sensory_DATA=control,aggregate_image_minus_control=aggregate,
        paired_metric_deltas={name:_stats([row["image_minus_control"][name] for row in per_repeat]) for name in names},per_repeat=per_repeat,
        J_comparison_defined=image["objective"] is not None and control["objective"] is not None,
        control_DT_undefined=control["metrics"]["DT_mean_mae_s"] is None,control_J_undefined=control["objective"] is None,
        undefined_DT_or_J_is_missing_unique_decision_prediction_failure=control["objective"] is None,
        no_imputation_or_measured_numeric_penalty=True,sampling_design=designs,
        scheduled_image_paths=len(control_rows),actual_control_stream_bank_size=designs["zero_sensory_DATA"]["unique_seedslot_stream_bank_size"],
        schedule_labels_are_independent_blank_images=False,technical_fixture_is_behavioral_DATA=False,
        new_C_or_HH_acceptance_threshold=False,confidence_scored=False,accepted=False,requires_independent_review=True)


def compare(final_bank,control_bank,final_lock,output):
    images=final.verify_final_bank(final_bank,final_lock)
    control=verify_control_bank(control_bank,final_lock)
    require(images["lock_pin"]==control["lock_pin"],"Image and no-image arms must share one exact final identity")
    report=score_pair(images["target"],images["records"][images["role_map"]["finalist"]]["rows"],control["rows"],images["lock"]["DT_offset_s"])
    report.update(final_lock=images["lock_pin"],image_bank=images["bank_pin"],control_bank=control["bank_pin"],
        no_image_protocol=images["lock"]["no_image_protocol"],independent_method_review=method_review(),
        source_pins=[pin(__file__),pin(native.__file__),pin(final.__file__)],new_native_runs=0,remote_submissions=0)
    return write_new(Path(output)/"zero_sensory_comparison.json",report)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    creating=sub.add_parser("request");creating.add_argument("--final-lock",required=True,type=Path);creating.add_argument("--output",required=True,type=Path)
    reporting=sub.add_parser("compare")
    for name in ("final-lock","final-bank","control-bank","output"):reporting.add_argument("--"+name,required=True,type=Path)
    args=parser.parse_args()
    result=request(args.final_lock,args.output) if args.command=="request" else compare(args.final_bank,args.control_bank,args.final_lock,args.output)
    print(json.dumps(result))


if __name__=="__main__":main()
