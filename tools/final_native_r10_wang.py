"""Prospective final native R10 admission and review, never automatic acceptance.

Only an actual qualifying intrinsic R3 may identify one finalist. Original and
working theta0 references remain paired. The unavailable behavioral no-image
benchmark is explicitly incomplete; technical zero-input gates cannot fill it.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from tools import advance_intrinsic_filtered_wang as strict
from tools import exploratory_intrinsic_wang as exploratory
from tools import final_native_r10_contract as native

checked, pin, require, write_new, digest = strict.checked, strict.pin, strict.require, strict.write_new, strict.digest
score_native, sampling, local = strict.score_native, strict.sampling, strict.local
_load = strict._load
GUARDS = strict.GUARDS
R3_SCHEMA = "filtered_wang_final_R10_R3_admission_v1"
REVIEW_SCHEMA = "filtered_wang_final_R10_review_v1"
NO_IMAGE_PROTOCOL = ROOT/"research/FILTERED_NATIVE_NO_IMAGE_CONTROL_20261118.json"
NO_IMAGE_PROTOCOL_SHA256 = "39ab575ed4749102769a0375dbdf18616fabb6eb61ea85ebd96eed25bc3f1f3c"
SOURCE_SHA256 = {"advance_intrinsic_filtered_wang.py":"12d69316e2654d1ec7c84f282a53fe4ffd32c81fffbbf148f279e764e12c8299",
                "exploratory_intrinsic_wang.py":"632e4e36bfe82553a5fc9306d16c56c992c3a664f0d8905f23dc0b8acd43f7de"}
CONTROL_FLAGS = ("kinetic_and_dual_gpu_replay_passed", "runtime_schedule_and_parameters_verified",
    "strict_25_hz_redecoded", "seed_slot_and_full_coverage_verified", "actual_native_execution")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _no_image_protocol(prepared_pin,task):
    receipt,protocol = _load(NO_IMAGE_PROTOCOL)
    require(receipt["sha256"]==NO_IMAGE_PROTOCOL_SHA256
            and protocol["schema"]=="filtered_native_zero_sensory_behavioral_control_v1"
            and protocol["prepared"]["sha256"]==prepared_pin["sha256"]
            and protocol["tasks"][task]["image_count"]==(540 if task=="3class" else 720)
            and protocol["protocol"]["role"]=="zero_sensory_DATA_arm"
            and protocol["protocol"]["actual_repeats_per_image"]==10
            and protocol["scoring"]["new_confidence_or_acceptance_thresholds"] is False,
            "The prospective real no-image DATA protocol is required; technical fixtures cannot substitute")
    return receipt


def _source_pins():
    return [pin(path) for path in (__file__,native.__file__,strict.__file__,exploratory.__file__,
        strict.bridge_advance.__file__,strict.bridge_route.__file__,local.__file__,sampling.__file__,strict.bayes.__file__)]


def _checked_sources():
    for name,expected in SOURCE_SHA256.items():
        require(hashlib.sha256((ROOT/"tools"/name).read_bytes()).hexdigest()==expected,
                "Reviewed R3 admission source changed")


def _rows(profile):
    return checked(profile["source_endpoints"])


def _profile(record, bank_pin, base_bridge):
    require(record["repeat_ids"] == [0,1,2] and record["native_controls_eligible"] is True,
            "Every finalist/reference needs an actual validated R3 prefix")
    parameters = strict._circuit(record["intrinsic_parameters"])
    spec = record["class_gain_spec"]
    return dict(parameters=parameters,class_gain_spec=spec,
        head_sha256=strict._head(base_bridge,spec),physical_trial_identity=record["physical_trial_identity"],
        source_bank=bank_pin,source_record_id=record["id"],source_endpoints=record["endpoints"],
        source_validation=record["native_validation"],source_repeat_ids=[0,1,2])


def qualifying_review(target,candidate_rows,original_rows,working_rows,offset):
    """Unchanged paired mean+SEM guards and separate HH bounds on actual R3."""
    require(sorted({row["repeat"] for row in candidate_rows}) == [0,1,2], "Actual R3, not a planned or R1 score, is required")
    original = strict.paired_review(target,candidate_rows,original_rows,offset)
    working = strict.paired_review(target,candidate_rows,working_rows,offset)
    HH = all(value <= 1. for value in working["aggregate_candidate"]["objective"]["normalized"].values())
    passed = original["bridge_stage_qualified"] and working["bridge_stage_qualified"] and HH
    return dict(schema=R3_SCHEMA,task=target["task"],target_sha256=target["target_sha256"],
        original_reference=original,working_reference=working,both_HH_components_within_bounds=HH,
        intrinsic_R3_qualified_for_R10_confirmation=bool(passed),starting_head_qualification_changed=False,
        final_R10_passed=False,accepted=False,independent_final_review_required=True,
        behavioral_no_image_control_complete=False,
        behavioral_no_image_note="Technical background gates are not a behaviorally scored matched no-image benchmark.")


def authenticate_R3(prepared,advance):
    """Reauthenticate actual banks, scores, controls, clocks and both references."""
    _checked_sources()
    prepared_pin,prepared_doc = _load(prepared)
    advance_pin,doc = _load(advance)
    family = "exploratory_intrinsic" if doc.get("schema") == exploratory.STATE_SCHEMA else "strict_intrinsic"
    module = exploratory if family == "exploratory_intrinsic" else strict
    require(doc.get("schema") == module.STATE_SCHEMA and doc["scope"] == local.SCOPE
            and doc["accepted"] is False and doc["final_identity_locked"] is False and doc["remote_submissions"] == 0,
            "A current actual intrinsic R3 advance is required")
    reference_key = "working_reference" if family == "exploratory_intrinsic" else "bridge_lock"
    reference_pin,reference,target,registry = module._read_lock(doc[reference_key])
    require(reference["prepared_run"]["sha256"] == prepared_pin["sha256"], "Final R3 belongs to another target preparation")
    history_pin,history,collections = module._history(doc["actual_history"],reference_pin,reference,target,registry)
    require(doc.get("native_bank") and history["rounds"]
            and history["rounds"][-1]["native_bank"]["sha256"] == doc["native_bank"]["sha256"]
            and doc["decision"]["status"] == "actual_intrinsic_R3_within_HH_requires_independent_final_R10_confirmation"
            and doc["decision"].get("nominated_parameters"),
            "No actual qualifying intrinsic R3 nominee exists; an unqualified starting head cannot become a finalist")
    bank_pin = doc["native_bank"]
    collection = collections[bank_pin["sha256"]]
    candidate_matches = [row for row in collection["records"] if row["repeat_ids"] == [0,1,2]
        and row["parameters"] == doc["decision"]["nominated_parameters"] and any(row["coordinates"])]
    require(len(candidate_matches)==1,"One exact actual intrinsic R3 candidate is required")
    candidate = candidate_matches[0]
    bank = checked(bank_pin)
    raw_candidate = next(row for row in bank["records"] if row["id"] == candidate["id"])
    raw_working = bank["records"][0]
    working_rows = collection["records"][0]["rows"]
    original_bank_pin,raw_original = bank_pin,raw_working
    if family == "exploratory_intrinsic" or reference["mode"] == strict.R3_LOCK:
        source_bank_key = "working_reference_bank" if family == "exploratory_intrinsic" else "selected_reference_bank"
        original_endpoint_key = "original_R3_endpoints" if family == "exploratory_intrinsic" else "selected_R3_reference_endpoints"
        original_bank_pin = reference[source_bank_key]
        original_bank = checked(original_bank_pin)
        matches = [row for row in original_bank["records"]
            if row["endpoints"]["sha256"] == reference[original_endpoint_key]["sha256"]
            and row["class_gain_spec"] == native.zero_gain_spec(int(target["task"][0]))]
        require(len(matches)==1,"Actual original theta0 R3 reference is missing or ambiguous")
        raw_original = matches[0]
    profiles = {"reference-original":_profile(raw_original,original_bank_pin,reference["base_bridge_sha256"]),
                "reference-working":_profile(raw_working,bank_pin,reference["base_bridge_sha256"]),
                "finalist":_profile(raw_candidate,bank_pin,reference["base_bridge_sha256"])}
    original_rows = _rows(profiles["reference-original"])
    review = qualifying_review(target,candidate["rows"],original_rows,working_rows,reference["DT_offset_s"])
    require(review["intrinsic_R3_qualified_for_R10_confirmation"],
            "Actual R3 must pass all five paired/aggregate guards and separate HH bounds against BOTH references")
    source_review_pin = doc["decision"]["qualification"]
    stored = checked(source_review_pin)
    require(stored.get("eligible_for_final_R10_review") is True
            and stored["intrinsic_parameters"] == raw_candidate["intrinsic_parameters"],
            "The pinned source R3 qualification must nominate this exact physical circuit")
    if family == "strict_intrinsic":
        expected = deepcopy(review["working_reference"])
        expected.pop("schema"); expected.pop("bridge_stage_qualified")
        require(all(stored[name]==value for name,value in expected.items()),"Pinned R3 qualification differs from actual working-reference outcomes")
    else:
        expected = exploratory.review_promotion(target,candidate["rows"],original_rows,working_rows,reference["DT_offset_s"])
        expected.pop("schema"); expected.pop("dual_reference_R3_qualified")
        require(all(stored[name]==value for name,value in expected.items()),"Pinned exploratory R3 review lost its actual dual-reference qualification")
    role_map = dict(original_reference="reference-original",working_reference="reference-working",finalist="finalist")
    if native.profile_identity(profiles["reference-original"]) == native.profile_identity(profiles["reference-working"]):
        require(profiles["reference-original"]["physical_trial_identity"] == profiles["reference-working"]["physical_trial_identity"]
                and original_rows == working_rows,"Equal reference labels require proven identical actual physical streams")
        profiles.pop("reference-working")
        role_map["working_reference"] = "reference-original"
    return dict(prepared_pin=prepared_pin,prepared=prepared_doc,advance_pin=advance_pin,advance=doc,
        source_family=family,reference_pin=reference_pin,reference=reference,target=target,registry=registry,
        history_pin=history_pin,history=history,collection=collection,bank_pin=bank_pin,bank=bank,
        candidate=candidate,profiles=profiles,role_map=role_map,review=review,source_review=source_review_pin)


def _fixed_clock(reference):
    return digest(dict(reference_lock_sha256=reference["reference_lock"]["sha256"],
        target_sha256=reference["target_sha256"],DT_offset_s=reference["DT_offset_s"],DT_slope=reference["DT_slope"]))


def _identity(fields):
    return digest({name:fields[name] for name in ("task","target_sha256","fixed_clock_sha256","base_bridge_sha256",
        "base_evidence_sha256","geometry","native_protocol","paired_plan","finalist_parameters","finalist_class_gain_spec")})


def _native_common(bank):
    parent = checked(bank["deployment"])["request"]
    return {name:parent[name] for name in ("task","phase","registration","paired_plan_sha256",
        "filtered_target_sha256","filtered_target_file_sha256","base_bridge_sha256","base_evidence_sha256","baseline_bank_sha256","scope")}


def freeze_finalist(prepared,advance,output):
    """Write a new R10-only identity after actual R3; never execute or accept it."""
    auth = authenticate_R3(prepared,advance)
    reference,target = auth["reference"],auth["target"]
    no_image = _no_image_protocol(auth["prepared_pin"],target["task"])
    review_pin = write_new(Path(output)/"qualifying_R3_review.json",auth["review"])
    finalist = auth["profiles"]["finalist"]
    common = _native_common(auth["bank"])
    lock = dict(schema=native.LOCK_SCHEMA,task=target["task"],scope=local.SCOPE,prepared_run=auth["prepared_pin"],
        target=reference["target"],reference_lock=reference["reference_lock"],target_sha256=target["target_sha256"],
        DT_offset_s=reference["DT_offset_s"],DT_slope=1.,fixed_clock_sha256=_fixed_clock(reference),
        source_family=auth["source_family"],source_advance=auth["advance_pin"],source_history=auth["history_pin"],
        source_reference=auth["reference_pin"],qualifying_R3_bank=auth["bank_pin"],qualifying_R3_record_id=auth["candidate"]["id"],
        qualifying_R3_physical_identity=finalist["physical_trial_identity"],qualifying_R3_review=review_pin,
        original_R3_source_review=auth["source_review"],finalist_parameters=finalist["parameters"],
        finalist_class_gain_spec=finalist["class_gain_spec"],finalist_head_sha256=finalist["head_sha256"],
        geometry=reference["geometry"],native_protocol=reference["native_protocol"],paired_plan=reference["paired_plan"],
        registration=reference["registration"],original_baseline_bank=reference["original_baseline_bank"],
        base_bridge_sha256=reference["base_bridge_sha256"],base_evidence_sha256=reference["base_evidence_sha256"],
        role_map=auth["role_map"],trial_profiles=auth["profiles"],native_template=common,source_pins=_source_pins(),
        intrinsic_R3_qualified_for_R10_confirmation=True,starting_head_qualification_changed=False,
        final_R10_passed=False,behavioral_no_image_control_complete=False,
        behavioral_no_image_status="incomplete_no_registered_actual_behavioral_arm",
        technical_background_control_is_not_behavioral_superiority=True,**native.flags())
    lock["no_image_protocol"] = no_image
    lock["final_identity_sha256"] = _identity(lock)
    lock_pin = write_new(Path(output)/"final_lock.json",lock)
    envelope = request(lock_pin,lock)
    request_pin = write_new(Path(output)/"final_request.json",envelope)
    forecast = write_new(Path(output)/"output_forecast.json",output_forecast(lock))
    return write_new(Path(output)/"final_stage.json",dict(schema="filtered_wang_final_R10_preparation_result_v1",
        final_lock=lock_pin,final_request=request_pin,output_forecast=forecast,final_identity_sha256=lock["final_identity_sha256"],
        actual_native_R10_required=True,remote_submissions=0,**native.flags()))


def _read_final_lock(value):
    lock_pin,lock = _load(value)
    native.validate_flags(lock)
    require(lock["schema"]==native.LOCK_SCHEMA and lock["scope"]==local.SCOPE and lock["DT_slope"]==1.
            and lock["intrinsic_R3_qualified_for_R10_confirmation"] is True
            and lock["starting_head_qualification_changed"] is False and lock["behavioral_no_image_control_complete"] is False,
            "An actual qualifying intrinsic R3 lock is required; old unqualified working states are insufficient")
    require(lock["source_pins"]==_source_pins(),"Final admission method sources changed")
    for receipt in lock["source_pins"]:
        strict._source(receipt)
    auth = authenticate_R3(lock["prepared_run"],lock["source_advance"])
    require(lock["no_image_protocol"]==_no_image_protocol(auth["prepared_pin"],auth["target"]["task"]),
            "Required no-image DATA protocol changed")
    reference = auth["reference"]
    expected = dict(source_family=auth["source_family"],source_history=auth["history_pin"],source_reference=auth["reference_pin"],
        qualifying_R3_bank=auth["bank_pin"],qualifying_R3_record_id=auth["candidate"]["id"],
        qualifying_R3_physical_identity=auth["profiles"]["finalist"]["physical_trial_identity"],
        trial_profiles=auth["profiles"],role_map=auth["role_map"],target=reference["target"],reference_lock=reference["reference_lock"],
        target_sha256=auth["target"]["target_sha256"],DT_offset_s=reference["DT_offset_s"],DT_slope=1.,fixed_clock_sha256=_fixed_clock(reference),
        geometry=reference["geometry"],native_protocol=reference["native_protocol"],paired_plan=reference["paired_plan"],
        registration=reference["registration"],original_baseline_bank=reference["original_baseline_bank"],
        base_bridge_sha256=reference["base_bridge_sha256"],base_evidence_sha256=reference["base_evidence_sha256"],
        finalist_parameters=auth["profiles"]["finalist"]["parameters"],finalist_class_gain_spec=auth["profiles"]["finalist"]["class_gain_spec"],
        finalist_head_sha256=auth["profiles"]["finalist"]["head_sha256"],native_template=_native_common(auth["bank"]))
    require(all(lock[name]==value for name,value in expected.items()) and checked(lock["qualifying_R3_review"])==auth["review"]
            and lock["final_identity_sha256"]==_identity(lock),"Final identity, target, clock, references or actual R3 qualification changed")
    expected_native = request(lock_pin,lock)["native_request"]
    require(expected_native["filtered_target_sha256"]==auth["target"]["target_sha256"]
            and expected_native["filtered_target_file_sha256"]==reference["target"]["sha256"]
            and expected_native["paired_plan_sha256"]==reference["paired_plan"]["sha256"]
            and expected_native["baseline_bank_sha256"]==reference["original_baseline_bank"]["sha256"],
            "Final physical request lost its original target/file/plan ancestry")
    return lock_pin,lock,auth["target"],auth["registry"]


def request(lock_pin,lock):
    body = dict(lock["native_template"],schema=native.REQUEST_SCHEMA,final_lock_sha256=lock_pin["sha256"],
        final_identity_sha256=lock["final_identity_sha256"],qualifying_R3_bank_sha256=lock["qualifying_R3_bank"]["sha256"],
        qualifying_R3_review_sha256=lock["qualifying_R3_review"]["sha256"],geometry_sha256=lock["geometry"]["geometry_sha256"],
        protocol_sha256=lock["native_protocol"]["protocol_sha256"],fixed_clock_sha256=lock["fixed_clock_sha256"],
        no_image_protocol_sha256=lock["no_image_protocol"]["sha256"],
        role_map=lock["role_map"],**native.flags())
    order = ["reference-original"]+(["reference-working"] if "reference-working" in lock["trial_profiles"] else [])+["finalist"]
    body["trials"] = [dict(id=name,parameters=lock["trial_profiles"][name]["parameters"],
        class_gain_spec=lock["trial_profiles"][name]["class_gain_spec"],repeat_ids=list(native.REPEATS),threshold_hz=25.,thresholds_hz=[25.]) for name in order]
    native.validate_trials(body,lock["trial_profiles"],lock["role_map"])
    return dict(schema=native.ENVELOPE_SCHEMA,task=lock["task"],scope=local.SCOPE,final_lock=lock_pin,
        final_identity_sha256=lock["final_identity_sha256"],target_sha256=lock["target_sha256"],native_request=body,
        actual_native_measurements_required=True,remote_submissions=0,behavioral_no_image_control_complete=False,**native.flags())


def output_forecast(lock):
    """Conservative uncached output/work forecast; quota approval stays separate."""
    task,profiles = lock["task"],lock["trial_profiles"]
    images = 540 if task=="3class" else 720
    full_repeat_bytes = (13 if task=="3class" else 18)*2**20
    per_trial = {name:dict(role_aliases=[role for role,value in lock["role_map"].items() if value==name],
        actual_image_paths_required=images*10,data_batches=images//20*10,nominal_control_batches=20,
        conservative_uncached_data_and_control_output_bytes=int(1.5*10*full_repeat_bytes)) for name in profiles}
    technical = int(1.5*10*9*2**20)
    image_output = sum(row["conservative_uncached_data_and_control_output_bytes"] for row in per_trial.values())+technical
    no_image_output = int(1.5*10*full_repeat_bytes)+technical
    return dict(schema="filtered_wang_final_R10_conservative_forecast_v1",physical_trial_count=len(profiles),per_physical_trial=per_trial,
        total_data_batches=sum(row["data_batches"] for row in per_trial.values()),
        total_nominal_control_batches=sum(row["nominal_control_batches"] for row in per_trial.values()),
        technical_session_output_upper_bound_bytes=technical,
        conservative_uncached_output_bytes=image_output,
        forecast_basis="Registered 13/18 MiB per full native repeat, multiplied by1.5, plus conservative technical-session allowance; fresh storage preflight remains mandatory.",
        minimum_free_reserve_bytes=512*2**20,restored_cache_output_also_requires_backup=True,
        cache_savings_assumed=False,quota_seconds_available=None,authoritative_remaining_quota_must_be_checked=True,
        fresh_joint_active_output_reserve_and_private_source_preflight_required=True,future_execution_admitted=False,
        no_image_behavioral_arm_included=False,required_no_image_DATA_paths_not_yet_included=images*10,
        required_no_image_DATA_additional_output_reserve_bytes=no_image_output,
        image_and_required_no_image_total_output_reserve_bytes=image_output+no_image_output,
        accepted=False)


def _coverage(rows,lock,target,plan):
    design = sampling.describe(rows,expected_image_ids=target["image_ids"],expected_repeat_ids=native.REPEATS)
    require(design["complete_endpoint_coverage"] and design["all_images_have_distinct_actual_streams_across_repeats"],
            "Final R10 requires every image and ten distinct actual seed/slot streams")
    expected = {(rep,item["index"]):(plan["repeats"][rep]["seed"],slot)
        for rep in native.REPEATS for batch in plan["repeats"][rep]["batches"] for slot,item in enumerate(batch) if item is not None}
    for row in rows:
        require((row["native_seed"],row["slot"])==expected[row["repeat"],row["index"]]
                and row["geometry_sha256"]==lock["geometry"]["geometry_sha256"]
                and row["native_protocol_sha256"]==lock["native_protocol"]["protocol_sha256"]
                and row["total_neurons"]==lock["geometry"]["total_neurons"],"Final raw seed/slot/geometry/protocol differs from the registered physical plan")
    return design


def verify_final_bank(bank,final_lock):
    """Authenticate the final native collector's pins/identity/controls and rows."""
    lock_pin,lock,target,registry = _read_final_lock(final_lock)
    bank_pin,doc = _load(bank)
    native.validate_flags(doc)
    require(doc["schema"]==native.BANK_SCHEMA and doc["status"]=="independently_verified_native_bank"
            and doc["final_lock"]["sha256"]==lock_pin["sha256"] and doc["final_identity_sha256"]==lock["final_identity_sha256"]
            and doc["role_map"]==lock["role_map"] and doc["baseline_bank"]==lock["original_baseline_bank"]
            and doc["baseline_original_replay_passed"] is True
            and doc["raw_human_outcomes_used"] is False,"Verified final bank belongs to another identity or reference")
    source = doc["source"]
    require(Path(source["path"]).resolve()==ROOT/"tools/final_native_r10_gpu.py" and pin(source["path"])["sha256"]==source["sha256"],
            "Final bank requires its actual unchanged independent collector source")
    deployment,inventory = checked(doc["deployment"]),checked(doc["inventory"])
    require(inventory["backup_complete"] is True and inventory["status"]=="backed_up" and inventory["session_status"].upper()=="COMPLETE"
            and inventory["ref"]==deployment["job"]["kernel_slug"] and inventory["version_number"]==deployment["submission"]["version_number"]==1
            and deployment["status"]=="exact_private_v1","Complete exact private-v1 final native inventory required")
    envelope = checked(doc["final_request"])
    expected_request = request(lock_pin,lock)
    require(envelope==expected_request and deployment["request"]==envelope["native_request"]
            and digest(deployment["request"])==deployment["request_content_sha256"],"Measured R10 request changed a locked physical identity")
    attestation = _read_json(Path(doc["deployment"]["path"]).with_name("official_start_attestation.json"))
    require(attestation["ref"]==inventory["ref"] and attestation["version_number"]==1 and attestation["is_private"] is True
            and attestation["machine_shape"]=="NvidiaTeslaT4" and attestation["source_fingerprint"]==deployment["source_fingerprint"],
            "Exact official final source attestation required")
    identity = doc["source_identity"]
    native.validate_flags(identity)
    require(identity["schema"]=="filtered_wang_native_identity_v1" and identity["executor_schema"]==native.BINDING_SCHEMA
            and identity["task"]==lock["task"] and identity["phase"]=="all" and identity["full_images"]==len(target["image_ids"])
            and identity["package_sha256"]==deployment["package_sha256"] and identity["request_sha256"]==deployment["request_content_sha256"]
            and all(identity[name]==envelope["native_request"][name] for name in native.FIELDS)
            and identity["role_map"]==lock["role_map"] and identity["trial_profiles"]==native.portable_profiles(lock["trial_profiles"]),
            "Final native execution identity/geometry/source/target ancestry changed")
    require([record["id"] for record in doc["records"]]==[trial["id"] for trial in envelope["native_request"]["trials"]],
            "Exactly one native record per physical trial is required")
    plan,records = checked(lock["paired_plan"]),{}
    for record in doc["records"]:
        profile = lock["trial_profiles"][record["id"]]
        require(record["task"]==lock["task"] and record["repeat_ids"]==native.REPEATS
                and record["intrinsic_parameters"]==profile["parameters"] and record["class_gain_spec"]==profile["class_gain_spec"]
                and record["physical_trial_identity"]==profile["physical_trial_identity"]
                and record["native_controls_eligible"] is True and record["filtered_target_sha256"]==lock["target_sha256"]
                and record["geometry_sha256"]==lock["geometry"]["geometry_sha256"] and record["protocol_sha256"]==lock["native_protocol"]["protocol_sha256"],
                "Final physical record changed its parameters/head/target/readout")
        validation = checked(record["native_validation"])
        native.validate_flags(validation)
        require(record["native_validation_sha256"]==record["native_validation"]["sha256"]
                and validation["schema"]==native.VALIDATION_SCHEMA and validation["trial"]==record["id"]
                and validation["physical_trial_identity"]==record["physical_trial_identity"] and validation["source_identity"]==identity
                and validation["intrinsic_parameters"]==profile["parameters"] and validation["class_gain_spec"]==profile["class_gain_spec"]
                and all(validation[name]==envelope["native_request"][name] for name in native.FIELDS)
                and validation["inventory"]["sha256"]==doc["inventory"]["sha256"]
                and validation["qualifying_prefix_replay_passed"] is True and validation["qualifying_prefix_replay_repeat_ids"]==[0,1,2]
                and validation["fresh_technical_replay_passed"] is True
                and validation["verified_data_control_proof_count"]==(len(target["image_ids"])//20+2)*10
                and validation["synthetic"] is False and validation["fantasy"] is False
                and all(validation.get(flag) is True for flag in CONTROL_FLAGS),
                "Complete native controls, fresh technical replay and actual qualifying-prefix proof required")
        rows = checked(record["endpoints"])
        design = _coverage(rows,lock,target,plan)
        require([row for row in rows if row["repeat"] in (0,1,2)]==_rows(profile),
                "Final R10 must preserve every actual qualifying R3 prefix, never invent or relabel measurements")
        records[record["id"]] = dict(record,rows=rows,sampling_design=design)
    cost = strict.bridge_advance._cost(doc,inventory)
    return dict(lock_pin=lock_pin,lock=lock,target=target,registry=registry,bank_pin=bank_pin,bank=doc,
        records=records,role_map=lock["role_map"],cost=cost)


def review_final(bank,final_lock,output):
    result = verify_final_bank(bank,final_lock)
    lock,target,records,roles = result["lock"],result["target"],result["records"],result["role_map"]
    review = exploratory.review_promotion(target,records[roles["finalist"]]["rows"],records[roles["original_reference"]]["rows"],
        records[roles["working_reference"]]["rows"],lock["DT_offset_s"])
    review.update(schema=REVIEW_SCHEMA,final_lock=result["lock_pin"],native_bank=result["bank_pin"],
        final_identity_sha256=lock["final_identity_sha256"],native_R10_accuracy_DT_guards_passed=
            review["dual_reference_all_promotion_guards_passed"] and review["both_HH_components_within_bounds"],
        behavioral_no_image_control_complete=False,behavioral_no_image_superiority=None,
        behavioral_no_image_note="Incomplete: native zero-input technical gates are not the behavioral matched no-image benchmark.",
        all_final_requirements_satisfied=False,postlock_confidence_separate=True,independent_final_review_required=True,
        accepted=False,final_fit_accepted=False,mode=native.MODE)
    return write_new(Path(output)/"final_review.json",review)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    freezing = sub.add_parser("freeze")
    freezing.add_argument("--prepared",required=True,type=Path)
    freezing.add_argument("--advance",required=True,type=Path)
    freezing.add_argument("--output",required=True,type=Path)
    reviewing = sub.add_parser("review")
    reviewing.add_argument("--final-lock",required=True,type=Path)
    reviewing.add_argument("--bank",required=True,type=Path)
    reviewing.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    result = freeze_finalist(args.prepared,args.advance,args.output) if args.command=="freeze" else review_final(args.bank,args.final_lock,args.output)
    print(json.dumps(result))


if __name__=="__main__":
    main()
