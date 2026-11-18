"""Explicit zero-sensory DATA identities and checked native input overlays.

Only DATA sensory evidence is ablated. Nominal controls, anchors, recurrent and
background dynamics, parameters, clocks and decoder remain the native core.
"""
from __future__ import annotations

from tools.filtered_wang_native import require,digest,validate_gain_spec,worker_overlay as visual_worker_overlay,staged_overlay as visual_staged_overlay
from tools.intrinsic_filtered_wang_native import canonical_parameters

PROTOCOL_SHA256="39ab575ed4749102769a0375dbdf18616fabb6eb61ea85ebd96eed25bc3f1f3c"
MODE="locked_final_zero_sensory_DATA_R10"
ROLE="zero_sensory_DATA_arm"
REQUEST_SCHEMA="filtered_wang_zero_sensory_DATA_requests_v1"
BINDING_SCHEMA="filtered_wang_zero_sensory_DATA_execution_binding_v1"
BANK_SCHEMA="filtered_wang_verified_zero_sensory_DATA_bank_v1"
VALIDATION_SCHEMA="filtered_wang_zero_sensory_DATA_validation_v1"
ENVELOPE_SCHEMA="filtered_wang_zero_sensory_DATA_request_v1"
EVIDENCE_IDENTITY=digest(dict(schema="native_zero_sensory_after_frozen_class_strength_v1",protocol_sha256=PROTOCOL_SHA256,
    sensory_evidence="all rates zero after frozen/class strength transforms before sensory Poisson generation",nominal_controls_and_anchors_unchanged=True))
REPEATS=list(range(10))
FIELDS=("final_lock_sha256","final_identity_sha256","no_image_protocol_sha256","zero_evidence_identity_sha256",
        "zero_physical_trial_identity","geometry_sha256","protocol_sha256","fixed_clock_sha256")


def flags():
    return dict(mode=MODE,input_role=ROLE,accepted=False,technical_fixture_is_behavioral_DATA=False,
        schedule_labels_are_independent_blank_images=False,requires_independent_review=True)


def validate_flags(value):
    require(all(value.get(name)==expected for name,expected in flags().items())
            and value.get("accepted") is False and value.get("technical_fixture_is_behavioral_DATA") is False
            and value.get("schedule_labels_are_independent_blank_images") is False and value.get("requires_independent_review") is True,
            "Actual zero-sensory DATA cannot be replaced by visual/R3/technical fixtures or claimed independent blank images")


def zero_data_evidence(evidence):
    import numpy as np
    array=np.asarray(evidence)
    require(array.dtype==np.float64 and array.ndim==3 and array.shape[1]==30 and array.shape[2] in (3,4)
            and np.isfinite(array).all() and np.all(array>=0),"Frozen class-scaled float64 sensory evidence required")
    result=np.zeros_like(array)
    require(not result.any(),"Zero-sensory DATA must contain no added sensory input")
    return result


def zero_data_identity(base_identity,*,mode="data"):
    return digest(dict(schema="native_zero_sensory_DATA_identity_v1",base_visual_identity=base_identity,
        zero_evidence_identity_sha256=EVIDENCE_IDENTITY,no_image_protocol_sha256=PROTOCOL_SHA256)) if mode=="data" else base_identity


def validate_request(request,profile):
    validate_flags(request)
    task=request["task"]
    require(request["schema"]==REQUEST_SCHEMA and task in ("3class","4class") and request["phase"]=="all"
            and request["scope"]=="filtered_DT3_C1_full_cohort_fit" and request["no_image_protocol_sha256"]==PROTOCOL_SHA256
            and request["zero_evidence_identity_sha256"]==EVIDENCE_IDENTITY
            and request["zero_physical_trial_identity"]==zero_data_identity(profile["physical_trial_identity"]),
            "Locked zero-DATA input/physical identity or task/clock scope changed")
    require(len(request["trials"])==1,"Exactly one fixed final-circuit zero-DATA arm required")
    trial=request["trials"][0]
    require(set(trial)=={"id","parameters","class_gain_spec","repeat_ids","threshold_hz","thresholds_hz"}
            and trial["id"]=="zero-sensory-DATA" and trial["parameters"]==profile["parameters"]
            and trial["class_gain_spec"]==profile["class_gain_spec"]
            and all(type(repeat) is int for repeat in trial["repeat_ids"]) and trial["repeat_ids"]==REPEATS
            and trial["threshold_hz"]==25. and trial["thresholds_hz"]==[25.],
            "Zero-DATA must use actual full R10, the locked circuit/head and unchanged strict25Hz decoder")
    canonical_parameters(trial["parameters"],profile["parameters"])
    validate_gain_spec(trial["class_gain_spec"],int(task[0]))
    require(all(isinstance(request.get(name),str) and len(request[name])==64 for name in FIELDS),"Complete locked control ancestry required")
    return list(REPEATS)


def identity_extra(request,binding):
    validate_flags(binding)
    validate_request(request,binding["finalist_profile"])
    require(binding["schema"]==BINDING_SCHEMA and all(binding[name]==request[name] for name in FIELDS),
            "Zero-DATA execution lost final parameters/input/clock ancestry")
    return dict(executor_schema=BINDING_SCHEMA,**{name:request[name] for name in FIELDS},
        finalist_profile=binding["finalist_profile"],**flags())


def _replace(source,old,new,*,count=1):
    require(source.count(old)==count,"Reviewed zero-DATA overlay boundary changed: "+old[:80])
    return source.replace(old,new)


def worker_overlay(source):
    source=visual_worker_overlay(source)
    source=_replace(source,'def digest(value):','from tools.zero_sensory_wang_native import (zero_data_evidence, zero_data_identity, EVIDENCE_IDENTITY, ROLE)\n\n\ndef digest(value):')
    source=_replace(source,'        key = gain_identity(batch_identity(mode, values, parameters.to_dict(), seed, selected_slots, geometry, protocol), class_gain_spec, mode=mode)',
        '        key = zero_data_identity(gain_identity(batch_identity(mode, values, parameters.to_dict(), seed, selected_slots, geometry, protocol), class_gain_spec, mode=mode), mode=mode)')
    source=_replace(source,'            evidence = scale_data_evidence(evidence, class_gain_spec)',
        '            evidence = scale_data_evidence(evidence, class_gain_spec)\n            evidence = zero_data_evidence(evidence)')
    source=_replace(source,'                            class_log_gains=np.asarray(class_gain_spec["class_log_gains"]),',
        '                            zero_sensory_DATA=np.asarray(mode == "data"),\n'
        '                            zero_evidence_identity=np.asarray(EVIDENCE_IDENTITY if mode == "data" else ""),\n'
        '                            class_log_gains=np.asarray(class_gain_spec["class_log_gains"]),')
    source=_replace(source,'                     class_gain_spec=class_gain_spec, **tags)',
        '                     class_gain_spec=class_gain_spec,\n'
        '                     input_role=ROLE if mode == "data" else "nominal_technical_fixture",\n'
        '                     zero_evidence_identity_sha256=EVIDENCE_IDENTITY if mode == "data" else None, **tags)')
    compile(source,"zero_sensory_native_worker.py","exec")
    return source


def staged_overlay(source):
    source=visual_staged_overlay(source)
    source=_replace(source,'from tools.filtered_wang_native import gain_identity',
        'from tools.filtered_wang_native import gain_identity\nfrom tools.zero_sensory_wang_native import zero_data_identity, EVIDENCE_IDENTITY, ROLE')
    original='key = gain_identity(batch_identity(mode, spec["items"], parameters, seed, spec["slots"], self.geometry, self.protocol), self.class_gain_spec, mode=mode)'
    source=_replace(source,original,'key = zero_data_identity(gain_identity(batch_identity(mode, spec["items"], parameters, seed, spec["slots"], self.geometry, self.protocol), self.class_gain_spec, mode=mode), mode=mode)',count=2)
    source=_replace(source,'        physical_id = gain_identity(activity_identity(parameters, self.geometry, self.protocol, self.plan["phase_manifest_sha256"]), self.class_gain_spec)',
        '        physical_id = zero_data_identity(gain_identity(activity_identity(parameters, self.geometry, self.protocol, self.plan["phase_manifest_sha256"]), self.class_gain_spec))')
    source=_replace(source,'trial_identity=gain_identity(trial_identity(parameters, self.geometry, protocol), self.class_gain_spec),',
        'trial_identity=zero_data_identity(gain_identity(trial_identity(parameters, self.geometry, protocol), self.class_gain_spec)),')
    source=_replace(source,'class_gain_spec=self.class_gain_spec, readouts=readouts)',
        'class_gain_spec=self.class_gain_spec, input_role=ROLE, zero_evidence_identity_sha256=EVIDENCE_IDENTITY, readouts=readouts)')
    compile(source,"zero_sensory_staged_runner.py","exec")
    return source
