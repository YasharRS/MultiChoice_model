"""Portable exact-R10 contract; no selection, acceptance or circuit changes."""
from __future__ import annotations

from tools.filtered_wang_native import require, digest, validate_gain_spec, zero_gain_spec
from tools.intrinsic_filtered_wang_native import canonical_parameters

MODE = "final_native_R10_confirmation_only"
LOCK_SCHEMA = "filtered_wang_final_R10_identity_lock_v1"
REQUEST_SCHEMA = "filtered_wang_final_R10_native_requests_v1"
ENVELOPE_SCHEMA = "filtered_wang_final_R10_request_v1"
BINDING_SCHEMA = "filtered_wang_final_R10_execution_binding_v1"
BANK_SCHEMA = "filtered_wang_verified_final_R10_bank_v1"
VALIDATION_SCHEMA = "filtered_wang_final_R10_trial_native_validation_v1"
REPEATS = list(range(10))
ROLES = {"original_reference", "working_reference", "finalist"}
FIELDS = ("final_lock_sha256", "final_identity_sha256", "qualifying_R3_bank_sha256", "qualifying_R3_review_sha256",
          "geometry_sha256", "protocol_sha256", "fixed_clock_sha256", "no_image_protocol_sha256")


def flags():
    return dict(mode=MODE, accepted=False, requires_independent_final_review=True)


def validate_flags(value):
    require(value.get("mode") == MODE and value.get("accepted") is False
            and value.get("requires_independent_final_review") is True
            and all(value.get(name, False) is False for name in
                ("final_fit_accepted", "final_R10_passed", "all_final_requirements_satisfied")),
            "R10 confirmation is not final acceptance or a relabeled exploratory/R3 mode")


def profile_identity(profile):
    return digest(dict(parameters=profile["parameters"], class_gain_spec=profile["class_gain_spec"]))


def portable_profiles(profiles):
    return {name:{key:profile[key] for key in ("parameters", "class_gain_spec", "head_sha256", "physical_trial_identity")}
            for name,profile in profiles.items()}


def validate_trials(request, trial_profiles, role_map=None):
    """One immutable finalist and its deduplicated original/working references."""
    validate_flags(request)
    roles = request["role_map"] if role_map is None else role_map
    require(request["schema"] == REQUEST_SCHEMA and request["task"] in ("3class", "4class")
            and request["phase"] == "all" and request["scope"] == "filtered_DT3_C1_full_cohort_fit"
            and request["role_map"] == roles and set(roles) == ROLES
            and roles["original_reference"] == "reference-original" and roles["finalist"] == "finalist"
            and roles["working_reference"] in ("reference-original", "reference-working"),
            "Final R10 roles, task, full-cohort phase or schema changed")
    ids = ["reference-original"]+(["reference-working"] if roles["working_reference"] != "reference-original" else [])+["finalist"]
    require(set(trial_profiles) == set(ids) and [trial["id"] for trial in request["trials"]] == ids,
            "Exactly one physical finalist and all required references must be requested once")
    k = int(request["task"][0])
    original = trial_profiles["reference-original"]
    working = trial_profiles[roles["working_reference"]]
    require(original["class_gain_spec"] == zero_gain_spec(k)
            and trial_profiles["finalist"]["class_gain_spec"] == working["class_gain_spec"],
            "Original zero-log-gain reference and finalist's fixed working head must remain distinct roles")
    seen = set()
    for trial in request["trials"]:
        profile = trial_profiles[trial["id"]]
        require(set(trial) == {"id", "parameters", "class_gain_spec", "repeat_ids", "threshold_hz", "thresholds_hz"}
                and trial["parameters"] == profile["parameters"] and trial["class_gain_spec"] == profile["class_gain_spec"]
                and all(type(repeat) is int for repeat in trial["repeat_ids"]) and trial["repeat_ids"] == REPEATS
                and trial["threshold_hz"] == 25. and trial["thresholds_hz"] == [25.],
                "Locked R10 identity, exact ten repeats, parameters, head or strict readout changed")
        canonical_parameters(trial["parameters"], original["parameters"])
        validate_gain_spec(trial["class_gain_spec"], k)
        require(profile["head_sha256"] == digest(dict(base_bridge_sha256=request["base_bridge_sha256"],
                class_gain_spec=profile["class_gain_spec"])), "Locked sensory head digest changed")
        physical = profile_identity(profile)
        require(physical not in seen, "Do not duplicate physical work using reference role aliases")
        seen.add(physical)
    for field in FIELDS:
        require(isinstance(request.get(field), str) and len(request[field]) == 64,
                "Complete fixed final identity/target/geometry/protocol/clock ancestry required")
    return list(REPEATS)


def identity_extra(request, binding):
    validate_flags(request)
    validate_flags(binding)
    require(binding["schema"] == BINDING_SCHEMA and all(binding[field] == request[field] for field in FIELDS)
            and binding["role_map"] == request["role_map"], "Final execution binding changed the locked identity or references")
    validate_trials(request, binding["trial_profiles"], binding["role_map"])
    return dict(executor_schema=BINDING_SCHEMA, **{field:request[field] for field in FIELDS}, role_map=request["role_map"],
        trial_profiles=binding["trial_profiles"], **flags())
