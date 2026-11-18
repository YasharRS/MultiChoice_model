"""Explicit exploratory contracts; canonical circuit math is reused unchanged."""
from __future__ import annotations

from tools.intrinsic_filtered_wang_native import PRIMARY, DERIVED, canonical_parameters
from tools.filtered_wang_native import require, validate_gain_spec, zero_gain_spec

MODE = "exploratory_verified_R3_fixed_head"
REQUEST_SCHEMA = "filtered_wang_exploratory_native_requests_v1"
BINDING_SCHEMA = "filtered_wang_exploratory_execution_binding_v1"
VALIDATION_SCHEMA = "filtered_wang_exploratory_intrinsic_trial_native_validation_v1"
BANK_SCHEMA = "filtered_wang_verified_exploratory_intrinsic_bank_v1"


def flags():
    return dict(mode=MODE, head_noninferiority_qualified=False, admitted_for_exploration_only=True)


def validate_flags(value):
    require(value.get("mode") == MODE and value.get("head_noninferiority_qualified") is False
            and value.get("admitted_for_exploration_only") is True
            and all(value.get(name, False) is False for name in
                    ("qualified_for_intrinsic_search", "bridge_stage_qualified", "accepted", "final_fit_accepted", "final_identity_locked")),
            "Exploration cannot be relabeled as qualified head selection")


def validate_trials(request, center, working_spec):
    validate_flags(request)
    require(request["task"] == "3class" and request["schema"] == REQUEST_SCHEMA and request["phase"] == "all",
            "Only the registered full K3 exploratory intrinsic request is supported")
    validate_gain_spec(working_spec, 3)
    require(working_spec != zero_gain_spec(3), "The actual nonzero working head must remain fixed")
    trials = request["trials"]
    repeats = trials[0]["repeat_ids"] if trials else None
    require(2 <= len(trials) <= 5 and repeats in ([0], [0, 1, 2])
            and trials[0]["id"] == "reference-working-head" and trials[0]["parameters"] == center,
            "A working-head baseline and 1..4 matched PRIMARY4 points are required")
    ids, points = set(), set()
    for trial in trials:
        require(set(trial) == {"id", "parameters", "repeat_ids", "threshold_hz", "thresholds_hz", "class_gain_spec"}
                and isinstance(trial["id"], str) and trial["id"] and trial["id"] not in ids
                and trial["repeat_ids"] == repeats and trial["threshold_hz"] == 25.
                and trial["thresholds_hz"] == [25.] and trial["class_gain_spec"] == working_spec,
                "Working head, matched streams and strict 25 Hz decoder must stay fixed")
        canonical_parameters(trial["parameters"], center)
        point = tuple(sorted(trial["parameters"].items()))
        require(point not in points, "Duplicate physical circuit trial")
        ids.add(trial["id"])
        points.add(point)
    return repeats


def identity_extra(request, binding):
    validate_flags(binding)
    validate_flags(request)
    require(binding["working_reference_repeat_ids"] == [0, 1, 2], "Working reference needs actual R3 ancestry")
    fields = ("working_reference_sha256", "working_head_sha256", "working_reference_bank_sha256",
              "exploratory_registration_sha256")
    require(all(binding[name] == request[name] for name in fields), "Exploratory identity lost its actual registration/head")
    return dict(executor_schema=BINDING_SCHEMA, **{name: request[name] for name in fields},
                working_class_gain_spec=request["trials"][0]["class_gain_spec"],
                working_reference_repeat_ids=[0, 1, 2],
                reference_working_physical_trial_identity=binding["reference_working_physical_trial_identity"], **flags())
