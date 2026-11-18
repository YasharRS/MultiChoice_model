"""Portable contracts for future selected-head intrinsic native measurements.

This module changes no circuit dynamics. The approved runtime transport already
supports these four parameters; all other physical and readout values are fixed.
"""
from __future__ import annotations

PRIMARY = {"excitatory_tau_ms": (16., 24.), "inhibitory_tau_ms": (8., 12.),
           "w_plus": (1.4, 1.9), "inhibition_scale": (.75, 1.25)}
DERIVED = {"w_minus", "effective_w_plus", "effective_w_minus"}
REQUEST_SCHEMA = "filtered_wang_intrinsic_native_requests_v1"
BINDING_SCHEMA = "filtered_wang_intrinsic_execution_binding_v1"
VALIDATION_SCHEMA = "filtered_wang_intrinsic_trial_native_validation_v1"
BANK_SCHEMA = "filtered_wang_verified_intrinsic_bank_v1"
R3_REFERENCE = "qualified_R3_selected_bridge"
RETAINED_REFERENCE = "retained_reference_after_bounded_no_gain"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical_parameters(source, center):
    from decision.synaptic_precision import SynapticCircuit
    result = SynapticCircuit.from_dict(source).to_dict()
    require(result == source, "Intrinsic parameters must include exact canonical derived fields")
    require(all(lo <= result[name] <= hi for name, (lo, hi) in PRIMARY.items()),
            "Intrinsic parameter exceeded the registered PRIMARY4 bounds")
    require(all(result[name] == value for name, value in center.items()
                if name not in PRIMARY.keys() | DERIVED), "A frozen non-primary circuit field changed")
    return result


def validate_trials(request, center, selected_spec, reference_mode=R3_REFERENCE):
    from tools.filtered_wang_native import validate_gain_spec, zero_gain_spec
    task = request["task"]
    validate_gain_spec(selected_spec, int(task[0]))
    require(reference_mode in (R3_REFERENCE, RETAINED_REFERENCE), "Unknown selected-reference mode")
    zero = selected_spec == zero_gain_spec(int(task[0]))
    require((reference_mode == RETAINED_REFERENCE and zero) or (reference_mode == R3_REFERENCE and not zero),
            "A zero head requires authenticated retained-reference mode; qualified R3 heads remain nonzero")
    trials = request["trials"]
    repeats = trials[0]["repeat_ids"] if trials else None
    require(request["schema"] == REQUEST_SCHEMA and request["phase"] == "all"
            and 2 <= len(trials) <= 5 and repeats in ([0], [0, 1, 2])
            and trials[0]["id"] == "reference-selected-head"
            and trials[0]["parameters"] == center, "A selected-head baseline and 1..4 matched probes are required")
    seen = set()
    for trial in trials:
        require(set(trial) == {"id", "parameters", "repeat_ids", "threshold_hz", "thresholds_hz", "class_gain_spec"}
                and isinstance(trial["id"], str) and trial["id"] and trial["id"] not in seen
                and trial["repeat_ids"] == repeats and trial["threshold_hz"] == 25.
                and trial["thresholds_hz"] == [25.] and trial["class_gain_spec"] == selected_spec,
                "Intrinsic trials must share the exact selected head, seeds and strict 25 Hz readout")
        canonical_parameters(trial["parameters"], center)
        seen.add(trial["id"])
    require(len({tuple(sorted(t["parameters"].items())) for t in trials}) == len(trials),
            "Duplicate physical circuit trial")
    return repeats


def identity_extra(request, binding):
    mode = binding["reference_mode"]
    require(mode in (R3_REFERENCE, RETAINED_REFERENCE)
            and binding["selected_reference_repeat_ids"] == ([0] if mode == RETAINED_REFERENCE else [0,1,2]),
            "Reference binding has an unsupported ancestral repeat tier")
    return dict(executor_schema=BINDING_SCHEMA, bridge_lock_sha256=request["bridge_lock_sha256"],
                selected_head_sha256=request["selected_head_sha256"],
                selected_reference_bank_sha256=request["selected_reference_bank_sha256"],
                selected_class_gain_spec=request["trials"][0]["class_gain_spec"],
                reference_mode=binding["reference_mode"], selected_reference_repeat_ids=binding["selected_reference_repeat_ids"],
                reference_selected_physical_trial_identity=binding["reference_selected_physical_trial_identity"])
