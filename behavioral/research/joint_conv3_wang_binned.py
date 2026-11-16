"""Weighted Conv3 bin replay and spatially matched rate-twin native jobs."""

import numpy as np

from behavioral.research import joint_conv3_wang_native as screen
from bridge.schedule import construct_schedule
from decision.conv3_binned_event_input import attach_pair, paired_rate_amplitudes, pulse_amplitudes, zero_pulses


BACKEND = "two_gpu_joint_conv3_wang_binned_delivery_v1"
CIRCUIT_VARIANT = "joint_direct_conv3_binned_and_wang_v1"
DATA = "joint_conv3_wang_paired_binned_R0"
WORKER_SCHEMA = "joint_conv3_wang_binned_gpu_report_v1"
DELIVERY = ("events", "routed_rate")
ANCHOR, MASKED, TECHNICAL, SEED = screen.ANCHOR, screen.MASKED, screen.TECHNICAL, screen.SEED
CASE, REFERENCE_CASE, TICKS, PROTECTED = screen.CASE, screen.REFERENCE_CASE, screen.TICKS, screen.PROTECTED
require, bound, load_archive, verify_anchor = screen.require, screen.bound, screen.load_archive, screen.verify_anchor
physical_parameters = screen.physical_parameters


def validate_events(data, rates, k):
    counts, weights = data["event_counts"], data["event_weights"]
    indices = rates["index"]
    features = counts.shape[-1]
    require(set(data) == {"index", "tick_edges", "event_counts", "event_weights", "feature_channel", "feature_region"}
            and data["index"].dtype == data["tick_edges"].dtype == np.int64
            and np.array_equal(data["index"], indices) and np.array_equal(data["tick_edges"], TICKS)
            and counts.shape == (len(indices),30,features) and counts.dtype == np.uint16
            and weights.shape == (features,k) and weights.dtype == np.float64
            and np.isfinite(weights).all() and np.all(weights >= 0)
            and data["feature_channel"].shape == data["feature_region"].shape == (features,)
            and np.all((0 <= data["feature_channel"]) & (data["feature_channel"] < 400))
            and np.all((0 <= data["feature_region"]) & (data["feature_region"] < 9))
            and len(set(zip(data["feature_channel"],data["feature_region"]))) == features,
            "Binned native events escaped the validated Conv3 feature, clock or weight support")


def dispatch(plan):
    from behavioral.pilot.common import fingerprint
    from behavioral.pilot.gpu import validate_plan

    validate_plan(plan)
    require(plan["stage"] == DATA and plan["native_execution"] == BACKEND
            and plan["coverage"]["delivery"] in DELIVERY, "Unknown binned paired native delivery")
    original = dict(plan, stage=screen.DATA, native_execution=screen.BACKEND,
                    batches=[dict(b,phase=screen.DATA) if b["phase"] == DATA else b for b in plan["batches"]])
    original.pop("plan_sha256")
    original["plan_sha256"] = fingerprint(original)
    allocation = screen.dispatch(original)
    allocation["native_plan_sha256"] = plan["plan_sha256"]
    return allocation


def preflight_job(job, root):
    plan, task = job["native_plan"], job["tasks"][0]
    allocation = dispatch(plan)
    fixture = job["protected_anchor"]
    raw = fixture["raw"]
    fixed = PROTECTED[task]
    changes = [key for key, value in physical_parameters(plan).to_dict().items()
               if key not in ("w_minus", "effective_w_plus", "effective_w_minus")
               and value != physical_parameters(plan, plan["batches"][0]).to_dict()[key]]
    require(plan["task"] == task and job["n_choices"] == int(task[0]) and job["native_execution"] == BACKEND
            and job["circuit_variant"] == CIRCUIT_VARIANT and job["recurrent_fitting"] is True
            and job["binned_delivery"] == plan["coverage"]["delivery"] and job["changed_parameters"] == changes
            and job["connector_weights_changed"] is True and job["human_data_uploaded"] is False
            and job["expected_checkpoint_sha256"][task] == fixed["checkpoint"]
            and job["decision_readout"] == dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
                                                dwell_ms=50., gate_fraction=fixed["gate"])
            and job["stimulus_envelope_ms"] == 1050. and job["required_nvcc_version"] == "12.8.93"
            and job["native_seed"] == SEED and (raw["ref"],raw["version"],raw["batch"]) == (fixed["refs"][0],1,fixed["batch"])
            and fixture["retained_slots"] == [i for i,item in enumerate(plan["batches"][3]["items"]) if item],
            "Binned joint physical configuration or control changed")
    for member in (raw, fixture["readout"]):
        bound(root, member)
    return allocation


def load_capsule(job, root):
    capsule = screen.load_capsule(job, root)
    ev = job["conv3_events"]
    require(ev["delivery"] == job["binned_delivery"]
            and ev["gain"] == job["direct_fraction"]*job["direct_gain"]
            and 0 < ev["gain"] and 0 < job["direct_fraction"] <= 1., "Unregistered event input gain")
    raw = load_archive(bound(root, ev))
    validate_events(raw, capsule.data, job["n_choices"])
    widths = np.diff(TICKS)*.0001
    regenerated = (raw["event_counts"] @ raw["event_weights"])/widths[None,:,None]
    expected = (1-job["direct_fraction"])*capsule.data["reference_hz"] + ev["gain"]*regenerated
    np.testing.assert_allclose(expected,capsule.data["direct_hz"],rtol=1e-13,atol=1e-12)
    capsule.events = raw
    return capsule


def batch_input(capsule, batch, cfg, job, root):
    if batch["phase"] in TECHNICAL:
        return screen.batch_input(capsule, batch, cfg, job, root)
    require(batch["phase"] == DATA and batch["setting"]["evidence_case"] == CASE,
            "Unregistered binned joint data arm")
    slots = [slot for slot,item in enumerate(batch["items"]) if item is not None]
    evidence = np.zeros((cfg.batch_size,30,cfg.n_choices),dtype=np.float64)
    for slot in slots:
        evidence[slot] = (1-job["direct_fraction"])*capsule.data["reference_hz"][capsule.rows[batch["items"][slot]["index"]]]
    parameters = physical_parameters(job["native_plan"], batch)
    schedule = construct_schedule(evidence,1.,offset_ms=1050.)
    return evidence,1.,slots,parameters,schedule


def event_payload(capsule, batch, cfg, job, baseline_hz):
    if batch["phase"] in TECHNICAL:
        return zero_pulses(cfg), zero_pulses(cfg)
    events = capsule.events
    counts = np.zeros((cfg.batch_size,30,events["event_counts"].shape[-1]),dtype=np.uint16)
    for slot,item in enumerate(batch["items"]):
        if item is not None:
            counts[slot] = events["event_counts"][capsule.rows[item["index"]]]
    pulses = pulse_amplitudes(cfg,counts,events["event_weights"],gain=job["conv3_events"]["gain"])
    fractions = paired_rate_amplitudes(cfg,pulses,baseline_hz)
    delivery = job["binned_delivery"]
    if delivery == "events":
        return pulses, zero_pulses(cfg)
    require(delivery == "routed_rate", "Unrecognized native delivery")
    return zero_pulses(cfg), fractions
