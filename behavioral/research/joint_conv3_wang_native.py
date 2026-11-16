"""Portable weighted Conv3 input and paired full-Wang runtime parameters."""

from collections import Counter
from dataclasses import fields, replace
import re

import numpy as np

from behavioral.pilot.gpu import validate_plan
from behavioral.research.descriptive_native_contract import (
    ANCHOR, MASKED, NOISES, PROTECTED, SEED, TECHNICAL,
    bound, load_archive, require, verify_anchor,
)
from behavioral.research.intrinsic_plan import control_evidence
from bridge.schedule import construct_schedule
from decision.synaptic_precision import SynapticCircuit


BACKEND = "two_gpu_joint_conv3_wang_v1"
CIRCUIT_VARIANT = "joint_direct_conv3_rate_and_wang_v1"
DATA = "joint_conv3_wang_paired_R0"
CASE = "direct_conv3_weighted_rates"
REFERENCE_CASE = "protected_reference"
WORKER_SCHEMA = "joint_conv3_wang_gpu_report_v1"
TICKS = np.rint(np.linspace(50., 1050., 31) / .1).astype(np.int64)
VARIANTS = {
    "w0": {},
    "competition": dict(inhibition_scale=0.96, selective_recurrence_scale=0.97),
    "kinetics": dict(tau_nmda_ms=1.10, nmda_conductance_scale=1/1.10, gaba_decay_ms=0.94),
    "drive": dict(background_scale=1.006, excitatory_tau_ms=1.04, inhibitory_tau_ms=0.96),
}


def fitted_variant(variant):
    return isinstance(variant, str) and re.fullmatch(r"fit[0-9a-f]{8}", variant) is not None


def reference_parameters(task):
    if task == "3class":
        return SynapticCircuit(tau_nmda_ms=100.64713821411132, background_scale=.9996754301786422,
            excitatory_tau_ms=19.486701097488403, nmda_conductance_scale=.9953058230876922,
            inhibitory_tau_ms=10.026269855499267, gaba_decay_ms=4.886333732604981)
    require(task == "4class", "Unrecognized joint fit task")
    return SynapticCircuit()


def candidate_parameters(task, variant, fitted_circuit=None):
    reference = reference_parameters(task)
    if fitted_variant(variant):
        require(isinstance(fitted_circuit, dict), "An explicit fitted circuit is required")
        candidate = SynapticCircuit.from_dict(fitted_circuit)
        require(candidate.to_dict() == fitted_circuit and candidate != reference,
                "Use a complete fitted circuit with consistent derived parameters")
        return candidate
    require(fitted_circuit is None and variant in VARIANTS, "Unknown circuit variant")
    return replace(reference, **{name: getattr(reference, name)*scale
                                 for name, scale in VARIANTS[variant].items()})


def planned_candidate(plan):
    return candidate_parameters(plan["task"], plan["joint_variant"], plan.get("joint_fitted_circuit"))


def physical_parameters(plan, batch=None):
    before = reference_parameters(plan["task"])
    after = planned_candidate(plan)
    if batch is None:
        return before
    selected = before if batch["phase"] in (ANCHOR, MASKED) else after
    values = selected.to_dict()
    setting = batch["setting"]["circuit"]
    require(all(key in values and values[key] == value for key, value in setting.items())
            and (batch["phase"] in (ANCHOR, MASKED) or setting == values),
            "Unexpected joint physical batch parameters")
    return selected


def validate_rates(data, indices, k):
    require(set(data) == {"index", "tick_edges", "reference_hz", "direct_hz"}
            and data["index"].dtype == data["tick_edges"].dtype == np.int64
            and np.array_equal(data["index"], indices)
            and np.array_equal(data["tick_edges"], TICKS),
            "Portable joint rates have a different support or clock")
    for name in ("reference_hz", "direct_hz"):
        value = data[name]
        require(value.shape == (len(indices), 30, k) and value.dtype == np.float64
                and np.isfinite(value).all() and np.all((value >= 0.) & (value <= 10000.)),
                "Portable input is outside the physical rate envelope")


class RateCapsule:
    def __init__(self, root, job):
        from behavioral.pilot.common import read

        spec = job["descriptive_evidence"]
        folder = spec["relative_directory"]
        manifest = read(bound(root, dict(relative_path=f"{folder}/manifest.json", sha256=spec["manifest_sha256"])))
        plan = job["native_plan"]
        task = plan["task"]
        fixed = PROTECTED[task]
        candidate, = plan["candidates"]
        require(manifest == dict(schema="joint_conv3_wang_portable_v1", task=task,
                                 reference_mapping_sha256=fixed["mapping"],
                                 frozen_checkpoint_sha256=fixed["checkpoint"],
                                 evidence_sha256=candidate["mapping_sha256"], raw_human_rows_included=False,
                                 target_counts_included=False), "Joint input portable metadata changed")
        self.data = load_archive(bound(root, dict(relative_path=f"{folder}/evidence.npz",
                                                  sha256=manifest["evidence_sha256"])))
        indices = np.asarray(plan["coverage"]["image_indices"], dtype=np.int64)
        validate_rates(self.data, indices, int(task[0]))
        require(bool(np.any(self.data["reference_hz"] != self.data["direct_hz"])) == (job["direct_fraction"] > 0.),
                "Physical input must match the registered connector intervention")
        self.rows = {int(index): row for row, index in enumerate(indices)}
        self.cases = {REFERENCE_CASE: dict(mapping_sha256=fixed["mapping"]),
                      CASE: dict(mapping_sha256=candidate["mapping_sha256"])}
        self.anchor = load_archive(bound(root, job["protected_anchor"]["raw"]))


def dispatch(plan):
    validate_plan(plan)
    task = plan["task"]
    fixed = PROTECTED[task]
    batches = plan["batches"]
    candidate, = plan["candidates"]
    reference = plan["reference_candidate"]
    digest = candidate["mapping_sha256"]
    candidate_circuit = planned_candidate(plan).to_dict()
    require(plan["stage"] == DATA and plan["native_execution"] == BACKEND and plan["neural_seed"] == SEED
            and tuple(batch["phase"] for batch in batches[:4]) == TECHNICAL
            and all(batch["setting"] == dict(reference, circuit=candidate_circuit) for batch in batches[:2])
            and all(batch["setting"] == reference for batch in batches[2:4])
            and reference["evidence_case"] == REFERENCE_CASE and reference["mapping_sha256"] == fixed["mapping"]
            and reference["gain"] == fixed["gain"] and reference["contrast"] == fixed["contrast"]
            and reference["window_ms"] == 1000. and len(digest) == 64 and digest != fixed["mapping"]
            and candidate == dict(reference, id="joint-"+plan["joint_variant"]+"-"+digest[:10],
                                  gain=1., contrast=1., evidence_case=CASE, mapping_sha256=digest,
                                  circuit=candidate_circuit),
            "Joint settings or protected reference identity changed")
    require(all(item and item["control"] == "background" for item in batches[0]["items"])
            and {item["control"] for item in batches[1]["items"]} == {"equal", "preferred"},
            "Blank, equal and rotating preferred controls required")
    anchor = batches[2]["items"]
    require(all(anchor) and batches[3]["items"] == [item if slot % 2 == 0 else None for slot, item in enumerate(anchor)],
            "Protected anchor slots changed")
    groups, sources, seen = set(), {}, set()
    k = int(task[0])
    for batch in batches[4:]:
        group = batch["protected_ref"], batch["protected_batch"]
        require(batch["phase"] == DATA and batch["setting"] == candidate and batch["protected_version"] == 1
                and group[0] in fixed["refs"] and group not in groups and group[1] >= fixed["batch"]
                and any(batch["items"]), "Original paired physical group changed")
        groups.add(group)
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            index = item["index"]
            require(type(index) is int and 0 <= index < fixed["images"] and index not in seen
                    and item["split"] == "test_noisy" and item["repeat"] == 0 and item["expected_slot"] == slot
                    and item["noise_level"] in NOISES and item["label"] in range(k),
                    "Original paired stimulus or replica slot changed")
            seen.add(index)
            sources.setdefault(item["source_id"], []).append((item["label"], item["noise_level"]))
    coverage = plan["coverage"]
    require(len(seen) == coverage["native_data_paths"] == 30*k and sorted(seen) == coverage["image_indices"]
            and coverage["native_repeats_per_image"] == 1 and coverage["panel_phase"] == "screen"
            and all(len(rows) == 5 and {n for _, n in rows} == NOISES and len({c for c, _ in rows}) == 1
                    for rows in sources.values())
            and Counter(rows[0][0] for rows in sources.values()) == {label: 6 for label in range(k)},
            "Exact class-balanced paired panel at all five noises required")
    return dict(batches_by_gpu={str(gpu): list(range(gpu, len(batches), 2)) for gpu in (0, 1)},
                replay_batch_index=2, masked_replay_batch_index=3, replay_owner=0,
                native_plan_sha256=plan["plan_sha256"])


def preflight_job(job, root):
    plan = job["native_plan"]
    allocation = dispatch(plan)
    task = plan["task"]
    fixed = PROTECTED[task]
    changes = [f.name for f in fields(SynapticCircuit)
               if getattr(physical_parameters(plan), f.name) != getattr(physical_parameters(plan, plan["batches"][0]), f.name)]
    require(job["tasks"] == [task] and job["n_choices"] == int(task[0]) and job["native_execution"] == BACKEND
            and job["circuit_variant"] == CIRCUIT_VARIANT and job["recurrent_fitting"] is True
            and job["changed_parameters"] == changes and (changes or job["direct_fraction"] > 0.)
            and job["connector_weights_changed"] is True
            and job["human_data_uploaded"] is False and job["expected_checkpoint_sha256"][task] == fixed["checkpoint"]
            and job["decision_readout"] == dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
                                                 dwell_ms=50., gate_fraction=fixed["gate"])
            and job["stimulus_envelope_ms"] == 1050. and job["required_nvcc_version"] == "12.8.93"
            and job["native_seed"] == SEED, "Paired joint physical configuration changed")
    fixture = job["protected_anchor"]
    raw = fixture["raw"]
    require((raw["ref"], raw["version"], raw["batch"]) == (fixed["refs"][0], 1, fixed["batch"])
            and fixture["retained_slots"] == [i for i, item in enumerate(plan["batches"][3]["items"]) if item],
            "Archived anchor identity changed")
    for member in (raw, fixture["readout"]):
        bound(root, member)
    return allocation


def load_capsule(job, root):
    return RateCapsule(root, job)


def batch_input(capsule, batch, cfg, job, root):
    phase = batch["phase"]
    slots = [i for i, item in enumerate(batch["items"]) if item is not None]
    evidence = np.zeros((20, 30, cfg.n_choices), dtype=np.float64)
    if phase in (ANCHOR, MASKED):
        evidence[slots] = capsule.anchor["input_evidence"][slots]
        gain = float(capsule.anchor["gain_hz"])
    elif phase in TECHNICAL[:2]:
        gain = float(capsule.anchor["gain_hz"])
        for slot in slots:
            evidence[slot] = control_evidence(batch["items"][slot], cfg.n_choices, gain)
    else:
        require(phase == DATA and batch["setting"]["evidence_case"] == CASE, "Unregistered joint data arm")
        gain = 1.
        for slot in slots:
            evidence[slot] = capsule.data["direct_hz"][capsule.rows[batch["items"][slot]["index"]]]
    physical = physical_parameters(job["native_plan"], batch)
    if phase in (ANCHOR, MASKED) and cfg.n_choices == 4:
        from decision.extended import ExtendedCircuit
        metadata = ExtendedCircuit()
    else:
        metadata = physical
    schedule = construct_schedule(evidence, gain, offset_ms=1050.)
    require(metadata.to_dict() == batch["setting"]["circuit"] and schedule.shape == (30000,20,cfg.n_choices)
            and not schedule[:500].any() and not schedule[10500:].any()
            and not schedule[:, sorted(set(range(20)) - set(slots))].any()
            and np.array_equal(schedule[TICKS[:-1]], (evidence * gain).transpose(1,0,2)),
            "Joint physical rates, padding, clock or parameter schedule changed")
    return evidence, gain, slots, metadata, schedule
