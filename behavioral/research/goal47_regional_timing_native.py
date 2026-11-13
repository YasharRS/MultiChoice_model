"""Physical rate input for the Goal47 regional timing pilot."""

from collections import Counter

import numpy as np

from behavioral.pilot.gpu import validate_plan
from behavioral.research.descriptive_native_contract import (
    ANCHOR, MASKED, NOISES, PROTECTED, SEED, TECHNICAL, batch_input as protected_input,
    bound, load_archive, physical_parameters, preflight_job as protected_preflight, require, verify_anchor,
)
from bridge.schedule import construct_schedule


BACKEND = "two_gpu_goal47_regional_timing_v1"
CIRCUIT_VARIANT = "protected_physics_regional_timing_v1"
DATA = "goal47_regional_timing_paired_R0"
CASE = "regional_timing_physical_mixture"
REFERENCE_CASE = "protected_reference"
WORKER_SCHEMA = "goal47_regional_timing_native_gpu_report_v1"
TICKS = np.rint(np.linspace(50., 1050., 31) / .1).astype(np.int64)


class RateCapsule:
    """Carry only registered physical rates and the exact old replay stimulus."""

    def __init__(self, root, job):
        from behavioral.pilot.common import read

        spec = job["descriptive_evidence"]
        folder = spec["relative_directory"]
        manifest = read(bound(root, dict(relative_path=f"{folder}/manifest.json", sha256=spec["manifest_sha256"])))
        plan = job["native_plan"]
        task = plan["task"]
        fixed = PROTECTED[task]
        candidate, = plan["candidates"]
        require(manifest["schema"] == "goal47_regional_timing_portable_rates_v1" and manifest["task"] == task
                and manifest["mixing_fraction"] == .5 and manifest["raw_human_rows_included"] is False
                and manifest["target_counts_included"] is False and manifest["reference_mapping_sha256"] == fixed["mapping"]
                and manifest["frozen_checkpoint_sha256"] == fixed["checkpoint"]
                and manifest["stimulus_program_sha256"] == candidate["mapping_sha256"],
                "Physical rate capsule identity changed")
        data = load_archive(bound(root, dict(relative_path=f"{folder}/evidence.npz", sha256=manifest["evidence_sha256"])))
        k = int(task[0])
        indices = np.asarray(plan["coverage"]["image_indices"], dtype=np.int64)
        require(set(data) == {"index", "tick_edges", "reference_hz", "regional_hz", "candidate_hz"}
                and data["index"].dtype == data["tick_edges"].dtype == np.int64
                and np.array_equal(data["index"], indices) and np.array_equal(data["tick_edges"], TICKS),
                "Only the registered stimulus-index and physical-rate fields are portable")
        reference, regional, mixed = (data[name] for name in ("reference_hz", "regional_hz", "candidate_hz"))
        require(all(value.shape == (len(indices), 30, k) and value.dtype == np.float64
                    and np.isfinite(value).all() and np.all(value >= 0.) for value in (reference, regional, mixed))
                and np.array_equal(mixed, .5 * reference + .5 * regional),
                "Physical rate mixture is not exactly 0.5 or rate domain is invalid")
        self.manifest = manifest
        self.cases = {REFERENCE_CASE: dict(mapping_sha256=fixed["mapping"]),
                      CASE: dict(mapping_sha256=candidate["mapping_sha256"])}
        self._rate_rows = {int(index): row for row, index in enumerate(indices)}
        self.reference_hz = reference
        self._candidate = mixed
        self._anchor = load_archive(bound(root, job["protected_anchor"]["raw"]))
        self._anchor_slots = {item["index"]: slot for slot, item in enumerate(plan["batches"][2]["items"])}
        for rates in (reference, mixed):
            rates.setflags(write=False)

    def gain_hz(self, name, gain):
        require(name == REFERENCE_CASE and gain == self.manifest["gain_multiplier"],
                "Protected physical replay gain changed")
        return float(self._anchor["gain_hz"])

    def evidence(self, name, item):
        require(name == REFERENCE_CASE and item["index"] in self._anchor_slots,
                "Protected exact anchor evidence expected")
        return self._anchor["input_evidence"][self._anchor_slots[item["index"]]].copy()

    def rates(self, name, index):
        require(name in self.cases and index in self._rate_rows, "Unregistered panel stimulus")
        values = self._candidate if name == CASE else self.reference_hz
        return values[self._rate_rows[index]]


def dispatch(plan):
    validate_plan(plan)
    task = plan["task"]
    fixed = PROTECTED[task]
    batches = plan["batches"]
    reference = batches[0]["setting"]
    candidate, = plan["candidates"]
    digest = candidate["mapping_sha256"]
    require(plan["stage"] == DATA and plan["native_execution"] == BACKEND and plan["neural_seed"] == SEED
            and tuple(batch["phase"] for batch in batches[:4]) == TECHNICAL
            and all(batch["setting"] == reference for batch in batches[:4])
            and reference["evidence_case"] == REFERENCE_CASE and reference["mapping_sha256"] == fixed["mapping"]
            and reference["gain"] == fixed["gain"] and reference["contrast"] == fixed["contrast"]
            and reference["window_ms"] == 1000. and len(digest) == 64 and digest != fixed["mapping"]
            and candidate == dict(reference, id="goal47-mix50-" + digest[:12], gain=1., contrast=1.,
                                  evidence_case=CASE, mapping_sha256=digest),
            "Protected settings or physical mixture identity changed")
    physical_parameters(plan)
    require(all(item and item["control"] == "background" for item in batches[0]["items"])
            and {item["control"] for item in batches[1]["items"]} == {"equal", "preferred"},
            "Protected blank, equal and rotating preferred controls required")
    anchor = batches[2]["items"]
    require(all(anchor) and batches[3]["items"] == [item if slot % 2 == 0 else None for slot, item in enumerate(anchor)],
            "Protected anchor slots changed")
    groups, sources, seen = set(), {}, set()
    k = int(task[0])
    for batch in batches[4:]:
        group = batch["protected_ref"], batch["protected_batch"]
        require(batch["phase"] == DATA and batch["setting"] == candidate and batch["protected_version"] == 1
                and group[0] in fixed["refs"] and group not in groups and group[1] >= fixed["batch"]
                and any(batch["items"]), "Original physical group changed")
        groups.add(group)
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            index = item["index"]
            require(type(index) is int and 0 <= index < fixed["images"] and index not in seen
                    and item["split"] == "test_noisy" and item["repeat"] == 0 and item["expected_slot"] == slot
                    and item["noise_level"] in NOISES and item["label"] in range(k),
                    "Exact original panel stimulus or replica slot changed")
            seen.add(index)
            sources.setdefault(item["source_id"], []).append((item["label"], item["noise_level"]))
    coverage = plan["coverage"]
    require(len(seen) == coverage["native_data_paths"] == 30*k and sorted(seen) == coverage["image_indices"]
            and coverage["native_repeats_per_image"] == 1 and coverage["final_R10_confirmation"] is False
            and coverage["mixing_fraction"] == .5 and coverage["panel_phase"] == "screen"
            and all(len(rows) == 5 and {n for _, n in rows} == NOISES and len({c for c, _ in rows}) == 1
                    for rows in sources.values())
            and Counter(rows[0][0] for rows in sources.values()) == {label: 6 for label in range(k)},
            "Exact class-balanced panel at all five noises required")
    return dict(batches_by_gpu={str(gpu): list(range(gpu, len(batches), 2)) for gpu in (0, 1)},
                replay_batch_index=2, masked_replay_batch_index=3, replay_owner=0,
                native_plan_sha256=plan["plan_sha256"])


def preflight_job(job, root):
    plan = job["native_plan"]
    allocation = dispatch(plan)
    task = plan["task"]
    fixed = PROTECTED[task]
    require(job["tasks"] == [task] and job["n_choices"] == int(task[0]) and job["native_execution"] == BACKEND
            and job["circuit_variant"] == CIRCUIT_VARIANT and job["recurrent_fitting"] is False
            and job["human_data_uploaded"] is False and job["expected_checkpoint_sha256"][task] == fixed["checkpoint"]
            and job["decision_readout"] == dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
                                                 dwell_ms=50., gate_fraction=fixed["gate"])
            and job["stimulus_envelope_ms"] == 1050. and job["required_nvcc_version"] == "12.8.93"
            and job["native_seed"] == SEED, "Protected physical configuration changed")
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
    if phase in TECHNICAL[:2]:
        return protected_input(capsule, batch, cfg, job, root)
    slots = [i for i, item in enumerate(batch["items"]) if item is not None]
    evidence = np.zeros((20, 30, cfg.n_choices), dtype=np.float64)
    if phase in (ANCHOR, MASKED):
        raw = load_archive(bound(root, job["protected_anchor"]["raw"]))
        require(raw["input_evidence"].shape == evidence.shape and raw["input_evidence"].dtype == evidence.dtype,
                "Archived anchor input geometry changed")
        evidence[slots] = raw["input_evidence"][slots]
        gain_hz = capsule.gain_hz(REFERENCE_CASE, batch["setting"]["gain"])
    else:
        require(phase == DATA and batch["setting"]["evidence_case"] == CASE, "Unregistered physical data arm")
        for slot in slots:
            evidence[slot] = capsule.rates(CASE, batch["items"][slot]["index"])
        gain_hz = 1.
    physical = physical_parameters(job["native_plan"])
    if cfg.n_choices == 3:
        metadata = physical
    else:
        from decision.extended import ExtendedCircuit
        metadata = ExtendedCircuit()
    schedule = construct_schedule(evidence, gain_hz, offset_ms=1050.)
    require(metadata.to_dict() == batch["setting"]["circuit"] and schedule.shape == (30000,20,cfg.n_choices)
            and not schedule[:500].any() and not schedule[10500:].any()
            and not schedule[:, sorted(set(range(20)) - set(slots))].any()
            and np.array_equal(schedule[TICKS[:-1]], (evidence * gain_hz).transpose(1,0,2)),
            "Physical rates, window, padding or circuit changed")
    return evidence, gain_hz, slots, metadata, schedule
