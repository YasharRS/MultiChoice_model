"""Full-corpus paired Wang circuit measurement with frozen sensory schedules."""

from collections import Counter
from dataclasses import fields

import numpy as np

from behavioral.pilot.common import read
from behavioral.pilot.gpu import validate_plan
from behavioral.research.descriptive_native_contract import (
    ANCHOR, IMAGE, MASKED, NOISES, PROTECTED, SEED, TECHNICAL,
    bound, load_archive, require, verify_anchor,
)
from behavioral.research.intrinsic_plan import control_evidence
from bridge.schedule import construct_schedule
from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit


BACKEND = "two_gpu_final_wang_native_v1"
CIRCUIT_VARIANT = "frozen_t11_W0_sensory_schedule"
DATA = "final_wang_full_corpus_paired_R0"
WORKER_SCHEMA = "final_wang_native_gpu_report_v1"
CAPSULE_SCHEMA = "final_wang_frozen_input_v1"
CASE = "protected_reference"
BOUNDS = {
    "w_plus": (1.4, 1.9), "inhibition_scale": (.75, 1.25),
    "nmda_conductance_scale": (.85, 1.15), "tau_nmda_ms": (80., 120.),
    "excitatory_tau_ms": (16., 24.), "inhibitory_tau_ms": (8., 12.),
    "gaba_decay_ms": (4., 6.), "background_scale": (.975, 1.025),
}
INITIAL = tuple(BOUNDS)[:4]
STEPS = np.rint(np.linspace(50., 1050., 31) / .1).astype(np.int64)


def incumbent(task):
    if task == "3class":
        return SynapticCircuit(tau_nmda_ms=100.64713821411132, background_scale=.9996754301786422,
            excitatory_tau_ms=19.486701097488403, nmda_conductance_scale=.9953058230876922,
            inhibitory_tau_ms=10.026269855499267, gaba_decay_ms=4.886333732604981)
    require(task == "4class", "Unrecognized locked circuit")
    return SynapticCircuit()


def candidate_parameters(task, encoded, stage):
    require(stage in ("initial", "expanded"), "Unregistered parameter search stage")
    center = incumbent(task)
    trial = SynapticCircuit.from_dict(encoded)
    require(trial.to_dict() == encoded, "Full circuit dictionary and derived conductances must agree")
    allowed = INITIAL if stage == "initial" else BOUNDS
    changed = [f.name for f in fields(SynapticCircuit) if getattr(center, f.name) != getattr(trial, f.name)]
    require(changed and set(changed) <= set(allowed), "Change at least one registered parameter and freeze all other fields")
    require(all(BOUNDS[name][0] <= getattr(trial, name) <= BOUNDS[name][1] for name in allowed),
            "Circuit left the registered bounded domain")
    return trial, changed


def physical_parameters(plan, batch=None):
    if batch is None or batch["phase"] in (ANCHOR, MASKED):
        return incumbent(plan["task"])
    return candidate_parameters(plan["task"], batch["setting"]["circuit"], plan["search_stage"])[0]


def dispatch(plan):
    validate_plan(plan)
    task, batches = plan["task"], plan["batches"]
    fixed = PROTECTED[task]
    baseline_setting = batches[2]["setting"]
    candidate, = plan["candidates"]
    center = incumbent(task).to_dict() if task == "3class" else ExtendedCircuit().to_dict()
    require(plan["stage"] == DATA and plan["native_execution"] == BACKEND and plan["neural_seed"] == SEED
            and plan["reference_candidate"] == baseline_setting
            and baseline_setting["circuit"] == center and baseline_setting["evidence_case"] == CASE
            and baseline_setting["mapping_sha256"] == fixed["mapping"]
            and baseline_setting["gain"] == fixed["gain"] and baseline_setting["contrast"] == fixed["contrast"]
            and baseline_setting["window_ms"] == 1000.
            and candidate == dict(baseline_setting, id=plan["request_id"], circuit=physical_parameters(plan, batches[0]).to_dict())
            and tuple(b["phase"] for b in batches[:4]) == TECHNICAL
            and all(b["setting"] == candidate for b in batches[:2]) and batches[3]["setting"] == baseline_setting,
            "Protected sensory program, frozen reference or candidate changed")
    require(all(item and item["control"] == "background" for item in batches[0]["items"])
            and {item["control"] for item in batches[1]["items"]} == {"equal", "preferred"}, "Nominal controls changed")
    anchor = batches[2]["items"]
    require(all(anchor) and batches[3]["items"] == [item if slot % 2 == 0 else None for slot, item in enumerate(anchor)],
            "Protected exact and masked replay slots changed")
    sources, groups, seen = {}, set(), set()
    for batch in batches[4:]:
        origin = batch["protected_ref"], batch["protected_batch"]
        require(batch["phase"] == DATA and batch["setting"] == candidate and batch["protected_version"] == 1
                and origin[0] in fixed["refs"] and origin[1] >= fixed["batch"] and origin not in groups,
                "Original physical image group changed")
        groups.add(origin)
        for slot, item in enumerate(batch["items"]):
            index = item["index"]
            require(type(index) is int and 0 <= index < fixed["images"] and index not in seen
                    and item["repeat"] == 0 and item["split"] == "test_noisy" and item["expected_slot"] == slot
                    and item["label"] in range(int(task[0])) and item["noise_level"] in NOISES,
                    "Stimulus, label, repeat or physical replica slot changed")
            seen.add(index)
            sources.setdefault(item["source_id"], []).append((item["label"], item["noise_level"]))
    coverage = plan["coverage"]
    require(len(groups) == fixed["groups"] and sorted(seen) == list(range(fixed["images"])) == coverage["image_indices"]
            and len(seen) == coverage["native_data_paths"] and coverage["native_repeats_per_image"] == 1
            and coverage["repeat_ids"] == [0] and coverage["final_R10_confirmation"] is False
            and all(len(rows) == 5 and {n for _, n in rows} == NOISES and len({k for k, _ in rows}) == 1
                    for rows in sources.values())
            and Counter(rows[0][0] for rows in sources.values()) == {i: 36 for i in range(int(task[0]))},
            "Every original source and noise condition must be measured at R0")
    return dict(batches_by_gpu={str(gpu): list(range(gpu, len(batches), 2)) for gpu in (0, 1)},
                replay_batch_index=2, masked_replay_batch_index=3, replay_owner=0, native_plan_sha256=plan["plan_sha256"])


def preflight_job(job, root):
    plan = job["native_plan"]
    allocation = dispatch(plan)
    task, fixed = plan["task"], PROTECTED[plan["task"]]
    _, changes = candidate_parameters(task, plan["candidates"][0]["circuit"], plan["search_stage"])
    readout = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=fixed["gate"])
    require(job["tasks"] == [task] and job["n_choices"] == int(task[0]) and job["native_execution"] == BACKEND
            and job["circuit_variant"] == CIRCUIT_VARIANT and job["native_seed"] == SEED and job["recurrent_fitting"] is True
            and job["changed_parameters"] == changes and job["decision_readout"] == readout
            and job["expected_checkpoint_sha256"] == {task: fixed["checkpoint"]} and job["stimulus_envelope_ms"] == 1050.
            and job["required_docker_image"] == IMAGE and job["required_nvcc_version"] == "12.8.93"
            and all(job[k] is False for k in ("human_data_uploaded", "raw_human_records_included", "human_fitting",
                                             "snn_training", "connector_weights_changed")), "Protected native job changed")
    fixture = job["protected_anchor"]
    raw = fixture["raw"]
    require((raw["ref"], raw["version"], raw["batch"]) == (fixed["refs"][0], 1, fixed["batch"])
            and fixture["retained_slots"] == list(range(0, 20, 2)), "Exact protected replay fixture is required")
    bound(root, raw)
    bound(root, fixture["readout"])
    return allocation


class FrozenRates:
    def __init__(self, job, root):
        spec, task = job["descriptive_evidence"], job["tasks"][0]
        folder = spec["relative_directory"]
        fixed = PROTECTED[task]
        manifest = read(bound(root, dict(relative_path=f"{folder}/manifest.json", sha256=spec["manifest_sha256"])))
        require(manifest["schema"] == CAPSULE_SCHEMA and manifest["task"] == task
                and manifest["mapping_sha256"] == fixed["mapping"] and manifest["checkpoint_sha256"] == fixed["checkpoint"]
                and manifest["raw_human_rows_included"] is False, "Frozen mapping or portable input changed")
        raw = load_archive(bound(root, dict(relative_path=f"{folder}/evidence.npz", sha256=manifest["evidence_sha256"])))
        anchor = load_archive(bound(root, job["protected_anchor"]["raw"]))
        require(set(raw) == {"index", "input_evidence", "gain_hz"} and raw["index"].dtype == np.int64
                and np.array_equal(raw["index"], np.arange(fixed["images"]))
                and raw["input_evidence"].dtype == np.float64 and raw["input_evidence"].shape == (fixed["images"], 30, int(task[0]))
                and np.isfinite(raw["input_evidence"]).all() and np.all(raw["input_evidence"] >= 0)
                and raw["gain_hz"].shape == () and np.isfinite(raw["gain_hz"]) and float(raw["gain_hz"]) > 0.
                and np.array_equal(raw["gain_hz"], anchor["gain_hz"]), "Invalid frozen archive rates or scale")
        self.cases = {CASE: {"mapping_sha256": fixed["mapping"]}}
        self.evidence = raw["input_evidence"]
        self.gain = float(raw["gain_hz"])
        self.anchor = anchor["input_evidence"]
        ids = [item["index"] for item in job["native_plan"]["batches"][2]["items"]]
        require(np.array_equal(self.evidence[ids], self.anchor), "R0 rates no longer bind the exact replay stimulus")
        self.evidence.setflags(write=False)


def load_capsule(job, root):
    return FrozenRates(job, root)


def batch_input(capsule, batch, cfg, job, root):
    phase = batch["phase"]
    slots = [slot for slot, item in enumerate(batch["items"]) if item is not None]
    evidence = np.zeros((20, 30, cfg.n_choices), dtype=np.float64)
    for slot in slots:
        item = batch["items"][slot]
        evidence[slot] = (control_evidence(item, cfg.n_choices, capsule.gain) if phase in TECHNICAL[:2]
                          else capsule.evidence[item["index"]])
    parameters = physical_parameters(job["native_plan"], batch)
    metadata = ExtendedCircuit() if cfg.n_choices == 4 and phase in (ANCHOR, MASKED) else parameters
    schedule = construct_schedule(evidence, capsule.gain, offset_ms=1050.)
    require(metadata.to_dict() == batch["setting"]["circuit"] and schedule.shape == (30000, 20, cfg.n_choices)
            and not schedule[:500].any() and not schedule[10500:].any()
            and not schedule[:, sorted(set(range(20)) - set(slots))].any()
            and np.array_equal(schedule[STEPS[:-1]], (evidence*capsule.gain).transpose(1, 0, 2)),
            "Physical rates, clock, masking or applied circuit changed")
    return evidence, capsule.gain, slots, metadata, schedule
