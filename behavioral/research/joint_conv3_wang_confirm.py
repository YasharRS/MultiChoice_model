"""Physical three-repeat confirmation for the joint Conv3/Wang search."""

from collections import Counter, defaultdict

import numpy as np

from behavioral.pilot.gpu import validate_plan
from behavioral.research import joint_conv3_wang_native as screen
from bridge.schedule import construct_schedule


BACKEND = "two_gpu_joint_conv3_wang_confirmation_v1"
CIRCUIT_VARIANT = "joint_direct_conv3_rate_and_wang_v1"
DATA = "joint_conv3_wang_paired_R3"
WORKER_SCHEMA = "joint_conv3_wang_confirmation_gpu_report_v1"
REPEATS = (0, 1, 2)
ANCHOR, MASKED, TECHNICAL, SEED = screen.ANCHOR, screen.MASKED, screen.TECHNICAL, screen.SEED
CASE, REFERENCE_CASE, TICKS, PROTECTED = screen.CASE, screen.REFERENCE_CASE, screen.TICKS, screen.PROTECTED
require, bound, load_archive, verify_anchor = screen.require, screen.bound, screen.load_archive, screen.verify_anchor


def physical_parameters(plan, batch=None):
    if batch is not None and batch["phase"] == DATA and batch["setting"]["evidence_case"] == REFERENCE_CASE:
        reference = screen.reference_parameters(plan["task"])
        require(batch["setting"] == plan["reference_candidate"], "Protected missing-reference batch has changed")
        return reference
    return screen.physical_parameters(plan, batch)


def dispatch(plan):
    validate_plan(plan)
    task = plan["task"]
    k = int(task[0])
    fixed = PROTECTED[task]
    batches = plan["batches"]
    reference = plan["reference_candidate"]
    candidate, = plan["candidates"]
    candidate_circuit = screen.planned_candidate(plan).to_dict()
    digest = candidate["mapping_sha256"]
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
            "Confirmation circuit or protected reference identity changed")
    require(all(item and item["control"] == "background" for item in batches[0]["items"])
            and {item["control"] for item in batches[1]["items"]} == {"equal", "preferred"},
            "Confirmation nominal controls changed")
    anchor = batches[2]["items"]
    require(all(anchor) and batches[3]["items"] == [item if slot % 2 == 0 else None for slot, item in enumerate(anchor)],
            "Confirmation anchor slots changed")
    coverage = plan["coverage"]
    indices = coverage["image_indices"]
    expected = {(index, repeat) for index in indices for repeat in REPEATS}
    require(len(indices) == 30*k and len(expected) == 90*k and coverage["native_repeats_per_image"] == 3
            and coverage["panel_phase"] == "confirm", "Expected balanced paired confirmation")
    slots = {}
    metadata = {}
    seen = {CASE: set(), REFERENCE_CASE: set()}
    sources = defaultdict(set)
    groups = set()
    for batch in batches[4:]:
        arm = batch["setting"]["evidence_case"]
        key = arm, batch["protected_ref"], batch["protected_batch"], batch["paired_repeat"]
        require(batch["phase"] == DATA and batch["setting"] in (reference, candidate)
                and batch["protected_version"] == 1 and key not in groups
                and key[1] in fixed["refs"] and key[2] >= fixed["batch"] and key[3] in REPEATS
                and any(batch["items"]), "Unexpected confirmation batch ownership or repeat")
        groups.add(key)
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            index, repeat = item["index"], item["repeat"]
            pair = index, repeat
            require(pair in expected and pair not in seen[arm] and repeat == key[3]
                    and item["split"] == "test_noisy" and item["expected_slot"] == slot
                    and item["noise_level"] in screen.NOISES and item["label"] in range(k),
                    "Confirmation stimulus or replica slot changed")
            seen[arm].add(pair)
            metadata.setdefault(index, (item["source_id"], item["label"], item["noise_level"]))
            require(metadata[index] == (item["source_id"], item["label"], item["noise_level"]), "Repeat metadata differs")
            slots.setdefault(pair, (slot, item["original_slot"]))
            require(slots[pair] == (slot, item["original_slot"]) and slot == (item["original_slot"] + repeat) % 20,
                    "Paired reference or candidate did not retain the registered repeat slot")
            sources[item["source_id"]].add((item["label"], item["noise_level"]))
    encoded_missing = {tuple(key) for key in coverage["missing_reference_pairs"]}
    require(seen[CASE] == expected and seen[REFERENCE_CASE] == encoded_missing
            and len(expected) == coverage["candidate_paths"] and len(encoded_missing) == coverage["new_reference_paths"]
            and coverage["native_data_paths"] == len(expected) + len(encoded_missing)
            and all(len(row) == 5 and {n for _, n in row} == screen.NOISES
                    and len({class_id for class_id, _ in row}) == 1 for row in sources.values())
            and Counter(next(iter(row))[0] for row in sources.values()) == {class_id: 6 for class_id in range(k)},
            "Confirmation coverage changed")
    return dict(batches_by_gpu={str(gpu): list(range(gpu, len(batches), 2)) for gpu in (0, 1)},
                replay_batch_index=2, masked_replay_batch_index=3, replay_owner=0,
                native_plan_sha256=plan["plan_sha256"])


def preflight_job(job, root):
    plan = job["native_plan"]
    allocation = dispatch(plan)
    task = plan["task"]
    fixed = PROTECTED[task]
    fixture = job["protected_anchor"]
    raw = fixture["raw"]
    require(job["tasks"] == [task] and job["n_choices"] == int(task[0]) and job["native_execution"] == BACKEND
            and job["circuit_variant"] == CIRCUIT_VARIANT and job["recurrent_fitting"] is True
            and job["connector_weights_changed"] is True and job["human_data_uploaded"] is False
            and job["expected_checkpoint_sha256"][task] == fixed["checkpoint"]
            and job["decision_readout"] == dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
                                                dwell_ms=50., gate_fraction=fixed["gate"])
            and job["stimulus_envelope_ms"] == 1050. and job["required_nvcc_version"] == "12.8.93"
            and job["native_seed"] == SEED and (raw["ref"], raw["version"], raw["batch"]) == (fixed["refs"][0],1,fixed["batch"])
            and fixture["retained_slots"] == [i for i,item in enumerate(plan["batches"][3]["items"]) if item],
            "Joint confirmation changed exact physical worker or anchor")
    for member in (raw, fixture["readout"]):
        bound(root, member)
    return allocation


def load_capsule(job, root):
    return screen.load_capsule(job, root)


def batch_input(capsule, batch, cfg, job, root):
    phase = batch["phase"]
    if phase in TECHNICAL:
        return screen.batch_input(capsule, batch, cfg, job, root)
    require(phase == DATA, "Unexpected confirmation phase")
    slots = [slot for slot, item in enumerate(batch["items"]) if item is not None]
    evidence = np.zeros((20, 30, cfg.n_choices), dtype=np.float64)
    arm = batch["setting"]["evidence_case"]
    if arm == CASE:
        gain = 1.
        key = "direct_hz"
    else:
        require(arm == REFERENCE_CASE, "Unknown confirmation arm")
        gain = 1.
        key = "reference_hz"
    for slot in slots:
        evidence[slot] = capsule.data[key][capsule.rows[batch["items"][slot]["index"]]]
    physical = physical_parameters(job["native_plan"], batch)
    metadata = physical
    if arm == REFERENCE_CASE and cfg.n_choices == 4:
        from decision.extended import ExtendedCircuit
        metadata = ExtendedCircuit()
    schedule = construct_schedule(evidence, gain, offset_ms=1050.)
    require(metadata.to_dict() == batch["setting"]["circuit"]
            and schedule.shape == (30000,20,cfg.n_choices)
            and not schedule[:500].any() and not schedule[10500:].any()
            and not schedule[:, sorted(set(range(20)) - set(slots))].any()
            and np.array_equal(schedule[TICKS[:-1]], evidence.transpose(1,0,2)),
            "Confirmation physical inputs or padding differ")
    return evidence, gain, slots, metadata, schedule
