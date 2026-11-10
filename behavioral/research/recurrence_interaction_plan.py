"""Owned three-parameter recurrent interaction; full noisy native R1 coverage."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as full_reference, NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items
from behavioral.research.recurrence_interaction_domain import circuit, key, ORDER
from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit

STAGE = "goal37_recurrence_interaction_full_noisy_source0_R1"
DATA_PHASE = "goal37_recurrence_interaction_full_noisy_native_R1"
PARENT_PHASE = "fixed_parent_native_anchor"
BACKEND = "two_gpu_goal37_recurrence_interaction_v1"
POINT_SCHEMA = "goal37_recurrence_interaction_point_v1"
HEADS = {"3class": "9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591",
         "4class": "03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c"}


def load_capsule(root, manifest_sha256, task, checkpoint_sha256):
    if task == "3class":
        from bridge.incumbent_wang_capsule import EvidenceCapsule
    elif task == "4class":
        from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule as EvidenceCapsule
    else:
        raise ValueError("Only original three/four-choice tasks")
    return EvidenceCapsule(root, manifest_sha256, task, checkpoint_sha256)


def make_plan(capsule, task, spec):
    if task not in HEADS or spec["task"] != task or spec["context"] != "source_0":
        raise ValueError("Original independent source_0 task required")
    k = int(task[0]); n = 180*k
    case = "source_0" if k == 3 else "causal-kernel"
    physical = circuit(task, spec["unit_point"])
    identity = key(task, "source_0", spec["unit_point"])
    if (len(capsule.samples["test_noisy"]) != n or capsule.cases[case]["mapping_sha256"] != HEADS[task]
            or spec["parameter_key"] != identity or spec["parameters"] != physical.to_dict()
            or spec["parameter_order"] != list(ORDER)):
        raise ValueError("Frozen input or registered three-coordinate physical identity differs")
    reference = deepcopy(spec["reference_candidate"])
    reference["circuit"] = ExtendedCircuit().to_dict()
    if (reference["evidence_case"] != "causal-kernel" or reference["contrast"] != 1
            or reference["gain"] != (16. if k == 3 else 8.) or reference["window_ms"] != 1000.
            or reference["mapping_sha256"] != capsule.cases["causal-kernel"]["mapping_sha256"]):
        raise ValueError("Retain exact original default visual raw-image anchor")
    original = full_reference(capsule, task, reference, shard_index=0, shard_count=1)
    items = reference_items(original, 0, n)
    candidate = dict(id="ri-" + identity[:12], gain=16. if k == 3 else 8., contrast=.25 if k == 3 else 1.,
                     window_ms=1000., evidence_case=case, mapping_sha256=HEADS[task], circuit=physical.to_dict())
    batches = deepcopy(spec["anchor_batches"])
    canonical = deepcopy(reference); canonical["circuit"] = SynapticCircuit().to_dict()
    if len(batches) != 3:
        raise ValueError("Background, preference and old visual raw anchor required")
    for i, batch in enumerate(batches):
        batch["setting"]["circuit"] = SynapticCircuit().to_dict()
        if batch["index"] != i or batch["phase"] != ("background_control", "rotating_control", "baseline_anchor")[i] or batch["setting"] != canonical:
            raise ValueError("Old default anchor/control program differs")
    for item in batches[2]["items"]:
        if item is None:
            continue
        sample = capsule.samples["test_noisy"][item["index"]]
        if item.get("repeat") != 0 or item.get("split") != "test_noisy" or "control" in item or any(item[p] != sample[p] for p in ("source_id", "label", "noise_level")):
            raise ValueError("Old raw anchor cannot become another behavioral repeat")
    parent = deepcopy(spec["parent_anchor_batch"])
    parent.update(index=3, phase=PARENT_PHASE)
    from behavioral.research.recurrence_interaction_domain import anchor
    expected_parent = deepcopy(candidate)
    expected_parent["circuit"] = anchor(task).to_dict()
    # Its original id is part of the archived raw metadata, not a new candidate.
    expected_parent["id"] = parent["setting"]["id"]
    if parent["setting"] != expected_parent or len(parent["items"]) != 20:
        raise ValueError("Exact protected current native anchor required")
    for slot, item in enumerate(parent["items"]):
        if item is None:
            continue
        sample = capsule.samples["test_noisy"][item["index"]]
        if item.get("repeat") != 0 or item.get("split") != "test_noisy" or "control" in item or any(item[p] != sample[p] for p in ("source_id", "label", "noise_level")) or item.get("expected_slot", slot) != slot:
            raise ValueError("Selected parent physical image/seed/slot differs")
    batches.append(parent)
    for phase in ("background_control", "rotating_control"):
        batch = deepcopy(next(b for b in batches if b["phase"] == phase))
        batch.update(index=len(batches), setting=deepcopy(candidate))
        batches.append(batch)
    ordered = [[] for _ in range(20)]
    for index in range(n):
        item = deepcopy(items[index]); item["role"] = "complete_presented_noisy_recurrence_interaction_R1"
        ordered[item["expected_slot"]].append(item)
    for offset in range(max(map(len, ordered))):
        batches.append(dict(index=len(batches), phase=DATA_PHASE, setting=deepcopy(candidate),
                            items=[v[offset] if offset < len(v) else None for v in ordered]))
    point = {name: deepcopy(spec[name]) for name in ("task", "context", "unit_point", "parameter_key", "parameters", "method",
             "trial_index", "evaluation_key", "optimizer_identity_sha256", "parameter_order")}
    point["schema"] = POINT_SCHEMA
    plan = dict(schema="human_pilot_native_plan_v1", stage=STAGE, task=task, seed=1729, neural_seed=NATIVE_SEED,
                batch_size=20, batches=batches, candidates=[candidate], reference_candidate=canonical,
                native_execution=BACKEND, human_outcomes_included=False, raw_human_records_included=False,
                human_supervised_connector=k == 3, connector_weights_changed=False, new_SNN_training=False,
                parameter_order=list(ORDER), point=point, parent_candidate=parent["setting"], owner=dict(context="source_0", task=task),
                coverage=dict(scope="all_presented_noisy_R1_recurrence_interaction", image_indices=list(range(n)),
                              noisy_images=n, source_images=36*k, candidate_ids=[candidate["id"]], native_repeats_per_image=1,
                              native_data_paths=n, full_presented_noisy_coverage=True, full_presented_stimulus_coverage=True,
                              clean_images_simulated=0, final_R10_confirmation=False),
                nominal_controls_precede_images=True, interpretation="Three-coordinate actual native measurements; ownTRAIN only may score human targets.",
                goal_complete=False)
    plan["plan_sha256"] = fingerprint(plan)
    dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    task = plan["task"]; n = 180*int(task[0]); point = plan["point"]; candidate, = plan["candidates"]
    case = "source_0" if task == "3class" else "causal-kernel"
    identity = key(task, "source_0", point["unit_point"])
    if (plan["stage"] != STAGE or plan["native_execution"] != BACKEND or plan["neural_seed"] != NATIVE_SEED
            or point["schema"] != POINT_SCHEMA or point["task"] != task or point["context"] != "source_0"
            or point["parameter_key"] != identity or point["parameter_order"] != list(ORDER)
            or point["parameters"] != circuit(task, point["unit_point"]).to_dict()
            or candidate["id"] != "ri-" + identity[:12] or candidate["circuit"] != point["parameters"]
            or candidate["mapping_sha256"] != HEADS[task]
            or (candidate["evidence_case"], candidate["gain"], candidate["contrast"], candidate["window_ms"])
               != (case, 16. if task == "3class" else 8., .25 if task == "3class" else 1., 1000.)
            or plan["owner"] != dict(task=task, context="source_0") or plan["parameter_order"] != list(ORDER)
            or plan["human_outcomes_included"] or plan["raw_human_records_included"]
            or plan["connector_weights_changed"] or plan["new_SNN_training"]
            or plan["human_supervised_connector"] != (task == "3class")
            or plan["coverage"]["image_indices"] != list(range(n)) or plan["coverage"]["native_data_paths"] != n
            or plan["coverage"]["native_repeats_per_image"] != 1 or plan["coverage"]["final_R10_confirmation"]
            or not plan["nominal_controls_precede_images"]):
        raise ValueError("Prospective three-dimensional full native identity differs")
    seen, controls, source_noise = set(), set(), {}
    for batch in plan["batches"]:
        if batch["index"] < 3:
            if batch["phase"] != ("background_control", "rotating_control", "baseline_anchor")[batch["index"]] or batch["setting"] != plan["reference_candidate"]:
                raise ValueError("Original default replay/control changed")
            continue
        if batch["index"] == 3:
            from behavioral.research.recurrence_interaction_domain import anchor
            if batch["phase"] != PARENT_PHASE or batch["setting"] != plan["parent_candidate"] or batch["setting"]["circuit"] != anchor(task).to_dict():
                raise ValueError("Current protected anchor phase differs")
            continue
        if batch["setting"] != candidate:
            raise ValueError("Foreign parameter identity entered this point")
        if batch["phase"] in ("background_control", "rotating_control"):
            if batch["phase"] in controls:
                raise ValueError("Duplicate point control")
            controls.add(batch["phase"]); continue
        if batch["phase"] != DATA_PHASE:
            raise ValueError("Foreign native phase")
        for slot,item in enumerate(batch["items"]):
            if item is None: continue
            if item["index"] in seen or item["repeat"] != 0 or item["expected_slot"] != slot or item["split"] != "test_noisy" or "control" in item:
                raise ValueError("Duplicate or displaced original image path")
            seen.add(item["index"]); source_noise.setdefault(item["source_id"], set()).add(item["noise_level"])
    if seen != set(range(n)) or controls != {"background_control", "rotating_control"} or len(source_noise) != 36*int(task[0]) or any(v != {.68,.74,.8,.86,.92} for v in source_noise.values()):
        raise ValueError("Incomplete original full noisy coverage")
    return dict(batches_by_gpu={str(g): list(range(g,len(plan["batches"]),2)) for g in (0,1)},
                replay_batch_index=2, replay_owner=0, parent_anchor_batch_index=3, native_plan_sha256=plan["plan_sha256"])


def native_seed_for_job(job):
    dispatch(job["native_plan"])
    if job["native_seed"] != NATIVE_SEED:
        raise ValueError("Original paired native seed required")
    return NATIVE_SEED


def reconstruct_plan(job, capsule):
    if (job.get("current_recurrence_interaction_v37") is not True or job.get("snn_training") is not False
            or job.get("human_data_uploaded") is not False or job.get("required_GPU_workers") != 2
            or job.get("native_execution") != BACKEND or job.get("human_supervised_connector") != (job["tasks"][0] == "3class")):
        raise ValueError("Explicit recurrence-interaction ownership required")
    plan = make_plan(capsule, job["tasks"][0], job["recurrence_interaction_design"])
    if plan != job["native_plan"]:
        raise ValueError("Immutable full native measurement plan differs")
    return plan
