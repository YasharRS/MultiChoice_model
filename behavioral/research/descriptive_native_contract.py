"""Input and archived-path checks for the full-corpus descriptive native pilots."""

from collections import Counter
from pathlib import Path

import numpy as np

from behavioral.pilot.common import sha
from behavioral.pilot.gpu import validate_plan
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.dual_gpu import native_equal
from behavioral.research.intrinsic_plan import control_evidence
from bridge.descriptive_native_capsule import CASE, REFERENCE_CASE, DescriptiveNativeEvidence
from bridge.schedule import construct_schedule
from decision.extended import ExtendedCircuit
from decision.readout import causal_rates
from decision.synaptic_precision import SynapticCircuit


BACKEND = "two_gpu_goal38_descriptive_shared_head_v1"
CIRCUIT_VARIANT = "protected_physics_descriptive_head_v1"
DATA = "goal38_descriptive_shared_head_paired_R0"
ANCHOR = "protected_exact_anchor"
MASKED = "protected_masked_anchor"
TECHNICAL = ("background_control", "rotating_control", ANCHOR, MASKED)
SEED = 2026110201
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
NOISES = {.68, .74, .8, .86, .92}

PROTECTED = {
    "3class": dict(gain=16., contrast=.25, gate=.25, groups=27, images=540, batch=5,
        mapping="9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591",
        checkpoint="616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966",
        refs=("aahm18766/wang-g33ax-3c-t11-20261104t233000z",)),
    "4class": dict(gain=8., contrast=1., gate=0., groups=36, images=720, batch=2,
        mapping="03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c",
        checkpoint="295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b",
        refs=("yasharrshahir/wang-r10-4c-s0-20261101t213001z", "aahm18766/wang-r10-4c-s1-20261101t213001z",
              "ibrainbytes/wang-r10-4c-s2-20261101t213001z")),
}


def require(test, message):
    if not test:
        raise ValueError(message)


def bound(root, spec):
    path = (root / spec["relative_path"]).resolve(strict=True)
    require(path.is_relative_to(root) and sha(path) == spec["sha256"], "Protected archive member changed")
    return path


def load_archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def physical_parameters(plan):
    circuit = plan["batches"][0]["setting"]["circuit"]
    if plan["task"] == "3class":
        expected = SynapticCircuit(tau_nmda_ms=100.64713821411132, background_scale=.9996754301786422,
            excitatory_tau_ms=19.486701097488403, nmda_conductance_scale=.9953058230876922,
            inhibitory_tau_ms=10.026269855499267, gaba_decay_ms=4.886333732604981)
        require(circuit == expected.to_dict(), "Protected K3 t11 physical parameters changed")
        return expected
    physical = SynapticCircuit()
    expected = ExtendedCircuit().to_dict()
    require(circuit == expected and {k: physical.to_dict()[k] for k in expected} == expected,
            "Protected K4 default physical parameters changed")
    return physical


def dispatch(plan):
    validate_plan(plan)
    batches = plan["batches"]
    task = plan["task"]
    fixed = PROTECTED[task]
    k = int(task[0])
    reference = batches[0]["setting"]
    candidate, = plan["candidates"]
    mapping = candidate["mapping_sha256"]
    require(plan["stage"] == DATA and plan["native_execution"] == BACKEND and plan["neural_seed"] == SEED
            and tuple(b["phase"] for b in batches[:4]) == TECHNICAL
            and all(b["setting"] == reference for b in batches[:4])
            and reference["evidence_case"] == REFERENCE_CASE and reference["mapping_sha256"] == fixed["mapping"]
            and reference["gain"] == fixed["gain"] and reference["contrast"] == fixed["contrast"]
            and reference["window_ms"] == 1000. and len(mapping) == 64 and mapping != fixed["mapping"]
            and candidate == dict(reference, id=candidate["id"], evidence_case=CASE, mapping_sha256=mapping),
            "Fixed protected settings or candidate identity changed")
    physical_parameters(plan)
    require(all(item and item["control"] == "background" for item in batches[0]["items"])
            and all(item and item["control"] in ("equal", "preferred") for item in batches[1]["items"]),
            "Both protected nominal controls required")
    anchor = batches[2]["items"]
    require(all(anchor) and batches[3]["items"] == [item if slot % 2 == 0 else None for slot, item in enumerate(anchor)],
            "Protected full and retained-slot replay support changed")

    groups, sources, seen = set(), {}, set()
    for batch in batches[4:]:
        group = batch["protected_ref"], batch["protected_batch"]
        require(batch["phase"] == DATA and batch["setting"] == candidate and batch["protected_version"] == 1
                and group[0] in fixed["refs"] and group not in groups and group[1] >= fixed["batch"]
                and any(item is not None for item in batch["items"]), "An original physical data group changed")
        groups.add(group)
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            i = item["index"]
            require(type(i) is int and 0 <= i < fixed["images"] and i not in seen
                    and item["split"] == "test_noisy" and item["repeat"] == 0 and item["expected_slot"] == slot
                    and item["noise_level"] in NOISES and item["label"] in range(k),
                    "An exact original image or replica slot changed")
            seen.add(i)
            sources.setdefault(item["source_id"], []).append((item["label"], item["noise_level"]))
    coverage = plan["coverage"]
    require(len(groups) == fixed["groups"] and len(seen) == coverage["native_data_paths"] == fixed["images"]
            and sorted(seen) == coverage["image_indices"] and coverage["native_repeats_per_image"] == 1
            and coverage["final_R10_confirmation"] is False
            and all(len(rows) == 5 and {n for _, n in rows} == NOISES and len({c for c, _ in rows}) == 1
                    for rows in sources.values())
            and Counter(rows[0][0] for rows in sources.values()) == {label:36 for label in range(k)},
            "Full original source and noise support required")
    return dict(batches_by_gpu={str(gpu): list(range(gpu, len(batches), 2)) for gpu in (0, 1)},
                replay_batch_index=2, masked_replay_batch_index=3, replay_owner=0,
                native_plan_sha256=plan["plan_sha256"])


def load_capsule(job, root):
    spec = job["descriptive_evidence"]
    path = (root / spec["relative_directory"]).resolve(strict=True)
    require(path.is_dir() and path.is_relative_to(root), "Portable descriptive capsule escaped the source")
    task = job["native_plan"]["task"]
    capsule = DescriptiveNativeEvidence(path, spec["manifest_sha256"], task)
    require(capsule.manifest["frozen_checkpoint_sha256"] == PROTECTED[task]["checkpoint"]
            and capsule.cases[CASE]["mapping_sha256"] == job["native_plan"]["candidates"][0]["mapping_sha256"]
            and capsule.cases[REFERENCE_CASE]["mapping_sha256"] == PROTECTED[task]["mapping"],
            "Descriptive evidence, original checkpoint or actual head hash changed")
    return capsule


def preflight_job(job, root):
    plan = job["native_plan"]
    allocation = dispatch(plan)
    task = plan["task"]
    k = int(task[0])
    fixed = PROTECTED[task]
    readout = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50.,
                   gate_fraction=fixed["gate"])
    require(job["tasks"] == [task] and job["n_choices"] == k and job["native_execution"] == BACKEND
            and job["circuit_variant"] == CIRCUIT_VARIANT and job["recurrent_fitting"] is False
            and job["human_data_uploaded"] is False and job["expected_checkpoint_sha256"][task] == fixed["checkpoint"]
            and job["decision_readout"] == readout and job["stimulus_envelope_ms"] == 1050.
            and job["required_docker_image"] == IMAGE and job["required_nvcc_version"] == "12.8.93"
            and job["native_seed"] == SEED, "Original protected configuration and readout required")
    fixture = job["protected_anchor"]
    raw = fixture["raw"]
    require((raw["ref"], raw["version"], raw["batch"]) == (fixed["refs"][0], 1, fixed["batch"])
            and fixture["retained_slots"] == [i for i, item in enumerate(plan["batches"][3]["items"]) if item],
            "Archived replay path or mask changed")
    bound(root, raw)
    bound(root, fixture["readout"])
    return allocation


def batch_input(capsule, batch, cfg, job, root):
    phase, setting = batch["phase"], batch["setting"]
    k = cfg.n_choices
    name = setting["evidence_case"]
    gain = capsule.gain_hz(name, setting["gain"])
    e = np.zeros((20, 30, k), dtype=np.float64)
    valid = [slot for slot, item in enumerate(batch["items"]) if item is not None]
    if phase in (ANCHOR, MASKED):
        archive = load_archive(bound(root, job["protected_anchor"]["raw"]))
        original = archive["input_evidence"]
        require(original.shape == e.shape and original.dtype == e.dtype and gain == float(archive["gain_hz"]),
                "Protected archived anchor input geometry or scale changed")
        # Use exact archived input bytes for technical replay, independently
        # checking the capsule representation and fixed contrast at every slot.
        for slot in valid:
            raw = capsule.evidence(name, batch["items"][slot])
            contrast = setting["contrast"]
            reconstructed = raw if contrast == 1. else contrast*raw + (1.-contrast)*raw.mean(axis=-1, keepdims=True)
            require(np.allclose(original[slot], reconstructed, rtol=1e-12, atol=1e-12),
                    "Protected anchor no longer matches frozen evidence")
            e[slot] = original[slot]
    elif phase in TECHNICAL[:2]:
        for slot in valid:
            e[slot] = control_evidence(batch["items"][slot], k, gain)
    else:
        require(phase == DATA and name == CASE, "Unregistered data arm")
        for slot in valid:
            raw = capsule.evidence(name, batch["items"][slot])
            contrast = setting["contrast"]
            e[slot] = raw if contrast == 1. else contrast*raw + (1.-contrast)*raw.mean(axis=-1, keepdims=True)
    schedule = construct_schedule(e, gain, offset_ms=1050.)
    physical = physical_parameters(job["native_plan"])
    metadata = physical if k == 3 else ExtendedCircuit()
    require(metadata.to_dict() == setting["circuit"] and physical.sensory_event_scale == 1.
            and physical.ampa_decay_ms == 2. and schedule.shape == (30000, 20, k)
            and not np.any(schedule[:500]) and not np.any(schedule[10500:]),
            "Physical rates, clock or applied circuit differ")
    return e, gain, valid, metadata, schedule


def verify_anchor(raw, selected, job, root, slots=None):
    fixture = job["protected_anchor"]
    spec = fixture["raw"]
    original = load_archive(bound(root, spec))
    old_readout = load_archive(bound(root, fixture["readout"]))
    rebuilt = apply_policy(causal_rates(original["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50),
                           original["time_ms"], job["decision_readout"], window_ms=1000.)
    keep = list(range(20)) if slots is None else slots
    omitted = sorted(set(range(20)) - set(keep))
    require(slots is None or slots == fixture["retained_slots"], "Protected mask changed")
    require(set(rebuilt) == set(old_readout) == set(selected), "Protected selected readout fields changed")

    def equal(a, b):
        return a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)

    readout = {key: equal(old_readout[key], rebuilt[key]) and equal(old_readout[key][keep], selected[key][keep])
               for key in rebuilt}
    checks = native_equal(dict(original, pool_counts=original["pool_counts"][keep]),
                          dict(raw, pool_counts=raw["pool_counts"][keep]))
    require(checks["passed"] and all(readout.values()) and float(raw["gain_hz"]) == float(original["gain_hz"])
            and np.array_equal(original["input_evidence"][keep], raw["input_evidence"][keep])
            and not np.any(raw["input_evidence"][omitted]),
            "Protected counts, slot-0 rasters, exact readout, or archived input did not replay")
    return dict(status="verified", source_ref=spec["ref"], source_version=1, source_batch=spec["batch"],
                anchor_sha256=spec["sha256"], anchor_selected_readout_sha256=fixture["readout"]["sha256"], checks=checks,
                selected_readout_checks=readout, retained_slots=keep, masked_slots=omitted, raster_slot=0,
                technical_anchor_not_a_scored_new_trial=True)

