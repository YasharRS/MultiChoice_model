"""Goal37 composition-only input adapter for the existing K4 t5/a1.5 circuit."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from behavioral.pilot.common import sha
from behavioral.research import incumbent_precision_input as retained
from behavioral.research import incumbent_precision_plan as retained_plan
from behavioral.research.class_shared_coupling_input import compare_fixed_parent
from behavioral.research.paired_sensory_composition import STRENGTH, path_sign, redistribute
from bridge.schedule import construct_schedule
from decision.inputs import RateSchedule


DATA_PHASE = "goal37_composition_paired_k4_images"
EXACT_ANCHOR_PHASE = "goal37_composition_k4_t5_a1p5_r0_anchor"
MASKED_ANCHOR_PHASE = "goal37_composition_k4_t5_a1p5_r0_masked_anchor"
MODEL_MAPPING = "dcd5984b1f4b86c8f7614fb4fd9327025a512b61d472f55946bd0dd128bc5cba"
ANCHOR_SHA256 = "1e8d40b4ad07f8d0067b103fb838777673da1723089973eb406474bfecb2d132"
ANCHOR_REF = "ibrainbytes/wang-g34p-4c-a1p5-20261105t074200z"
ANCHOR_BATCH = 7
ANCHOR_MEMBER = "validation_evidence/paired_sensory/k4_t5_a1p5_r0.npz"
ANCHOR_READOUT_MEMBER = "validation_evidence/paired_sensory/k4_t5_a1p5_r0_selected_readout.npz"
ANCHOR_READOUT_SHA256 = "fda5b3205c3510a09cec174f266d15bd3ee0dfa7560563defe2db1f1b72de5bf"
MASKED_ANCHOR_BATCH = 8
MASKED_ANCHOR_SLOTS = tuple(range(0, 20, 2))
READOUT = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
               dwell_ms=50., gate_fraction=0.)
BOUNDARIES = np.rint(np.linspace(50., 1050., 31) / .1).astype(np.int64)


def metadata_capsule(capsule, batch):
    return retained.metadata_capsule(capsule, batch)


def _unchanged_variance_input(capsule, batch, cfg):
    """Reconstruct the a1.5 parent with the archived precision input code."""
    setting = batch["setting"]
    if (cfg.n_choices, cfg.batch_size, cfg.dt_ms, cfg.duration_ms, cfg.stim_on_ms, cfg.stim_off_ms) != (
            4, 20, .1, 3000., 50., 1050.):
        raise ValueError("Only the exact K4 t5/a1.5 native envelope is supported")
    if (setting["mapping_sha256"] != MODEL_MAPPING or setting["gain"] != 8.
            or setting["contrast"] != 1. or setting["window_ms"] != 1000.
            or setting["evidence_case"] != "class-shared-transfer"
            or setting["circuit"]["sensory_event_scale"] != 1.5):
        raise ValueError("The original t5 mapping, gain, clock and a1.5 event scale are fixed")
    if type(batch["index"]) is not int or batch["index"] < 4 or len(batch["items"]) != 20:
        raise ValueError("Invalid canonical K4 image batch")
    for slot, item in enumerate(batch["items"]):
        if item is not None and (item.get("split") != "test_noisy"
                or item.get("expected_slot") != slot or "control" in item
                or type(item.get("repeat")) is not int or item["repeat"] not in (0, 1, 2)):
            raise ValueError("Paired images must keep their original physical slots and repeats")
    neutral = deepcopy(batch)
    neutral["phase"] = retained_plan.DATA_PHASE
    return retained.batch_input(capsule, neutral, cfg)


def _candidate_input(evidence, gain, slots, schedule, items):
    # Take the actual physical rate samples from the original schedule. The
    # archived a1.5 path applies two multiplications/divisions in a fixed order.
    # Reconstructing these from e * gain can differ by an insignificant ULP.
    base_bins = schedule[BOUNDARIES[:-1]].transpose(1, 0, 2)
    signs = np.stack([path_sign(4, items[slot]["source_id"], items[slot]["repeat"]) for slot in slots])
    candidate = evidence.copy()
    transformed = redistribute(base_bins[slots], signs, STRENGTH, dt_s=.0001)
    candidate[slots] = transformed / gain
    changed_schedule = construct_schedule(candidate, gain, dt_ms=.1, duration_ms=3000.,
                                          onset_ms=50., offset_ms=1050.)
    changed_bins = changed_schedule[BOUNDARIES[:-1]].transpose(1, 0, 2)
    if (not np.array_equal(changed_bins == 0., base_bins == 0.)
            or not np.allclose(changed_bins.sum(axis=-1), base_bins.sum(axis=-1), rtol=1e-13, atol=1e-13)
            or not np.array_equal(changed_schedule[:BOUNDARIES[0]], schedule[:BOUNDARIES[0]])
            or not np.array_equal(changed_schedule[BOUNDARIES[-1]:], schedule[BOUNDARIES[-1]:])):
        raise ValueError("Composition changed instantaneous total drive, support, or sensory envelope")
    audit = dict(strength=STRENGTH, signs_by_physical_slot={str(s): signs[i].tolist() for i, s in enumerate(slots)},
                 initial_schedule_sha256=RateSchedule(schedule).sha256,
                 physical_schedule_sha256=RateSchedule(changed_schedule).sha256,
                 max_bin_total_hz_difference=float(np.max(np.abs(
                     changed_bins.sum(axis=-1) - base_bins.sum(axis=-1)))),
                 additional_native_random_draws=0,
                 conditional_sign_law_scope="Uniform ensemble has unchanged mean; finite realized paths need not.",
                 class_labels_used_in_perturbation=False)
    return candidate, changed_schedule, audit


def batch_input(capsule, batch, cfg):
    phase = batch["phase"]
    arm = batch.get("composition_arm")
    if phase not in (DATA_PHASE, EXACT_ANCHOR_PHASE, MASKED_ANCHOR_PHASE):
        if arm is not None:
            raise ValueError("Composition must never change a technical or nominal control")
        return retained.batch_input(capsule, batch, cfg)
    expected = ("baseline", "composition") if phase == DATA_PHASE else (None,)
    if arm not in expected:
        raise ValueError("Unregistered composition arm or altered historical anchor")
    evidence, gain, slots, physical, schedule, audit = _unchanged_variance_input(capsule, batch, cfg)
    if not slots:
        raise ValueError("An image arm must contain an actual physical slot")
    audit = dict(audit)
    if phase == EXACT_ANCHOR_PHASE:
        audit["exact_prior_t5_a1p5_anchor"] = True
        audit["technical_replay_not_scored_or_counted_as_extra_repetition"] = True
    elif phase == MASKED_ANCHOR_PHASE:
        if (batch["index"] != MASKED_ANCHOR_BATCH or tuple(slots) != MASKED_ANCHOR_SLOTS
                or np.any(schedule[:, 1::2]) or np.any(evidence[1::2])):
            raise ValueError("Masked neutral replay must keep even slots and silence odd sensory inputs")
        audit.update(masked_prior_t5_a1p5_anchor=True, source_batch=ANCHOR_BATCH,
                     retained_slots=list(slots), masked_slots=list(range(1, 20, 2)),
                     technical_replay_not_scored_or_counted_as_extra_repetition=True)
    elif arm == "baseline":
        audit["composition"] = dict(strength=0., byte_exact_native_parent=True, additional_native_random_draws=0)
    else:
        evidence, schedule, audit["composition"] = _candidate_input(evidence, gain, slots, schedule, batch["items"])
    return evidence, gain, slots, physical, schedule, audit


def independent_batch_input(capsule, batch, cfg):
    """Rebuild all candidate bins with pairwise rate differences as a separate check."""
    actual = batch_input(capsule, batch, cfg)
    if batch["phase"] not in (DATA_PHASE, EXACT_ANCHOR_PHASE, MASKED_ANCHOR_PHASE):
        return actual
    old_e, old_g, slots, old_parameters, old_schedule, _ = _unchanged_variance_input(capsule, batch, cfg)
    if actual[1] != old_g or actual[2] != slots or actual[3].to_dict() != old_parameters.to_dict():
        raise ValueError("Class composition cannot alter physical parameters, gain, or slots")
    if batch.get("composition_arm") != "composition":
        if not np.array_equal(actual[0], old_e) or not np.array_equal(actual[4], old_schedule):
            raise ValueError("Baseline or anchor lost exact physical equivalence")
        return actual
    for slot in slots:
        item = batch["items"][slot]
        signs = path_sign(4, item["source_id"], item["repeat"])
        for start, stop in zip(BOUNDARIES[:-1], BOUNDARIES[1:], strict=True):
            rates = old_schedule[start, slot]
            total = sum(rates)
            expected = np.zeros(4, dtype=np.float64)
            if total > 0:
                for target in range(4):
                    interaction = sum(rates[j] * (int(signs[target]) - int(signs[j])) for j in range(4))
                    expected[target] = rates[target] + STRENGTH * rates[target] * interaction / total
            if not np.allclose(actual[4][start:stop, slot], expected, atol=1e-12, rtol=1e-13):
                raise ValueError("Independent pairwise native Hz reconstruction disagrees")
    return actual


def _a1p5_archive(job, source_root):
    spec = job["exact_a1p5_anchor"]
    if spec != dict(relative_path=ANCHOR_MEMBER, sha256=ANCHOR_SHA256, ref=ANCHOR_REF,
                    version=1, batch=ANCHOR_BATCH):
        raise ValueError("Expected the registered exact prior a1.5 R0 activity artifact")
    root = Path(source_root).resolve() if source_root is not None else Path(__file__).resolve().parents[2]
    path = (root / ANCHOR_MEMBER).resolve()
    if not path.is_relative_to(root) or sha(path) != ANCHOR_SHA256:
        raise ValueError("Exact a1.5 R0 replay artifact changed or escaped the source")
    with np.load(path, allow_pickle=False) as archive:
        return root, {n: archive[n] for n in archive.files}


def verify_exact_a1p5_anchor(raw, evidence, gain, job, source_root=None):
    """Check a real archived a1.5 R0 batch independently of the older a1 anchor."""
    _, reference = _a1p5_archive(job, source_root)
    return dict(status="verified", anchor_sha256=ANCHOR_SHA256,
                checks=compare_fixed_parent(reference, raw, evidence, gain),
                source_ref=ANCHOR_REF, source_version=1, source_batch=ANCHOR_BATCH,
                technical_anchor_not_a_scored_new_trial=True)


def verify_masked_a1p5_anchor(raw, evidence, gain, valid, selected_readout, job, source_root=None):
    """Require exact retained-slot parity after zeroing odd-slot sensory input."""
    from behavioral.research.case_locked_readout import apply_policy
    from behavioral.research.dual_gpu import native_equal
    from decision.readout import causal_rates
    from decision.runner import _array_payload

    root, reference = _a1p5_archive(job, source_root)
    path = (root / ANCHOR_READOUT_MEMBER).resolve()
    if not path.is_relative_to(root) or sha(path) != ANCHOR_READOUT_SHA256:
        raise ValueError("Exact a1.5 R0 selected readout changed or escaped the source")
    with np.load(path, allow_pickle=False) as archive:
        original_readout = {name: archive[name] for name in archive.files}
    if tuple(valid) != MASKED_ANCHOR_SLOTS or job["decision_readout"] != READOUT:
        raise ValueError("Masked anchor changed its locked slots or policy")

    slots = list(MASKED_ANCHOR_SLOTS)
    actual = _array_payload(raw)
    retained_original = dict(reference, pool_counts=reference["pool_counts"][slots])
    retained_actual = dict(actual, pool_counts=actual["pool_counts"][slots])
    checks = native_equal(retained_original, retained_actual)
    original_rates = causal_rates(reference["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50)
    rebuilt = apply_policy(original_rates, reference["time_ms"], READOUT, window_ms=1000.)
    if (set(original_readout) != set(rebuilt) or set(selected_readout) != set(original_readout)
            or any(original_readout[name].dtype != rebuilt[name].dtype
                   or not np.array_equal(original_readout[name], rebuilt[name], equal_nan=True)
                   for name in rebuilt)):
        raise ValueError("Locked readout does not reproduce the archived original selected readout")
    readout_checks = {
        name: bool(selected_readout[name].shape == old.shape and selected_readout[name].dtype == old.dtype
                   and np.array_equal(selected_readout[name][slots], old[slots], equal_nan=True))
        for name, old in original_readout.items()
    }
    if (not checks["passed"] or not all(readout_checks.values()) or np.any(evidence[1::2])
            or not np.array_equal(reference["input_evidence"][slots], evidence[slots])
            or float(reference["gain_hz"]) != gain):
        raise ValueError("Masking changed retained-slot counts, selected readout, input or slot-0 rasters")
    return dict(status="verified", anchor_sha256=ANCHOR_SHA256, checks=checks,
                anchor_selected_readout_sha256=ANCHOR_READOUT_SHA256, selected_readout_checks=readout_checks,
                source_ref=ANCHOR_REF, source_version=1, source_batch=ANCHOR_BATCH,
                retained_slots=slots, masked_slots=list(range(1, 20, 2)), raster_slot=0,
                technical_anchor_not_a_scored_new_trial=True)
