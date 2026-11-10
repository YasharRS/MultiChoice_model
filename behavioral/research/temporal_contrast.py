"""Goal37 early-only sensory contrast on the frozen source_0 K3 circuit."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from behavioral.pilot.common import fingerprint, read, sha
from behavioral.research import column_joint as retained_plan
from bridge.incumbent_wang_capsule import EvidenceCapsule as Incumbent
from bridge.schedule import construct_schedule
from bridge.synaptic_image_capsule import batch_input as retained_input
from decision.inputs import RateSchedule

SCHEMA = "goal37_temporal_contrast_capsule_v1"
STAGE = "goal37_early_contrast_ownTRAIN_R1"
DATA_PHASE = "goal37_temporal_contrast_actual_image_R1"
PARENT_PHASE = retained_plan.PARENT_PHASE
BACKEND = "two_gpu_precontrast_temporal_contrast_v1"
EARLY_BINS = 9
EARLY_ELAPSED_MS = 300.0


def parameters(value):
    if set(value) != {"early_multiplier"}:
        raise ValueError("Only the declared early contrast multiplier may vary")
    multiplier = value["early_multiplier"]
    if isinstance(multiplier, bool) or multiplier not in (1.0, 0.5):
        raise ValueError("Goal37 contains only the identity and half-contrast arms")
    return dict(early_multiplier=float(multiplier))


def transform(evidence, multiplier):
    """Mix only the first nine bins, retaining the instantaneous class total."""
    e = np.asarray(evidence)
    parameters(dict(early_multiplier=multiplier))
    if (e.dtype != np.float64 or e.ndim != 3 or e.shape[1:] != (30, 3)
            or not np.isfinite(e).all() or np.any(e < 0)):
        raise ValueError("Ordered float64 nonnegative K3 evidence required")
    result = e.copy()
    if multiplier == 1.0:
        return result
    early = e[:, :EARLY_BINS]
    result[:, :EARLY_BINS] = multiplier * early + (1.0 - multiplier) * early.mean(axis=-1, keepdims=True)
    return result


class EvidenceCapsule:
    def __init__(self, root, manifest_sha256, task, checkpoint):
        self.root = Path(root).resolve()
        path = self.root / "manifest.json"
        if sha(path) != manifest_sha256:
            raise ValueError("Frozen temporal capsule bytes changed")
        m = read(path)
        if (m["schema"] != SCHEMA or task != "3class" or m["task"] != task
                or m["context"] != "source_0" or m["early_elapsed_ms"] != EARLY_ELAPSED_MS
                or m["identity"]["checkpoint_sha256"] != checkpoint
                or any(m[key] for key in ("raw_human_records_included", "human_response_targets_included",
                                         "SNN_training", "per_image_normalization", "probabilities_are_sensory_input"))):
            raise ValueError("Goal37 clock, task or training scope differs")
        parent = (self.root.parent / m["parent"]["directory"]).resolve()
        if not parent.is_relative_to(self.root.parent):
            raise ValueError("Temporal capsule parent escaped immutable source")
        self.base = Incumbent(parent, m["parent"]["manifest_sha256"], task, checkpoint)
        case = self.base.cases[m["parent"]["case"]]
        if (m["parent"]["case"] != "source_0" or m["parent"]["contrast"] != 0.25
                or case["mapping_sha256"] != m["parent"]["mapping_sha256"]
                or case["positive_scale95"] != m["parent"]["positive_scale95"]):
            raise ValueError("The exact protected K3 head, contrast and TRAIN scale are required")
        self.manifest = deepcopy(m)
        self.task, self.classes, self.samples = task, self.base.classes, self.base.samples
        self.cases = deepcopy(self.base.cases)
        self.settings = {}
        for name, point in m["points"].items():
            p = parameters(point["parameters"])
            if point["mapping_sha256"] != case["mapping_sha256"]:
                raise ValueError("Temporal input cannot change the connector")
            self.settings[name] = p
            self.cases[name] = deepcopy(case)
        if sorted(p["early_multiplier"] for p in self.settings.values()) != [0.5, 1.0]:
            raise ValueError("Exactly one paired baseline and one candidate required")
        self._signature = fingerprint(m)

    def verify(self):
        if fingerprint(self.manifest) != self._signature:
            raise ValueError("Runtime temporal capsule mutation")


load_capsule = EvidenceCapsule


def metadata_capsule(capsule, batch):
    return capsule if batch["setting"]["evidence_case"] in capsule.settings else capsule.base


def parent_input(capsule, batch, cfg):
    capsule.verify()
    name = batch["setting"]["evidence_case"]
    if name not in capsule.settings:
        return retained_input(capsule.base, batch, cfg)
    s, p = batch["setting"], capsule.manifest["parent"]
    if (cfg.n_choices != 3 or cfg.batch_size != 20 or cfg.dt_ms != 0.1
            or cfg.duration_ms != 3000 or cfg.stim_on_ms != 50 or cfg.stim_off_ms != 1050
            or s["gain"] != 16.0 or s["contrast"] != 1.0 or s["window_ms"] != 1000.0
            or s["circuit"] != p["circuit"] or s["mapping_sha256"] != p["mapping_sha256"]):
        raise ValueError("Frozen physical circuit, gain and input clock required")
    baseline = deepcopy(batch)
    baseline["setting"].update(evidence_case=p["case"], contrast=p["contrast"])
    return retained_input(capsule.base, baseline, cfg)


def batch_input(capsule, batch, cfg):
    original = parent_input(capsule, batch, cfg)
    name = batch["setting"]["evidence_case"]
    if name not in capsule.settings:
        return original
    e, gain, slots, physical, schedule, audit = original
    multiplier = capsule.settings[name]["early_multiplier"]
    result = transform(e, multiplier)
    changed_schedule = schedule.copy() if multiplier == 1.0 else construct_schedule(
        result, gain, dt_ms=0.1, duration_ms=3000.0, onset_ms=50.0, offset_ms=1050.0)
    RateSchedule(changed_schedule)
    if (not np.array_equal(result[:, EARLY_BINS:], e[:, EARLY_BINS:])
            or not np.array_equal(changed_schedule[3500:], schedule[3500:])
            or not np.allclose(result.sum(axis=-1), e.sum(axis=-1), rtol=1e-13, atol=1e-13)):
        raise ValueError("Temporal intervention changed late input or instantaneous class total")
    audit = deepcopy(audit)
    audit["spec"] = dict(evidence_case=name, mapping_sha256=capsule.cases[name]["mapping_sha256"],
                         parameters=capsule.settings[name])
    audit["temporal_input"] = dict(
        schema=SCHEMA, early_elapsed_ms=EARLY_ELAPSED_MS, elapsed_bin_count=EARLY_BINS,
        simulation_tick_start=500, simulation_tick_stop_exclusive=3500,
        simulation_ms=[50.0, 350.0], early_multiplier=multiplier,
        baseline_contrast=0.25, effective_early_contrast=0.25 * multiplier,
        instantaneous_class_total_preserved=True, late_input_byte_exact=True,
        connector_weights_changed=False, additional_random_draws=0)
    return result, gain, slots, physical, changed_schedule, audit


def independent_batch_input(capsule, batch, cfg):
    """Recheck producer input with an independently formed class-mixing matrix."""
    actual = batch_input(capsule, batch, cfg)
    name = batch["setting"]["evidence_case"]
    if name not in capsule.settings:
        return actual
    old = parent_input(capsule, batch, cfg)
    multiplier = capsule.settings[name]["early_multiplier"]
    matrix = multiplier * np.eye(3) + ((1.0 - multiplier) / 3.0) * np.ones((3, 3))
    expected = old[0].copy()
    expected[:, :9] = np.einsum("btk,kj->btj", old[0][:, :9], matrix)
    if (not np.allclose(actual[0], expected, rtol=1e-13, atol=1e-13)
            or not np.allclose(actual[4].sum(axis=-1), old[4].sum(axis=-1), rtol=1e-13, atol=1e-13)
            or not np.array_equal(actual[4][:500], old[4][:500])
            or not np.array_equal(actual[4][3500:], old[4][3500:])):
        raise ValueError("Independent early-only contrast or native Hz proof failed")
    if multiplier == 1.0 and (not np.array_equal(actual[0], old[0]) or not np.array_equal(actual[4], old[4])):
        raise ValueError("Identity temporal input is not byte exact")
    return actual


def verify_fixed_parent(raw, evidence, gain, job):
    return retained_plan.verify_fixed_parent(raw, evidence, gain, job)


def _retained_plan(plan):
    neutral = deepcopy(plan)
    neutral.update(stage=retained_plan.STAGE, native_execution=retained_plan.BACKEND)
    neutral.pop("temporal_input", None)
    for batch in neutral["batches"]:
        if batch["phase"] == DATA_PHASE:
            batch["phase"] = retained_plan.DATA_PHASE
    neutral.pop("plan_sha256")
    neutral["plan_sha256"] = fingerprint(neutral)
    return neutral


def dispatch(plan):
    if (plan["stage"] != STAGE or plan["native_execution"] != BACKEND
            or plan["temporal_input"] != dict(early_elapsed_ms=300.0, first_bins=9)
            or fingerprint({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]):
        raise ValueError("Registered Goal37 temporal plan differs")
    result = retained_plan.dispatch(_retained_plan(plan))
    result["native_plan_sha256"] = plan["plan_sha256"]
    return result


def native_seed_for_job(job):
    dispatch(job["native_plan"])
    if job["native_seed"] != retained_plan.NATIVE_SEED:
        raise ValueError("Original physical random seed required")
    return job["native_seed"]


def make_plan(capsule, task, spec):
    baseline_settings = {name: dict(u0=0.0, u1=0.0, log2_gain=0.0, contrast=0.25)
                         for name in capsule.settings}
    view = SimpleNamespace(samples=capsule.samples, settings=baseline_settings,
                           cases=capsule.cases, manifest=capsule.manifest)
    plan = retained_plan.make_plan(view, task, spec)
    plan.update(stage=STAGE, native_execution=BACKEND,
                temporal_input=dict(early_elapsed_ms=300.0, first_bins=9))
    for batch in plan["batches"]:
        if batch["phase"] == retained_plan.DATA_PHASE:
            batch["phase"] = DATA_PHASE
    plan.pop("plan_sha256")
    plan["plan_sha256"] = fingerprint(plan)
    dispatch(plan)
    return plan
