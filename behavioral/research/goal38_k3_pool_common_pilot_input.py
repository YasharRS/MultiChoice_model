"""Verify the immutable protected K3 pool-common sensory pilot inputs."""
from pathlib import Path

import numpy as np

from behavioral.pilot.common import read, sha
from behavioral.pilot.gpu import validate_plan
from behavioral.research.descriptive_native_contract import PROTECTED, physical_parameters
from behavioral.research.paired_recurrence_bank import save_batch
from bridge.schedule import construct_schedule


STAGE = "goal38_K3_t11_pool_common_R3"
DATA_PHASE = "goal38_k3_t11_pool_common_images"
BACKEND = "two_gpu_K3_t11_pool_common_goal38_v1"
CIRCUIT_VARIANT = "protected_K3_t11_pool_common_sensory_v1"
SCHEMA = "goal38_K3_t11_pool_common_inputs_v1"
SEED = 2026110201
GAIN_HZ = 596.4574827747628
RHO = 1 / 239
REPLAY_PHASE = "baseline_anchor"
MAPPING = "a66f3ce1ed92144ac4ede586436ae3b97194142b1d20be194eb1e3b8dcb0dfe6"
CHECKPOINT = PROTECTED["3class"]["checkpoint"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dispatch(plan):
    validate_plan(plan)
    batches = plan["batches"]
    repeat = plan["repeat"]
    require(
        plan["schema"] == "human_pilot_native_plan_v1"
        and plan["stage"] == STAGE and plan["native_execution"] == BACKEND
        and plan["task"] == "3class" and type(repeat) is int and repeat in range(3)
        and plan["neural_seed"] == SEED and plan["raw_human_records_included"] is False
        and len(batches) == 14,
        "Expected one protected K3 repeat, technical anchor and 13 archived image batches",
    )
    reference = batches[0]["setting"]
    physical_parameters(plan)
    require(reference["mapping_sha256"] == MAPPING and reference["evidence_case"] == "class-column-center"
            and reference["gain"] == 16. and reference["contrast"] == 1. and reference["window_ms"] == 1000.,
            "Archived neutral t11 sensory program differs")
    scored = []
    for batch in batches:
        is_anchor = batch["index"] == 0
        require(batch["phase"] == (REPLAY_PHASE if is_anchor else DATA_PHASE) and batch["setting"] == reference,
                "Unexpected phase or change to the protected t11 circuit")
        indices = []
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            require(set(item) == {"index", "repeat", "expected_slot", "split"}
                    and type(item["index"]) is int and 0 <= item["index"] < 540
                    and item["repeat"] == repeat and item["expected_slot"] == slot and item["split"] == "test_noisy",
                    "Archived visual stimulus/slot mismatch or extra uploaded trial fields")
            indices.append(item["index"])
        require(bool(indices) and (not is_anchor or len(indices) == 20), "Empty data batch or incomplete replay anchor")
        if not is_anchor:
            scored.extend(indices)
    require(len(scored) == len(set(scored)) == plan["coverage"]["native_data_paths"] == 150
            and sorted(scored) == plan["coverage"]["image_indices"], "TRAIN repeat coverage changed")
    return dict(batches_by_gpu={str(i): list(range(i, len(batches), 2)) for i in (0, 1)},
                replay_batch_index=0, replay_owner=0, native_plan_sha256=plan["plan_sha256"])


def validate_job(job):
    plan = job["native_plan"]
    dispatch(plan)
    require(
        job["tasks"] == ["3class"] and job["n_choices"] == 3
        and job["native_seed"] == SEED and job["gain_hz"] == GAIN_HZ
        and job["native_execution"] == BACKEND and job["required_GPU_workers"] == 2
        and job["circuit_variant"] == CIRCUIT_VARIANT and job["stimulus_envelope_ms"] == 1050.
        and job["expected_checkpoint_sha256"] == {"3class": CHECKPOINT}
        and all(job[field] is False for field in ("recurrent_fitting", "snn_training", "human_fitting", "human_data_uploaded")),
        "Expected the unchanged protected t11 circuit and no remote human data or fitting",
    )


class FrozenBatches:
    """Load exactly one archived repeat without local trial metadata or targets."""

    def __init__(self, source, job):
        validate_job(job)
        source = Path(source).resolve()
        plan = job["native_plan"]
        path = source / "manifest.json"
        require(sha(path) == job["evidence_capsule"]["manifest_sha256"], "Evidence manifest changed")
        manifest = read(path)
        require(manifest["schema"] == SCHEMA and manifest["task"] == "3class"
                and manifest["gain_hz"] == GAIN_HZ and manifest["checkpoint_sha256"] == CHECKPOINT
                and manifest["mapping_sha256"] == MAPPING and manifest["plan_sha256"] == plan["plan_sha256"],
                "Protected t11 evidence origin differs")
        path = source / f"repeat_{plan['repeat']}.npz"
        digest = sha(path)
        require(manifest["file"] == path.name and digest == manifest["sha256"], "Archived schedule bytes changed")
        with np.load(path, allow_pickle=False) as archive:
            require(archive.files == ["input_evidence"], "Unexpected input array")
            evidence = archive["input_evidence"]
        require(evidence.shape == (len(plan["batches"]), 20, 30, 3) and evidence.dtype == np.float64
                and np.isfinite(evidence).all() and np.all(evidence >= 0)
                and float(evidence.max()) * GAIN_HZ * .1 / 1000. <= 1., "Native evidence geometry, precision or Hz range differs")
        for batch, data in zip(plan["batches"], evidence, strict=True):
            padded = [slot for slot, item in enumerate(batch["items"]) if item is None]
            require(not data[padded].any(), "A padded replica received sensory input")
        evidence.setflags(write=False)
        self.evidence = evidence
        self.digest = digest
        self.batches = plan["batches"]
        self.physical = physical_parameters(plan)

    def batch_input(self, batch, cfg):
        index = batch["index"]
        require(batch == self.batches[index] and cfg.seed == SEED and cfg.n_choices == 3
                and cfg.stim_on_ms == 50. and cfg.stim_off_ms == 1050. and cfg.duration_ms == 3000. and cfg.dt_ms == .1
                and (cfg.batch_size, cfg.n_e, cfg.n_i, cfg.pool_size) == (20, 1600, 400, 240),
                "Protected t11 slot geometry or physical clock changed")
        evidence = self.evidence[index]
        valid = [slot for slot, item in enumerate(batch["items"]) if item is not None]
        schedule = construct_schedule(evidence, GAIN_HZ, offset_ms=1050.)
        return evidence, GAIN_HZ, valid, self.physical, schedule, {"paired_input_sha256": self.digest}
