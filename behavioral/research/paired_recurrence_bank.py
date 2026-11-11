"""Strict input and output contract for paired, cached-ON recurrence controls."""
from pathlib import Path

import numpy as np

from behavioral.pilot.common import read, sha, write
from behavioral.pilot.gpu import validate_plan
from bridge.schedule import construct_schedule
from decision.recurrence_ablation import RecurrenceCircuit


STAGE = "goal38_paired_recurrence_R3"
DATA_PHASE = "goal38_paired_recurrence_OFF_images"
BACKEND = "two_gpu_paired_recurrence_OFF_goal38_v1"
CIRCUIT_VARIANT = "true_recurrence_transmission_runtime_v30"
SCHEMA = "goal38_paired_recurrence_inputs_v1"
SEED = 2026110201
IMAGE_COUNTS = {"3class": 540, "4class": 720}
GAIN = {"3class": 16.0, "4class": 8.0}
ARCHIVED_GAIN_HZ = {"3class": 790.1098260153951, "4class": 283.06957658674565}
REPLAY_PHASE = "baseline_anchor"
ANCHOR_FIELDS = {"index", "repeat", "expected_slot", "split", "label", "noise_level", "source_id", "role"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dispatch(plan):
    """Bind each remaining OFF path to one original stream and physical slot."""
    validate_plan(plan)
    task = plan["task"]
    repeat = plan["repeat"]
    batches = plan["batches"]
    require(
        plan["schema"] == "human_pilot_native_plan_v1"
        and plan["stage"] == STAGE
        and plan["native_execution"] == BACKEND
        and task in IMAGE_COUNTS
        and type(repeat) is int
        and repeat in range(3)
        and plan["neural_seed"] == SEED
        and plan["human_outcomes_included"] is False
        and plan["raw_human_records_included"] is False
        and len(batches) >= 2,
        "Expected one nonempty immutable paired shard",
    )
    full_on = RecurrenceCircuit().to_dict()
    full_off = RecurrenceCircuit(recurrent_E_switch=0.0, recurrent_I_switch=0.0).to_dict()
    mapping = batches[0]["setting"]["mapping_sha256"]
    seen = set()
    for batch in batches:
        is_anchor = batch["index"] == 0
        setting = batch["setting"]
        require(
            batch["phase"] == (REPLAY_PHASE if is_anchor else DATA_PHASE)
            and setting["circuit"] == (full_on if is_anchor else full_off)
            and setting["mapping_sha256"] == mapping
            and setting["evidence_case"] == "causal-kernel"
            and setting["gain"] == GAIN[task]
            and setting["contrast"] == 1.0
            and setting["window_ms"] == 1000.0,
            "The frozen input or physical comparison changed",
        )
        occupied = False
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            occupied = True
            require(isinstance(item, dict) and set(item) <= ANCHOR_FIELDS, "Unexpected uploaded trial field")
            image = item["index"]
            require(
                type(image) is int and 0 <= image < IMAGE_COUNTS[task]
                and item["expected_slot"] == slot and item["split"] == "test_noisy",
                "Archived image or physical slot changed",
            )
            if not is_anchor:
                require(item["repeat"] == repeat and image not in seen, "Foreign or repeated data path")
                seen.add(image)
        require(occupied, "An empty batch cannot produce paired paths")
    coverage = plan["coverage"]
    require(
        coverage["native_data_paths"] == len(seen)
        and coverage["image_indices"] == sorted(seen),
        "Paired shard coverage changed",
    )
    return {
        "batches_by_gpu": {str(gpu): list(range(gpu, len(batches), 2)) for gpu in (0, 1)},
        "replay_batch_index": 0,
        "replay_owner": 0,
        "native_plan_sha256": plan["plan_sha256"],
    }


def validate_job(job):
    plan = job["native_plan"]
    dispatch(plan)
    require(
        job["tasks"] == [plan["task"]]
        and job["n_choices"] == int(plan["task"][0])
        and job["native_seed"] == SEED
        and job["gain_hz"] == ARCHIVED_GAIN_HZ[plan["task"]]
        and job["native_execution"] == BACKEND
        and job["required_GPU_workers"] == 2
        and job["circuit_variant"] == CIRCUIT_VARIANT
        and job["stimulus_envelope_ms"] == 1050.0
        and job["recurrent_fitting"] is False
        and job["snn_training"] is False
        and job["human_fitting"] is False
        and job["human_data_uploaded"] is False,
        "Expected the fixed native comparison with no human upload or fitting",
    )


class FrozenBatches:
    """Read only the bound evidence tensor for one registered shard."""

    def __init__(self, source, job):
        validate_job(job)
        source = Path(source).resolve()
        plan = job["native_plan"]
        task = plan["task"]
        path = source / "manifest.json"
        require(sha(path) == job["evidence_capsule"]["manifest_sha256"], "Evidence manifest changed")
        manifest = read(path)
        require(
            manifest["schema"] == SCHEMA and manifest["task"] == task
            and manifest["gain_hz"] == job["gain_hz"]
            and manifest["checkpoint_sha256"] == job["expected_checkpoint_sha256"][task]
            and manifest["mapping_sha256"] == plan["batches"][0]["setting"]["mapping_sha256"],
            "Frozen evidence origin changed",
        )
        shard = manifest["shards"][str(plan["repeat"])]
        expected_name = f"repeat_{plan['repeat']}.npz"
        require(shard["plan_sha256"] == plan["plan_sha256"] and shard["file"] == expected_name,
                "Evidence does not match the registered shard")
        path = source / expected_name
        require(sha(path) == shard["sha256"], "Paired sensory evidence changed")
        with np.load(path, allow_pickle=False) as archive:
            require(archive.files == ["input_evidence"], "Unexpected array in paired sensory evidence")
            evidence = archive["input_evidence"]
        require(
            evidence.shape == (len(plan["batches"]), 20, 30, int(task[0]))
            and evidence.dtype == np.float64 and np.isfinite(evidence).all()
            and np.all(evidence >= 0)
            and float(evidence.max()) * manifest["gain_hz"] * 0.1 / 1000.0 <= 1.0,
            "Invalid native evidence shape, precision or Hz range",
        )
        for batch, data in zip(plan["batches"], evidence):
            padded = [slot for slot, item in enumerate(batch["items"]) if item is None]
            require(not data[padded].any(), "A padded replica received sensory input")
        self.evidence = evidence
        self.evidence.setflags(write=False)
        self.shard_sha256 = shard["sha256"]
        self.gain_hz = manifest["gain_hz"]
        self.batches = plan["batches"]

    def batch_input(self, batch, cfg):
        index = batch["index"]
        require(batch == self.batches[index], "Input batch changed")
        require(cfg.seed == SEED and cfg.n_choices == self.evidence.shape[-1]
                and cfg.stim_on_ms == 50.0 and cfg.stim_off_ms == 1050.0
                and cfg.duration_ms == 3000.0 and cfg.dt_ms == 0.1
                and (cfg.batch_size, cfg.n_e, cfg.n_i, cfg.pool_size) == (20, 1600, 400, 240),
                "Native population geometry or physical clock changed")
        evidence = self.evidence[index]
        setting = batch["setting"]
        gain = self.gain_hz
        valid = [slot for slot, item in enumerate(batch["items"]) if item is not None]
        parameters = RecurrenceCircuit.from_dict(setting["circuit"])
        schedule = construct_schedule(evidence, gain, offset_ms=1050.0)
        return evidence, gain, valid, parameters, schedule, {"paired_input_sha256": self.shard_sha256}


def save_batch(folder, batch, raw, evidence, gain, valid, parameters, cfg, job, audit):
    """Preserve native spike counts and raster without synthesizing decisions."""
    from decision.runner import _array_payload

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "activity.npz"
    np.savez_compressed(path, **_array_payload(raw), input_evidence=evidence, gain_hz=gain)
    setting = batch["setting"]
    metadata = dict(
        batch,
        valid_slots=valid,
        padded_slots=[slot for slot in range(20) if slot not in valid],
        native_seed=cfg.seed,
        circuit_parameters=parameters.to_dict(),
        input_window_ms=[50.0, 1050.0],
        model_sha256=setting["mapping_sha256"],
        evidence_case=setting["evidence_case"],
        evidence_capsule_sha256=job["evidence_capsule"]["manifest_sha256"],
        bin_boundaries_ms=(np.rint(np.linspace(50.0, 1050.0, 31) / cfg.dt_ms) * cfg.dt_ms).tolist(),
        raster_slot=0,
        technical_replay=batch["phase"] == REPLAY_PHASE,
        artifacts={path.name: {"bytes": path.stat().st_size, "sha256": sha(path)}},
        **audit,
    )
    write(folder / "batch.json", metadata)
    return metadata

