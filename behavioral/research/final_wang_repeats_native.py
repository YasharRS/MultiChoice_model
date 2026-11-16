"""Protected scope for paired full-corpus Wang repeat extensions."""

from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np

from behavioral.pilot.common import sha, write
from behavioral.pilot.gpu import validate_plan
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.case_parallel_gpu import save_batch as full_save, validate_counts
from behavioral.research.final_wang_native import (
    ANCHOR, MASKED, PROTECTED, SEED, TECHNICAL, FrozenRates, bound, candidate_parameters,
    incumbent, load_archive, physical_parameters, require, verify_anchor,
    batch_input as locked_input,
)
from decision.readout import causal_rates


BACKEND = "two_gpu_final_wang_paired_repeats_v1"
CIRCUIT_VARIANT = "frozen_t11_W0_paired_repeated_sensory_schedule"
DATA = "final_wang_paired_repeat"
WORKER_SCHEMA = "final_wang_paired_repeats_gpu_report_v1"


def dispatch(plan):
    validate_plan(plan)
    task = plan["task"]
    fixed = PROTECTED[task]
    batches, center = plan["batches"], plan["reference_candidate"]
    candidate, = plan["candidates"]
    coverage = plan["coverage"]
    repeats = coverage["repeat_ids"]
    seed = plan["neural_seed"]
    require(plan["stage"] == DATA and plan["native_execution"] == BACKEND
            and plan["raw_human_records_included"] is False
            and 0 < seed < 2**32 and repeats == sorted(set(repeats))
            and bool(repeats) and all(1 <= i <= 9 for i in repeats),
            "Immutable paired shard and actual reference RNG seed required")
    require(tuple(batch["phase"] for batch in batches[:4]) == TECHNICAL
            and all(batch["setting"] == candidate for batch in batches[:2])
            and all(batch["setting"] == center for batch in batches[2:4])
            and candidate == dict(center, id=plan["request_id"],
                                  circuit=candidate_parameters(task, candidate["circuit"], plan["search_stage"])[0].to_dict())
            and center["mapping_sha256"] == fixed["mapping"]
            and center["gain"] == fixed["gain"] and center["contrast"] == fixed["contrast"]
            and center["window_ms"] == 1000.,
            "Original sensory evidence, nominal controls and incumbent replay are mandatory")
    require(all(row and row["control"] == "background" for row in batches[0]["items"])
            and {row["control"] for row in batches[1]["items"] if row} == {"equal", "preferred"}
            and all(batches[2]["items"])
            and batches[3]["items"] == [item if i % 2 == 0 else None for i, item in enumerate(batches[2]["items"])],
            "The full and masked original replay slots and controls must be retained")
    seen, groups, slots = set(), set(), defaultdict(set)
    for batch in batches[4:]:
        origin = (batch["protected_ref"], batch["protected_version"], batch["protected_batch"])
        require(batch["phase"] == DATA and batch["setting"] == candidate and origin not in groups
                and origin[1] == 1 and batch["native_seed"] == seed and all(batch["items"]),
                "Each complete physical archive batch must run exactly once")
        groups.add(origin)
        for slot, row in enumerate(batch["items"]):
            index, repeat = row["index"], row["repeat"]
            require(0 <= index < fixed["images"] and repeat in repeats and (index, repeat) not in seen
                    and row["expected_slot"] == slot and row["split"] == "test_noisy"
                    and slot not in slots[index], "Native repeat stimulus or replica stream reused")
            seen.add((index, repeat))
            slots[index].add(slot)
    require(seen == {(i, r) for i in range(fixed["images"]) for r in repeats}
            and coverage["native_data_paths"] == len(seen)
            and coverage["image_indices"] == list(range(fixed["images"])),
            "Complete presented-stimulus coverage required per requested repeat")
    return dict(batches_by_gpu={str(g): list(range(g, len(batches), 2)) for g in (0, 1)},
                replay_batch_index=2, masked_replay_batch_index=3, replay_owner=0,
                native_plan_sha256=plan["plan_sha256"])


def preflight_job(job, root):
    task, plan = job["tasks"][0], job["native_plan"]
    allocation = dispatch(plan)
    fixed = PROTECTED[task]
    decision = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
                    dwell_ms=50., gate_fraction=fixed["gate"])
    fixture = job["protected_anchor"]
    source = fixture["raw"]
    anchor = plan["batches"][2]
    require(job["native_execution"] == BACKEND and job["circuit_variant"] == CIRCUIT_VARIANT
            and job["native_seed"] == source["seed"] == plan["neural_seed"]
            and job["required_GPU_workers"] == 2 and job["required_nvcc_version"] == "12.8.93"
            and job["decision_readout"] == decision and job["n_choices"] == int(task[0])
            and job["expected_checkpoint_sha256"] == {task: fixed["checkpoint"]}
            and all(job[n] is False for n in ("human_data_uploaded", "raw_human_records_included", "human_fitting",
                                              "snn_training", "connector_weights_changed"))
            and (source["ref"], source["version"], source["batch"]) ==
                (anchor["protected_ref"], anchor["protected_version"], anchor["protected_batch"])
            and fixture["retained_slots"] == list(range(0, 20, 2)),
            "Exact archived seed/slot replay and private no-human execution contract required")
    bound(root, source)
    bound(root, fixture["readout"])
    return allocation


def load_capsule(job, root):
    return FrozenRates(job, root)


def batch_input(capsule, batch, cfg, job, root):
    require(cfg.seed == batch["native_seed"] == job["native_seed"], "Compiled and physical reference seeds differ")
    return locked_input(capsule, batch, cfg, job, root)


def save_batch(folder, batch, raw, evidence, gain, slots, parameters, capsule, cfg, job):
    if batch["phase"] != DATA:
        return full_save(folder, batch, raw, evidence, gain, slots, parameters, capsule, cfg, job)
    validate_counts(raw, cfg.n_choices)
    require(parameters.to_dict() == batch["setting"]["circuit"] and cfg.seed == batch["native_seed"]
            and raw["pool_counts"].min() >= 0 and raw["pool_counts"].max() < 256 and slots == list(range(20)),
            "Science readout requires complete intact counts at the exact original replicas")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    counts = raw["pool_counts"].astype(np.uint8)
    rates = causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50)
    chosen = apply_policy(rates, raw["time_ms"], job["decision_readout"], window_ms=1000.)
    np.savez_compressed(folder / "activity.npz", pool_counts=counts, time_ms=raw["time_ms"],
                        input_evidence=evidence, gain_hz=gain)
    np.savez_compressed(folder / "selected_readout.npz", **chosen)
    meta = dict(batch, valid_slots=slots, padded_slots=[], circuit_parameters=parameters.to_dict(),
                input_window_ms=[50., 1050.], model_sha256=batch["setting"]["mapping_sha256"],
                scientific_compact_counts_no_raster=True, decision_readout_policy=job["decision_readout"],
                selected_readout_backend="exact_case_locked_policy_v1",
                artifacts={p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in folder.iterdir()})
    write(folder / "batch.json", meta)
    return meta


def compile_seed_receipt(build, folder, cfg):
    main = build / "main.cu"
    payload = main.read_bytes()
    seeds = re.findall(rb"random_number_buffer\.set_seed\(\s*(\d+)ULL\s*\)\s*;", payload)
    require(seeds == [str(cfg.seed).encode()] and (build / "main").is_file(),
            "The physical reference RNG seed must be in the actual compiled CUDA source")
    saved = folder / "generated_main.cu"
    saved.write_bytes(payload)
    return dict(seed=cfg.seed, source_sha256=sha(saved), binary_sha256=sha(build / "main"))
