"""Hash-pinned K4 R0 composition pilot with an exactly paired archived comparator."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

from behavioral.pilot.common import fingerprint, read, sha
from behavioral.research import incumbent_precision_plan as retained
from behavioral.research.incumbent_precision_plan import CURRENT_PHASE, NATIVE_SEED, PARENT_PHASE, load_capsule
from behavioral.research.paired_sensory_composition import STRENGTH
from behavioral.research.paired_sensory_native_input import (
    ANCHOR_BATCH, ANCHOR_MEMBER, ANCHOR_READOUT_MEMBER, ANCHOR_READOUT_SHA256,
    ANCHOR_REF, ANCHOR_SHA256, DATA_PHASE, EXACT_ANCHOR_PHASE, MASKED_ANCHOR_BATCH,
    MASKED_ANCHOR_PHASE, MASKED_ANCHOR_SLOTS, MODEL_MAPPING, READOUT,
)


STAGE = "goal37_composition_ownTRAIN_paired_K4_R0"
BACKEND = "two_gpu_goal37_paired_sensory_composition_k4_v1"
CIRCUIT_VARIANT = "fixed_t5_a1p5_composition_v37"
PARENT_PLAN_SHA256 = "41fccb43897d4a5a07dd7b0c5be9dbd81e5d9d0ff9a3f7d5644eef0aa834c1c2"
BASELINE_SHA256 = "ad38c8b068f4d0986c6544951c8cd9de317233f6b4513d87d160d6896b73471c"
PROTOCOL_SHA256 = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
SOURCE_TRAIN_SIGNATURE = "be3b98d268aff6b11d5a1eccb38d41fc5f9d0de5d9e9ae627181dbc58e418c76"
FIXTURE = dict(relative_path=ANCHOR_MEMBER, sha256=ANCHOR_SHA256, ref=ANCHOR_REF, version=1, batch=ANCHOR_BATCH)
MASKED_FIXTURE = dict(source_batch=ANCHOR_BATCH, retained_slots=list(MASKED_ANCHOR_SLOTS),
                      archived_readout=dict(relative_path=ANCHOR_READOUT_MEMBER, sha256=ANCHOR_READOUT_SHA256))
NOISE_LEVELS = frozenset((.68, .74, .8, .86, .92))
TECHNICAL_BATCHES = MASKED_ANCHOR_BATCH + 1


def check_owntrain_sources(protocol_path, source_ids):
    """Host-only source membership check without opening participant outcomes."""
    protocol_path = Path(protocol_path).resolve(strict=True)
    if sha(protocol_path) != PROTOCOL_SHA256:
        raise ValueError("Exact protocol_01 required")
    fold = read(protocol_path)["tasks"]["4class"]["folds"]["source"][0]
    if (fold["train_signature"] != SOURCE_TRAIN_SIGNATURE or fold["train_rows"] != 11200
            or not set(source_ids).issubset(fold["train_ids"])):
        raise ValueError("K4 composition scope escaped original source_0 ownTRAIN")


def make_plan(parent, source_ids, *, balanced_full_pilot=True):
    if (parent.get("plan_sha256") != PARENT_PLAN_SHA256
            or fingerprint({k: v for k, v in parent.items() if k != "plan_sha256"}) != PARENT_PLAN_SHA256
            or parent["task"] != "4class" or parent["amplitude"] != 1.5
            or parent["neural_seed"] != NATIVE_SEED):
        raise ValueError("Exact measured original t5/a1.5 R0 plan required")
    retained.dispatch(parent)
    sources = sorted(set(source_ids))
    if not sources or len(sources) != len(source_ids) or any(not isinstance(s, str) or not s for s in sources):
        raise ValueError("Specify distinct source identifiers")
    wanted = set(sources)
    candidate = deepcopy(parent["candidates"][0])
    if candidate["mapping_sha256"] != MODEL_MAPPING:
        raise ValueError("Frozen t5 mapping changed")
    candidate["id"] = "composition-" + fingerprint(dict(mapping=MODEL_MAPPING, strength=STRENGTH))[:12]
    batches = deepcopy(parent["batches"][:ANCHOR_BATCH])
    anchor = deepcopy(parent["batches"][ANCHOR_BATCH])
    anchor["phase"] = EXACT_ANCHOR_PHASE
    batches.append(anchor)
    masked = deepcopy(anchor)
    masked.update(index=MASKED_ANCHOR_BATCH, phase=MASKED_ANCHOR_PHASE,
                  items=[item if slot in MASKED_ANCHOR_SLOTS else None for slot, item in enumerate(masked["items"])])
    batches.append(masked)
    support = defaultdict(list)
    for original in parent["batches"][ANCHOR_BATCH:]:
        if original["phase"] != retained.DATA_PHASE or original["setting"] != parent["candidates"][0]:
            raise ValueError("Foreign batch in archived a1.5 image plan")
        keep = [item if item is not None and item["source_id"] in wanted else None for item in original["items"]]
        if all(item is None for item in keep):
            continue
        for slot, item in enumerate(keep):
            if item is None:
                continue
            if item["repeat"] != 0 or item["expected_slot"] != slot or item["split"] != "test_noisy":
                raise ValueError("Cached physical image identity changed")
            support[item["source_id"]].append((item["label"], item["noise_level"], item["index"]))
        batch = deepcopy(original)
        batch.update(index=len(batches), phase=DATA_PHASE, composition_arm="composition",
                     archived_baseline_batch=original["index"], items=deepcopy(keep), setting=deepcopy(candidate))
        batches.append(batch)
    counts = Counter()
    if set(support) != wanted:
        raise ValueError("A registered source was absent from the original plan")
    for rows in support.values():
        if len(rows) != 5 or {row[1] for row in rows} != NOISE_LEVELS or len({row[0] for row in rows}) != 1:
            raise ValueError("Keep all five original noises of each selected source together")
        counts[rows[0][0]] += 1
    if (any(count > 10 for count in counts.values())
            or (balanced_full_pilot and (set(counts) != set(range(4)) or len(set(counts.values())) != 1))):
        raise ValueError("A combined K4 pilot must be balanced and use at most ten sources per class")
    images = sorted(row[2] for rows in support.values() for row in rows)
    if len(images) != len(set(images)):
        raise ValueError("Physical image support duplicated")
    plan = dict(schema=parent["schema"], stage=STAGE, native_execution=BACKEND, task="4class",
                batch_size=20, seed=1729, neural_seed=NATIVE_SEED, human_outcomes_included=False,
                parent_plan=deepcopy(parent), selected_source_ids=sources, balanced_full_pilot=balanced_full_pilot,
                candidates=[candidate], batches=batches, technical_a1p5_anchor=deepcopy(FIXTURE),
                technical_masked_a1p5_anchor=deepcopy(MASKED_FIXTURE),
                composition_strength=STRENGTH, original_TRAIN_signature=SOURCE_TRAIN_SIGNATURE,
                cached_baseline=dict(ref=ANCHOR_REF, version=1, endpoint_sha256=BASELINE_SHA256, repeat=0),
                coverage=dict(scope=STAGE, image_indices=images, noisy_images=len(images), source_images=len(sources),
                              source_counts_by_class={str(k): counts[k] for k in sorted(counts)},
                              native_data_paths=len(images), native_repeats_per_image=1,
                              full_presented_noisy_coverage=False, final_R10_confirmation=False))
    plan["plan_sha256"] = fingerprint(plan)
    return plan


def dispatch(plan):
    expected = make_plan(plan["parent_plan"], plan["selected_source_ids"],
                         balanced_full_pilot=plan["balanced_full_pilot"])
    if plan != expected:
        raise ValueError("Paired source support, cached comparator, anchor or physical plan changed")
    return dict(batches_by_gpu={str(g): list(range(g, len(plan["batches"]), 2)) for g in (0, 1)},
                replay_batch_index=2, replay_owner=0, exact_a1p5_anchor_index=ANCHOR_BATCH,
                masked_a1p5_anchor_index=MASKED_ANCHOR_BATCH,
                native_plan_sha256=plan["plan_sha256"])


def native_seed_for_job(job):
    dispatch(job["native_plan"])
    if (job["native_seed"] != NATIVE_SEED or job["tasks"] != ["4class"] or job["n_choices"] != 4
            or job["decision_readout"] != READOUT or job["exact_a1p5_anchor"] != FIXTURE):
        raise ValueError("Original K4 seed, readout, and actual a1.5 anchor required")
    return NATIVE_SEED


def validate_cached_baseline(plan, endpoint_path):
    """Pair every new image to its exact original a1.5 native path and slot."""
    dispatch(plan)
    path = Path(endpoint_path).resolve(strict=True)
    if sha(path) != BASELINE_SHA256:
        raise ValueError("Original verified archived a1.5 endpoints changed")
    expected = {}
    for batch in plan["batches"][TECHNICAL_BATCHES:]:
        for slot, item in enumerate(batch["items"]):
            if item is not None:
                expected[item["index"]] = (batch["archived_baseline_batch"], slot, item)
    matched = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["index"] not in expected:
                continue
            batch, slot, item = expected[row["index"]]
            physical = dict(ref=ANCHOR_REF, version=1, batch=batch, slot=slot, seed=NATIVE_SEED)
            if (row["index"] in matched or row["physical_native_path"] != physical
                    or row["batch"] != batch or row["slot"] != slot or row["native_seed"] != NATIVE_SEED
                    or any(row[key] != item[key] for key in ("source_id", "label", "noise_level", "repeat", "expected_slot"))
                    or row["setting"] != plan["parent_plan"]["candidates"][0]
                    or row["readout_rule"] != READOUT["rule"] or row["threshold_hz"] != READOUT["threshold_hz"]
                    or row["readout_dwell_ms"] != READOUT["dwell_ms"] or row["readout_gate_fraction"] != READOUT["gate_fraction"]
                    or row["readout_margin_hz"] != READOUT["margin_hz"]):
                raise ValueError("Cached baseline does not pair exactly to the same physical image and readout")
            matched[row["index"]] = row
    if set(matched) != set(expected):
        raise ValueError("Cached baseline coverage incomplete")
    return matched
