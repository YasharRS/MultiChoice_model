"""Replay exact K4 W0 R0 population rates for an ownTRAIN image-information probe."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from tools import audit_goal39_image_choice_localization as probe
from tools import goal39_k4_archive as archive

import numpy as np

from behavioral.research.case_locked_readout import apply_policy, require_row_policy
from decision.readout import causal_rates
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal39_k4_w0_population_state_v1"
TASK = "4class"
DT_MS = .1
POOL_SIZE = 240
CAUSAL_MS = 50.
START_MS = 50.
END_MS = 1050.
TICKS = 30000


def register(output):
    require(output.resolve().is_relative_to(probe.OUT.resolve()), "Use a scoped Goal 39 path")
    prior_path = probe.OUT / "image_choice_localization_01.json"
    prior = read(prior_path)
    require(prior["schema"] == probe.SCHEMA and prior["status"] == "ownTRAIN_image_association_complete"
            and prior["held_outcomes_read"] is False, "Exact preceding comparison required")
    earlier_lock = read(checked(prior["registration"]))
    require(earlier_lock["adapters"][TASK] == bind(archive.__file__), "Protected K4 adapter changed")
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_native_state_scoring", task=TASK, source=bind(__file__),
        adapter=bind(archive.__file__), probe=bind(probe.__file__), prior=bind(prior_path),
        scope="Original source_0 ownTRAIN. Only protected W0 archived actual repeat zero.",
        population="Four selective 240-neuron pools. Average the original causal 50-ms rate "
                   "within the same fixed three sensory-clock epochs used for input Hz.",
        epochs=probe.EPOCHS, causal_ms=CAUSAL_MS, dt_ms=DT_MS, pool_size=POOL_SIZE, ridge=probe.RIDGE,
        permutations=probe.PERMUTATIONS, readout="Replay the original locked policy for archive "
            "verification only. Do not include readout events or outcomes as native-state features.",
        controls="Reproduce exact prior K4 sensory Hz and R10 response-share probes. Raw R0 state "
                 "and R10 outcomes have different features and replication; compare descriptively.",
        multiplicity="Holm across the two prespecified population-state endpoints.",
        human_observer_fits=0, held_outcomes_allowed=False, recorded_at=now()))


def r0_batches(data):
    provenance = data["provenance"]
    endpoints = checked(provenance["native_endpoints"])
    jobs = {job["kernel_slug"]: job for job in read(checked(provenance["jobs"]))["jobs"]
            if job["tasks"] == [TASK]}
    registration = read(checked(provenance["registration"]))["tasks"][TASK]
    inventory = {}
    for ref in registration["inventories"]:
        snapshot = read(checked(ref))
        kernel = snapshot["ref"]
        require(kernel in jobs and kernel not in inventory and snapshot["backup_complete"]
                and snapshot["session_status"] == "COMPLETE" and snapshot["version_number"] == 1,
                "Require exactly the saved complete protected K4 v1 inventories")
        files = {item["name"]: item for item in snapshot["files"]}
        require(len(files) == len(snapshot["files"]), "Duplicated archive inventory artifact name")
        inventory[kernel] = (ref, Path(snapshot["local_directory"]).resolve(strict=True), files)
    require(set(inventory) == set(jobs) == set(registration["refs"]), "Exact archived shard set differs")
    positions = {index: pos for pos, index in enumerate(data["ids"])}
    batches, seen = defaultdict(list), set()
    with endpoints.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            image = row["index"]
            if row["repeat"] != 0 or image not in positions:
                continue
            require(image not in seen, "An ownTRAIN image has multiple R0 outcomes")
            seen.add(image)
            path = row["physical_native_path"]
            require(path["ref"] in jobs and path["version"] == 1 and path["seed"] == archive.SEED,
                    "Wrong native R0 version or stream")
            batches[path["ref"], path["batch"]].append((positions[image], row))
    require(seen == set(positions), "Incomplete protected K4 ownTRAIN R0 coverage")
    return inventory, batches, jobs


def artifact(inventory, batch, name):
    _, root, files = inventory
    relative = f"human_outputs/batches/batch_{batch:04d}/{name}"
    entry = files[relative]
    path = Path(entry["local_path"]).resolve(strict=True)
    ref = bind(path)
    require(path.is_relative_to(root) and entry["backup_status"] in ("downloaded", "verified")
            and path.stat().st_size == entry["downloaded_bytes"] and ref["sha256"] == entry["sha256"],
            "Protected native artifact changed: " + relative)
    return path, ref


def population_state(data):
    inventory, batches, jobs = r0_batches(data)
    policy = data["provenance"]["readout"]
    result = np.full((len(data["ids"]), 4 * len(probe.EPOCHS)), np.nan)
    used = []
    onset, end = round(START_MS / DT_MS), round(END_MS / DT_MS)
    for (kernel, batch), rows in sorted(batches.items()):
        inv = inventory[kernel]
        metadata_path, metadata_ref = artifact(inv, batch, "batch.json")
        activity_path, activity_ref = artifact(inv, batch, "activity.npz")
        metadata = read(metadata_path)
        plan = jobs[kernel]["native_plan"]["batches"][batch]
        require(metadata["index"] == plan["index"] == batch and metadata["setting"] == plan["setting"]
                and metadata["items"] == plan["items"] and metadata["native_seed"] == archive.SEED
                and metadata["model_sha256"] == archive.MAPPING_SHA256
                and metadata["decision_readout_policy"] == policy
                and metadata["input_window_ms"] == [START_MS, END_MS]
                and metadata["phase"] == "full_current_noisy_repeated_evaluation",
                "Original K4 plan, readout, model, or clock differs")
        slots = [row["slot"] for _, row in rows]
        require(len(slots) == len(set(slots)) and set(slots) <= set(metadata["valid_slots"]),
                "Invalid protected K4 native slot")
        boundaries = np.rint(np.array(metadata["bin_boundaries_ms"]) / DT_MS).astype(int)
        require(len(boundaries) == 31 and (boundaries[0], boundaries[-1]) == (onset, end)
                and np.allclose(np.diff(boundaries) * DT_MS / 1000., data["lengths"], rtol=0., atol=1e-12),
                "Archived physical bin widths differ")
        with np.load(activity_path, allow_pickle=False) as saved:
            counts = saved["pool_counts"][slots]
            clock = saved["time_ms"]
            hz = saved["input_evidence"][slots] * float(saved["gain_hz"])
        require(counts.shape == (len(rows), 4, TICKS) and counts.dtype.kind in "ui"
                and int(counts.max()) <= POOL_SIZE and clock.shape == (TICKS,)
                and np.allclose(clock, np.arange(TICKS) * DT_MS, atol=1e-8, rtol=0),
                "Archived population count or physical clock differs")
        rates = causal_rates(counts, dt_ms=DT_MS, pool_size=POOL_SIZE, window_ms=CAUSAL_MS)
        replay = apply_policy(rates, clock, policy, window_ms=END_MS-START_MS)
        summary = np.concatenate([rates[..., boundaries[a]:boundaries[b]].mean(axis=-1)
                                  for a, b in probe.EPOCHS], axis=1)
        for local, (pos, row) in enumerate(rows):
            i, slot = data["ids"][pos], slots[local]
            item = metadata["items"][slot]
            require_row_policy(row, policy)
            require(row["physical_native_path"] == dict(ref=kernel, version=1, batch=batch,
                                                        slot=slot, seed=archive.SEED)
                    and row["index"] == i and row["expected_slot"] == slot and row["repeat"] == 0
                    and all(item[key] == row[key] for key in archive.PATH_FIELDS)
                    and (row["source_id"], row["label"], row["noise_level"]) ==
                        (data["sources"][pos], data["labels"][pos], data["noise"][pos]),
                    "Protected R0 path, stimulus, or slot differs")
            np.testing.assert_allclose(hz[local], data["rates"][pos], rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(row["input_mean_hz"], data["lengths"] @ hz[local], rtol=1e-11, atol=1e-9)
            require(all(replay[key][local] == row[key] for key in ("choice", "tie", "timeout")),
                    "Exact native R0 choice or rejection did not replay")
            if row["choice"] >= 0:
                np.testing.assert_allclose(
                    [replay["neural_latency_ms"][local] / 1000., replay["confidence_rate_gap_hz"][local]],
                    [row["L_s"], row["gap_hz"]], rtol=1e-12, atol=1e-12)
            require(np.isnan(result[pos]).all(), "An exact R0 state was reused")
            result[pos] = summary[local]
        used.append(dict(ref=kernel, batch=batch, rows=len(rows), metadata=metadata_ref, activity=activity_ref))
    require(np.isfinite(result).all() and sum(a["rows"] for a in used) == archive.TRAIN_IMAGES,
            "Incomplete population summaries")
    return result, used, [ref for ref, _, _ in inventory.values()]


def run(registration, digest, output):
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_native_state_scoring"
            and lock["source"] == bind(__file__) and lock["held_outcomes_allowed"] is False,
            "Exact prospective K4 W0 state registration required")
    require(output.resolve().is_relative_to(probe.OUT.resolve()) and not output.exists(), "Use a new scoped result")
    require(bind(archive.__file__) == lock["adapter"] and bind(probe.__file__) == lock["probe"],
            "Protected loader or evaluation code changed")
    prior = read(checked(lock["prior"]))["tasks"][TASK]["stages"]
    with reserve(probe.WORK / "cpu_fit_slots", timeout=30):
        data = archive.load()
        features, y, label, cell, inner, blocks = probe.prepare(data, 4, archive.TRAIN_IMAGES)
        population, used, inventories = population_state(data)
        shuffled = probe.permutations(blocks, len(y))
        require(np.all(cell[shuffled] == cell) and np.all(inner[shuffled] == inner), "Shuffle left the source block")
        target = y[shuffled]
        metrics = dict(
            sensory_Hz=probe.evaluate_stage(features["sensory_Hz"], target, label, cell, inner),
            Wang_R0_state=probe.evaluate_stage(population, target, label, cell, inner),
            Wang_R10_responses=probe.evaluate_stage(features["Wang"], target, label, cell, inner))
    for now_key, prior_key in (("sensory_Hz", "sensory_Hz"), ("Wang_R10_responses", "Wang")):
        for endpoint in probe.COMPONENTS:
            for key in ("gain", "baseline_loss", "probe_loss", "permutation_tail_fraction"):
                require(np.isclose(metrics[now_key][endpoint][key], prior[prior_key][endpoint][key],
                                   atol=1e-13, rtol=0.), "Prior protected K4 score did not reproduce")
    stage = metrics["Wang_R0_state"]
    adjusted = 0.
    for rank, endpoint in enumerate(sorted(stage, key=lambda name: stage[name]["permutation_tail_fraction"])):
        row = stage[endpoint]
        adjusted = max(adjusted, min(1., row["permutation_tail_fraction"] * (len(stage)-rank)))
        row["holm_p"] = adjusted
        row["supported_positive_gain"] = bool(row["gain"] > 0. and adjusted <= .05)
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_replayed_population_state_complete", task=TASK,
        registration=bind(registration), ownTRAIN_images=archive.TRAIN_IMAGES, actual_replayed_R0_paths=archive.TRAIN_IMAGES,
        ownTRAIN_human_observations=archive.TRAIN_IMAGES * archive.HUMANS_PER_IMAGE, metrics=metrics,
        baseline_reproduced=True, exact_source_case=data["provenance"], raw_batches=used, inventories=inventories,
        held_outcomes_read=False, new_native_paths=0, human_observer_fits=0, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register_cmd = sub.add_parser("register")
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--registration", type=Path, required=True)
    run_cmd.add_argument("--sha256", required=True)
    for command in (register_cmd, run_cmd):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
