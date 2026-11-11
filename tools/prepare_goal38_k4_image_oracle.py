"""Prepare the bounded K4 image-specific rate diagnostic from preserved R0 paths."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import disk_usage
from time import perf_counter, process_time

import numpy as np

from behavioral.research.descriptive_native_contract import NOISES, PROTECTED, load_archive, physical_parameters
from tools.prepare_goal38_descriptive_native_pilot import BASELINES, R10, native_artifact, records, selected_anchor_readout
from tools.prepare_goal38_k3_image_oracle import (
    FEASIBILITY, FEASIBILITY_SHA, PHYSICAL_SEED, ROOT, SALT, WORK, binding, checked,
    digest_array, pack, rank, read, require, slot_proof,
)


TASK = "4class"
K = 4
PATHS = 80
PACKS = 8
ORIGINAL_GROUPS = 32
GAIN_HZ = 283.06957658674565
ORIGINAL_CIRCUIT_VARIANT = "extended_runtime_v2"
RUNTIME_CIRCUIT_VARIANT = "protected_physics_descriptive_head_v1"
DATA_PHASE = "goal38_K4_image_oracle_coarse_share_R0"
PARITY_PHASE = "goal38_K4_image_oracle_packed_neutral_anchor"
READOUT = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=0.)
JOBS = ROOT / "dist/kaggle_parallel_vision" / R10.name / "jobs_manifest.json"
JOBS_SHA = "b299fcf57e347c100d36c15f80c196f08e54544875152b960bfb02de430b70e7"
ENDPOINT_SHA = "43478151524cdf44b4913fec496b5bb1a8878fed657c1f96920b8a168e522a7c"
PRIOR_PARITY = WORK / "kaggle_parallel_vision/goal38-native-4class-20261111t061510z/verified_full_01/comparison.json"
PRIOR_PARITY_SHA = "737451a938803dbefde479a11249c3135aa08e45f8d3da98f03f991de86c2e8f"
IDENTITY = ("index", "split", "source_id", "label", "noise_level", "repeat", "expected_slot")
OUTPUT_LIMIT = 5 * 2**20
SAVE_RESERVE = 512 * 2**20


def coarse_target(counts, key):
    whole, remainder = np.divmod(8 * counts, 20)
    order = sorted(range(K), key=lambda c: (-int(remainder[c]), rank(f"{SALT}|q|{(TASK, *key)}|{c}")))
    whole[order[:8 - int(whole.sum())]] += 1
    require(int(whole.sum()) == 8, "Invalid coarse target simplex")
    return whole / 8.


def archive_inputs():
    feasibility_ref = dict(path=str(FEASIBILITY), sha256=FEASIBILITY_SHA)
    feasibility = read(checked(feasibility_ref, WORK))
    spec = feasibility["tasks"][TASK]
    require(feasibility["status"] == "offline_feasibility_verified" and spec["subsample_images"] == PATHS
            and spec["subsample_grouped_archived_batches"] == ORIGINAL_GROUPS
            and spec["archived_R0_endpoint"]["sha256"] == ENDPOINT_SHA, "Registered K4 feasibility support changed")
    jobs_ref = dict(path=str(JOBS), sha256=JOBS_SHA)
    jobs = {job["kernel_slug"]: job for job in read(checked(jobs_ref, ROOT))["jobs"] if job["tasks"] == [TASK]}
    require(set(jobs) == set(PROTECTED[TASK]["refs"]), "Original K4 source shards changed")
    inventory_proofs = {Path(ref["path"]).name: ref for ref in feasibility["raw_archive_proofs"]}
    archives = {ref: records(job, R10) for ref, job in jobs.items()}
    for ref, job in jobs.items():
        inv_ref = archives[ref][0]
        require(inv_ref == inventory_proofs[job["job"] + ".json"]
                and job["circuit_variant"] == ORIGINAL_CIRCUIT_VARIANT and job["decision_readout"] == READOUT
                and job["native_plan"]["neural_seed"] == PHYSICAL_SEED, "Archived K4 source identity changed")
    prior_ref = dict(path=str(PRIOR_PARITY), sha256=PRIOR_PARITY_SHA)
    prior = read(checked(prior_ref, WORK))
    parallel = prior["parallel"]
    require(prior["status"] == "verified" and prior["task"] == TASK and prior["native_data_paths"] == 720
            and prior["pinned_runtime"]["observed_nvcc_version"] == "12.8.93"
            and len(parallel["CPU_CUDA_fixtures"]) == len(parallel["physical_devices"]) == 2
            and parallel["full_anchor"]["status"] == "verified"
            and all(parallel["masked_anchors"][str(i)]["status"] == "verified" for i in range(2)),
            "The existing K4 physical replay proof is missing")
    return feasibility, spec, jobs_ref, jobs, archives, prior_ref


def select_reference(spec, jobs):
    support = spec["subsample_sources"]
    require(set(support) == set(map(str, range(K))) and all(len(v) == len(set(v)) == 4 for v in support.values()),
            "Expected four preregistered sources per class")
    expected = {(s, n, int(c)) for c, sources in support.items() for s in sources for n in NOISES}
    baseline = BASELINES[TASK]
    setting = jobs[baseline["ref"]]["native_plan"]["batches"][baseline["anchor"]]["setting"]
    physical_parameters(dict(task=TASK, batches=[dict(setting=setting)]))
    require(setting["id"] == "case-baseline" and setting["evidence_case"] == "causal-kernel"
            and setting["mapping_sha256"] == PROTECTED[TASK]["mapping"] and setting["window_ms"] == 1000.
            and setting["gain"] == 8. and setting["contrast"] == 1., "Wrong exact K4 protected setting")
    selected = {}
    with checked(spec["archived_R0_endpoint"], WORK).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["source_id"], row["noise_level"], row["label"])
            if row["repeat"] != 0 or key not in expected:
                continue
            p = row["physical_native_path"]
            require(key not in selected and row["setting"] == setting and row["split"] == "test_noisy"
                    and row["slot"] == row["expected_slot"] == p["slot"] and row["batch"] == p["batch"]
                    and row["native_seed"] == p["seed"] == PHYSICAL_SEED and p["version"] == 1 and p["ref"] in jobs
                    and tuple(row[k] for k in ("readout_rule", "threshold_hz", "readout_margin_hz",
                                               "readout_dwell_ms", "readout_gate_fraction")) == tuple(READOUT.values()),
                    "The original K4 repeat-zero path changed")
            selected[key] = row
    require(set(selected) == expected and len({r["index"] for r in selected.values()}) == PATHS,
            "The original endpoint no longer covers the balanced support")
    return selected, setting


def original_counts(feasibility, selected):
    trials = checked(feasibility["original_trials"], WORK)
    protocol = read(checked(feasibility["original_protocol"], WORK))
    require(protocol["dataset"]["trials_sha256"] == feasibility["original_trials"]["sha256"],
            "The original trial table changed")
    counts, people, rows_seen = defaultdict(Counter), defaultdict(set), Counter()
    with trials.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            task = row["task"]
            rows_seen[task] += 1
            if task != TASK:
                continue
            key = (row["source_id"], float(row["noise_level"]), int(row["true_label_vision"]))
            if key not in selected:
                continue
            choice = int(row["choice_vision"])
            require(row["valid_choice"] == row["source_context_valid"] == "True" and 0 <= choice < K
                    and int(row["vision_sample_index"]) == selected[key]["index"]
                    and row["subject_id"] not in people[key], "Invalid original choice/image alignment")
            counts[key][choice] += 1
            people[key].add(row["subject_id"])
    require(rows_seen == {"3class": 10800, TASK: 14400} and set(people) == set(selected)
            and {len(v) for v in people.values()} == {20} and len({frozenset(v) for v in people.values()}) == 1,
            "Expected the same 20 people per selected stimulus")
    return counts


def exact_data(spec, selected, setting, counts, jobs, archives):
    grouped = defaultdict(list)
    for key, endpoint in sorted(selected.items()):
        path = endpoint["physical_native_path"]
        grouped[path["ref"], path["version"], path["batch"]].append(key)
    indexed = {(r["ref"], r["version"], r["batch"]): r for r in spec["source_raw_bindings"]}
    require(len(grouped) == len(indexed) == ORIGINAL_GROUPS and set(grouped) == set(indexed),
            "Original physical groups changed")
    array_stream, entries, local, clocks = sha256(), [], [], set()
    for (ref, version, batch), keys in sorted(grouped.items()):
        inventory_ref, inventory = archives[ref]
        old_batch = jobs[ref]["native_plan"]["batches"][batch]
        raw_ref, readout_ref, meta_ref = (native_artifact(R10, inventory, batch, name) for name in (
            "activity.npz", "selected_readout.npz", "batch.json"))
        register = indexed[ref, version, batch]
        require(raw_ref == {k: register["activity"][k] for k in raw_ref}
                and raw_ref["sha256"] == register["activity"]["sha256"]
                and register["selected_indices"] == [selected[key]["index"] for key in keys],
                "Original raw group or frozen arithmetic order changed")
        meta = read(checked(meta_ref, WORK))
        require(meta["native_seed"] == PHYSICAL_SEED and meta["setting"] == old_batch["setting"] == setting
                and meta["decision_readout_policy"] == READOUT and meta["items"] == old_batch["items"],
                "Archived batch plan/readout metadata changed")
        selected_anchor_readout(raw_ref, readout_ref, READOUT)
        raw = load_archive(checked(raw_ref, WORK))
        readout = load_archive(checked(readout_ref, WORK))
        evidence = raw["input_evidence"]
        require(evidence.shape == (20, 30, K) and evidence.dtype == np.float64
                and raw["pool_counts"].shape == (20, K, 30000) and float(raw["gain_hz"]) == GAIN_HZ
                and np.isfinite(evidence).all() and np.all(evidence >= 0.), "Original K4 physical arrays changed")
        clocks.add(digest_array(raw["time_ms"]))
        for key in keys:
            endpoint = selected[key]
            slot = endpoint["slot"]
            item = old_batch["items"][slot]
            require(slot in meta["valid_slots"] and all(item[k] == endpoint[k] for k in IDENTITY)
                    and all(readout[k][slot].item() == endpoint[k] for k in ("choice", "tie", "timeout")),
                    "Archived physical slot or exact endpoint changed")
            old = evidence[slot] * GAIN_HZ
            total = old.sum(axis=-1, keepdims=True)
            q = coarse_target(np.array([counts[key][c] for c in range(K)], dtype=np.int64), key)
            new = .75 * old + .25 * total * q[None, :]
            require(np.isfinite(new).all() and np.all((new >= 0.) & (new * .0001 <= 1.))
                    and np.array_equal(new.sum(axis=-1) == 0., total[:, 0] == 0.)
                    and np.allclose(new.sum(axis=-1), total[:, 0], atol=1e-10, rtol=0),
                    "New rates changed total drive, silent bins, or the valid Hz domain")
            array_stream.update(np.asarray(new, dtype="<f8").tobytes())
            entry = {k: item[k] for k in IDENTITY}
            entry.update(parent_path=endpoint["physical_native_path"], neutral_expected=slot_proof(raw, readout, slot))
            entries.append((entry, evidence[slot].copy(), new))
        local.append(dict(archived_ref=ref, archived_version=version, archived_batch=batch,
                          inventory=inventory_ref, activity=raw_ref, selected_readout=readout_ref, batch_metadata=meta_ref))
    require(len(clocks) == 1 and len(entries) == PATHS
            and array_stream.hexdigest() == spec["coarse_schedule_array_stream_sha256"],
            "Prepared schedules differ from the preregistered calculation")
    return sorted(entries, key=lambda row: row[0]["index"]), local, clocks.pop()


def anchor(archives):
    base = BASELINES[TASK]
    ref, batch = base["ref"], base["anchor"]
    inventory = archives[ref][1]
    raw, readout, meta = (native_artifact(R10, inventory, batch, name) for name in (
        "activity.npz", "selected_readout.npz", "batch.json"))
    batch_data = read(checked(meta, WORK))
    require(raw["sha256"] == base["raw"] and readout["sha256"] == base["readout"]
            and batch_data["valid_slots"] == list(range(20)) and batch_data["decision_readout_policy"] == READOUT,
            "The exact old K4 replay anchor changed")
    selected_anchor_readout(raw, readout, READOUT)
    return dict(archived_ref=ref, archived_version=1, archived_batch=batch,
                raw=raw, readout=readout, metadata=meta, items=batch_data["items"], retained_slots=list(range(0, 20, 2)))


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def prepare(output):
    from tools.kaggle_parallel_vision import state_lock

    wall, cpu = perf_counter(), process_time()
    output = output.resolve()
    require(output.is_relative_to(WORK.resolve()) and not output.exists(), "Use a fresh output inside project work")
    feasibility, spec, jobs_ref, jobs, archives, prior_ref = archive_inputs()
    selected, setting = select_reference(spec, jobs)
    counts = original_counts(feasibility, selected)
    entries, groups, clock = exact_data(spec, selected, setting, counts, jobs, archives)
    del counts
    packed, occupancy = pack([row[0] for row in entries])
    require(len(packed) == PACKS and all(item is None or item["parent_path"]["slot"] == slot
                                        for batch in packed for slot, item in enumerate(batch["items"])),
            "Eight deterministic buckets must preserve all original physical slots")
    scope = dict(task=TASK, mode="same_cohort_target_informed_descriptive_pilot", eligible_as_final_model=False,
                 rate_window_ms=[50., 1050.], simulation_ms=3000., dt_ms=.1, method="Euler", dtype="float64",
                 neural_seed=PHYSICAL_SEED, original_parent_setting=setting, decision_readout=READOUT,
                 original_circuit_variant=ORIGINAL_CIRCUIT_VARIANT, circuit_variant=RUNTIME_CIRCUIT_VARIANT,
                 full_neurons_per_replica=2000, replicas_per_device=20, physical_devices_requested=2)
    indices = np.asarray([item["index"] for item, _, _ in entries], dtype=np.int64)
    archive = BytesIO()
    np.savez_compressed(archive, indices=indices, neutral_evidence=np.stack([row[1] for row in entries]),
                        oracle_rates_hz=np.stack([row[2] for row in entries]), gain_hz=np.asarray(GAIN_HZ))
    schedules = archive.getvalue()
    plan = encode(dict(schema="goal38_K4_image_oracle_packed_plan_v1", scope=scope, batches=packed,
                       native_paths_planned=PATHS, archived_paired_R0_paths=PATHS, candidate_phase=DATA_PHASE,
                       mandatory_parity_phase=PARITY_PHASE, canonical_technical_packed_batches=PACKS,
                       neutral_parity_all_retained_paths_required_before_candidate=True,
                       neutral_parity_mismatch_means_zero_candidate_paths=True,
                       neutral_replay_paths_are_technical_not_behavioral_repetitions=True,
                       empty_slots_zero_sensory_input=True))
    manifest = encode(dict(schema="goal38_K4_image_oracle_rates_v1", scope=scope, indices=indices.tolist(),
                           schedules_sha256=sha256(schedules).hexdigest(), plan_sha256=sha256(plan).hexdigest(),
                           clock_sha256=clock, original_gain_hz=GAIN_HZ,
                           intervention="r_new=.75*r_old+.25*sum(r_old, axis=class)*coarse_target",
                           coarse_target_resolution="eighths", raw_human_records_included=False,
                           exact_human_choice_counts_included=False, per_subject_data_included=False,
                           schedules_encode_coarse_aggregate_behavior=True, shared_connector_changed=False))
    payloads = {"manifest.json": manifest, "schedules.npz": schedules, "plan.json": plan}
    protected_anchor = anchor(archives)
    paths = {name: output / "portable" / name for name in payloads}
    report = encode(dict(schema="goal38_K4_image_oracle_offline_preparation_v1", status="prepared_not_submitted",
                         recorded_at=datetime.now(timezone.utc).isoformat(), source=binding(__file__),
                         preregistered_feasibility=binding(FEASIBILITY), original_trials=feasibility["original_trials"],
                         original_protocol=feasibility["original_protocol"], original_endpoint=spec["archived_R0_endpoint"],
                         original_jobs=jobs_ref, original_inventories=[value[0] for value in archives.values()],
                         original_activity_and_selected_readout=groups, prior_protected_K4_CUDA_replay=prior_ref,
                         protected_anchor=protected_anchor, scope=scope, original_groups=ORIGINAL_GROUPS,
                         slot_occupancy=occupancy, packed_groups=PACKS, planned_candidate_paths=PATHS,
                         portable_files=[dict(path=str(paths[name]), sha256=sha256(raw).hexdigest())
                                         for name, raw in payloads.items()],
                         coarse_schedule_array_stream_sha256=spec["coarse_schedule_array_stream_sha256"],
                         original_selected_readouts_reconstructed=True, actual_packed_cuda_parity="pending_hard_gate",
                         new_native_paths=0, no_fit=True, no_upload=True, human_fit_accepted=False,
                         held_generalization_established=False, goal_complete=False,
                         process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall))
    total_bytes = len(report) + sum(map(len, payloads.values()))
    require(total_bytes < OUTPUT_LIMIT and disk_usage(WORK).free >= total_bytes + SAVE_RESERVE,
            "Offline preparation needs under 5 MiB with the 512 MiB save reserve")
    with state_lock(output.with_suffix(".lock")):
        require(not output.exists(), "Never overwrite an immutable oracle preparation")
        (output / "portable").mkdir(parents=True)
        for name, raw in payloads.items():
            with paths[name].open("xb") as stream:
                stream.write(raw)
        path = output / "preparation.json"
        with path.open("xb") as stream:
            stream.write(report)
        require(all(binding(paths[name])["sha256"] == sha256(raw).hexdigest() for name, raw in payloads.items()),
                "Written portable artifact differs from its seal")
    return dict(preparation=binding(path), total_bytes=total_bytes, paths=PATHS, packed_groups=PACKS, new_native_paths=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(prepare(parser.parse_args().output)))


if __name__ == "__main__":
    main()
