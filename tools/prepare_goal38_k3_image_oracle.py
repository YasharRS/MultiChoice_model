"""Prepare the exact-R0, 60-stimulus Goal38 K3 image oracle without remote actions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
FEASIBILITY = WORK / "goal38_image_oracle_feasibility_01/feasibility.json"
FEASIBILITY_SHA = "1e01ae1639885b892defbda93ddb13f260f1c5e164bb52fec48dc94eb67161ce"
TASK = "3class"
SALT = "Goal38 image oracle feasibility v1 | balanced 4 sources/class"
PHYSICAL_SEED = 2026110201
DATA_PHASE = "goal38_K3_image_oracle_coarse_share_R0"
PARITY_PHASE = "goal38_K3_image_oracle_packed_neutral_anchor"
GRAPH_FILES = (
    "decision/synaptic_precision_graph.py", "decision/synaptic_precision.py",
    "decision/standalone_argument_readback.py", "behavioral/research/joint_intrinsic_image_gpu.py",
    "bridge/synaptic_image_capsule.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def binding(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": file_digest(stream, "sha256").hexdigest()}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def checked(record, root=None):
    path = Path(record["path"]).resolve(strict=True)
    require((root is None or path.is_relative_to(root)) and binding(path)["sha256"] == record["sha256"],
            f"Archive identity changed or escaped work: {path.name}")
    if "bytes" in record:
        require(path.stat().st_size == record["bytes"], f"Archive length changed: {path.name}")
    return path


def rank(value):
    return sha256(value.encode("utf-8")).hexdigest()


def coarse_target(counts, key):
    whole, leftover = np.divmod(8 * counts, 20)
    order = sorted(range(3), key=lambda c: (-int(leftover[c]), rank(f"{SALT}|q|{(TASK, *key)}|{c}")))
    whole[order[:8 - int(whole.sum())]] += 1
    require(int(whole.sum()) == 8, "Expected an eighth-grid simplex")
    return whole / 8.


def digest_array(value):
    """Bind array type, dimensions and little-endian bytes with one NaN representation."""
    array = np.asarray(value)
    dtype = array.dtype.newbyteorder("<")
    array = array.astype(dtype, copy=True)
    if dtype.kind == "f":
        array[np.isnan(array)] = np.nan
    prefix = json.dumps([dtype.str, list(array.shape)], separators=(",", ":")).encode()
    return sha256(prefix + b"\0" + array.tobytes(order="C")).hexdigest()


def raster_digest(raw, prefix):
    arrays = [raw[prefix + "_" + key] for key in ("indices", "times_ms", "trial_ids", "pool_ids")]
    order = np.lexsort((arrays[3], arrays[2], arrays[0], np.rint(arrays[1] / .1).astype(np.int64)))
    return [digest_array(a[order]) for a in arrays]


def slot_proof(raw, readout, slot):
    return dict(counts=digest_array(raw["pool_counts"][slot]),
                evidence=digest_array(raw["input_evidence"][slot]),
                readout={name: digest_array(value[slot]) for name, value in sorted(readout.items())},
                rasters={key: raster_digest(raw, key) for key in ("raster", "raster_i")} if slot == 0 else None)


def verify_neutral_batch(batch, raw, selected_readout, *, clock_sha256, gain_hz):
    """Apply before candidate simulation to the actual packed neutral CUDA output."""
    require(len(batch["items"]) == 20 and raw["pool_counts"].shape == (20, 3, 30000)
            and raw["input_evidence"].shape == (20, 30, 3)
            and all(a.shape == (20,) for a in selected_readout.values())
            and digest_array(raw["time_ms"]) == clock_sha256 and float(raw["gain_hz"]) == gain_hz,
            "Packed neutral geometry, native clock or input scale changed")
    kept = []
    for slot, item in enumerate(batch["items"]):
        if item is not None:
            require(item["expected_slot"] == slot and slot_proof(raw, selected_readout, slot) == item["neutral_expected"],
                    f"Packed neutral parity failed at batch {batch['index']} slot {slot}")
            kept.append(item["index"])
        else:
            require(not np.any(raw["input_evidence"][slot]), "Packed padding carries sensory input")
    return kept


def pack(items):
    slots = defaultdict(list)
    for item in items:
        slots[item["expected_slot"]].append(item)
    packed = [[None] * 20 for _ in range(max(map(len, slots.values())))]
    for slot, rows in sorted(slots.items()):
        rows = sorted(rows, key=lambda row: (row["parent_path"]["batch"], row["index"]))
        for index, item in enumerate(rows):
            packed[index][slot] = item
    require(all(any(batch) for batch in packed), "Empty packed bucket")
    require(sorted(i["index"] for b in packed for i in b if i is not None) == sorted(i["index"] for i in items),
            "Packing changed unique stimulus coverage")
    return [dict(index=i, items=b) for i, b in enumerate(packed)], {str(s): len(v) for s, v in sorted(slots.items())}


def archived_input():
    feasibility_path = checked({"path": FEASIBILITY, "sha256": FEASIBILITY_SHA}, WORK)
    feasibility = read(feasibility_path)
    spec = feasibility["tasks"][TASK]
    require(feasibility["status"] == "offline_feasibility_verified" and spec["subsample_images"] == 60
            and spec["subsample_grouped_archived_batches"] == 22, "Expected the preregistered K3 support")
    seal = next(record for record in feasibility["raw_archive_proofs"] if "K3_t11_held" in record["path"])
    archive = read(checked(seal, WORK))
    job_ref, inventory_ref = archive["jobs_manifest"], archive["inventory"]
    job = next(j for j in read(checked(job_ref, ROOT))["jobs"] if j["kernel_slug"] == archive["exact_ref"])
    inventory = read(checked(inventory_ref, WORK))
    require(inventory["backup_complete"] and inventory["session_status"] == "COMPLETE"
            and inventory["ref"] == job["kernel_slug"] == archive["exact_ref"]
            and inventory["version_number"] == archive["exact_version"] == 1
            and job["circuit_variant"] == "six_intrinsic_native_runtime_v30"
            and job["native_plan"]["neural_seed"] == PHYSICAL_SEED, "Archived K3 parent identity changed")
    artifacts = {x["name"]: dict(path=x["local_path"], sha256=x["sha256"], bytes=x["downloaded_bytes"])
                 for x in inventory["files"]}
    source = {name: next(v for key, v in artifacts.items() if key.startswith("wang_code/") and key.endswith("/" + name))
              for name in GRAPH_FILES}
    for name, ref in source.items():
        checked(ref, WORK)
        require(ref["sha256"] == binding(ROOT/name)["sha256"], f"Live RNG or graph mechanism differs: {name}")
    return feasibility, spec, archive, job, artifacts, source


def selected_reference(feasibility, spec, archive):
    support = spec["subsample_sources"]
    require(set(support) == {"0", "1", "2"} and all(len(set(v)) == 4 for v in support.values()),
            "Expected four preregistered sources per class")
    endpoint = checked(spec["archived_R0_endpoint"], WORK)
    require(spec["archived_R0_endpoint"] == archive["endpoint"], "Archived endpoint identity changed")
    expected = set((s, n, int(c)) for c, sources in support.items() for s in sources for n in (.68, .74, .80, .86, .92))
    selected = {}
    with endpoint.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["source_id"], row["noise_level"], row["label"])
            if key not in expected or row["repeat"] != 0:
                continue
            p = row["physical_native_path"]
            require(key not in selected and row["setting"] == archive["exact_setting"]
                    and row["slot"] == row["expected_slot"] == p["slot"] and row["batch"] == p["batch"]
                    and row["native_seed"] == p["seed"] == PHYSICAL_SEED and p["version"] == 1
                    and p["ref"] == archive["exact_ref"], "Original target trial identity changed")
            selected[key] = row
    require(set(selected) == expected and len({r["index"] for r in selected.values()}) == 60,
            "Original endpoint failed the balanced selection")
    trials = checked(feasibility["original_trials"], WORK)
    protocol = read(checked(feasibility["original_protocol"], WORK))
    require(protocol["dataset"]["trials_sha256"] == feasibility["original_trials"]["sha256"],
            "Only original human observations are eligible")
    counts = defaultdict(Counter)
    people = defaultdict(set)
    rows_seen = 0
    with trials.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            rows_seen += 1
            if row["task"] != TASK:
                continue
            key = (row["source_id"], float(row["noise_level"]), int(row["true_label_vision"]))
            if key not in selected:
                continue
            require(row["valid_choice"] == row["source_context_valid"] == "True"
                    and int(row["vision_sample_index"]) == selected[key]["index"]
                    and row["subject_id"] not in people[key], "Original human choice or image alignment changed")
            choice = int(row["choice_vision"])
            require(0 <= choice < 3, "Invalid original K3 choice")
            people[key].add(row["subject_id"])
            counts[key][choice] += 1
    require(rows_seen == 25_200 and all(len(p) == 20 for p in people.values())
            and set(people) == expected and len({frozenset(p) for p in people.values()}) == 1,
            "Exactly 20 original participants per selected stimulus required")
    return selected, counts


def exact_data(selected, counts, spec, archive, job, artifacts):
    grouped = defaultdict(list)
    for key, endpoint in sorted(selected.items()):
        grouped[endpoint["batch"]].append(key)
    require(len(grouped) == 22, "Unexpected original group count")
    activity_stream, entries, original_groups, local_proofs = sha256(), [], [], []
    gain_set, clock_set = set(), set()
    archive_proofs = {x["batch"]: x for x in archive["raw_activity_batches"]}
    archive_cache = {}
    for batch, keys in sorted(grouped.items()):
        prefix = f"human_outputs/batches/batch_{batch:04d}/"
        old_batch = job["native_plan"]["batches"][batch]
        raw_ref = artifacts[prefix + "activity.npz"]
        stored = archive_proofs[batch]
        require(all(raw_ref[k] == stored[k] for k in ("path", "sha256", "bytes")), "Historical raw records disagree")
        readout_ref = artifacts[prefix + "selected_readout.npz"]
        old_report_ref = artifacts[prefix + "batch.json"]
        meta = read(checked(old_report_ref, WORK))
        require(meta["native_seed"] == PHYSICAL_SEED and meta["setting"] == archive["exact_setting"]
                and meta["decision_readout_policy"] == job["decision_readout"], "Archived batch metadata changed")
        with np.load(checked(raw_ref, WORK), allow_pickle=False) as data:
            raw = {k: data[k] for k in data.files}
        with np.load(checked(readout_ref, WORK), allow_pickle=False) as data:
            readout = {k: data[k] for k in data.files}
        require(raw["input_evidence"].shape == (20, 30, 3) and raw["pool_counts"].shape == (20, 3, 30000)
                and np.isfinite(raw["input_evidence"]).all() and np.all(raw["input_evidence"] >= 0.),
                "Native original input geometry changed")
        gain = float(raw["gain_hz"])
        gain_set.add(gain)
        clock_set.add(digest_array(raw["time_ms"]))
        original_items = [None] * 20
        archive_cache[batch] = (raw, readout)
        for key in keys:
            endpoint = selected[key]
            slot = endpoint["slot"]
            item = old_batch["items"][slot]
            require(item == meta["items"][slot] and all(item[name] == endpoint[name] for name in (
                "index", "split", "source_id", "label", "noise_level", "repeat", "expected_slot"))
                and int(readout["choice"][slot]) == endpoint["choice"]
                and bool(readout["tie"][slot]) == endpoint["tie"]
                and bool(readout["timeout"][slot]) == endpoint["timeout"],
                "Historical native selected endpoint no longer matches raw slot identity")
            evidence = raw["input_evidence"][slot]
            rates = evidence * gain
            q = coarse_target(np.array([counts[key][k] for k in range(3)], dtype=np.int64), key)
            oracle = .75 * rates + .25 * rates.sum(axis=-1, keepdims=True) * q[None, :]
            require(np.isfinite(oracle).all() and np.all((oracle >= 0.) & (oracle * .0001 <= 1.))
                    and np.array_equal(oracle.sum(axis=-1) == 0., rates.sum(axis=-1) == 0.)
                    and np.allclose(oracle.sum(axis=-1), rates.sum(axis=-1), atol=1e-10, rtol=0),
                    "Oracle changed physical input total, silent bins or valid Hz domain")
            activity_stream.update(np.asarray(oracle, dtype="<f8").tobytes())
            portable_item = {k: item[k] for k in ("index", "split", "source_id", "label", "noise_level", "repeat", "expected_slot")}
            portable_item.update(parent_path=endpoint["physical_native_path"], neutral_expected=slot_proof(raw, readout, slot))
            entries.append((portable_item, evidence, oracle))
            require(original_items[slot] is None, "Original batch slot duplicated")
            original_items[slot] = portable_item
        original_groups.append(dict(index=len(original_groups), archived_batch=batch, items=original_items))
        local_proofs.append(dict(archived_batch=batch, activity=raw_ref, selected_readout=readout_ref, batch_metadata=old_report_ref))
    require(len(gain_set) == len(clock_set) == 1 and len(entries) == 60
            and activity_stream.hexdigest() == spec["coarse_schedule_array_stream_sha256"],
            "Prepared rates do not reproduce preregistered actual archive arithmetic")
    gain, clock = gain_set.pop(), clock_set.pop()
    require(gain == 596.4574827747628, "Original absolute Hz conversion changed")
    return sorted(entries, key=lambda x: x[0]["index"]), original_groups, local_proofs, gain, clock, archive_cache


def verify_archival_fixture(packed, cache, clock, gain):
    """Test guard plumbing using archived slots. This does not run or validate CUDA."""
    seen = []
    for batch in packed:
        exemplar_raw, exemplar_readout = next(iter(cache.values()))
        mixed = dict(time_ms=exemplar_raw["time_ms"], gain_hz=gain,
                     pool_counts=np.zeros_like(exemplar_raw["pool_counts"]),
                     input_evidence=np.zeros_like(exemplar_raw["input_evidence"]))
        decoded = {k: np.zeros_like(v) for k, v in exemplar_readout.items()}
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            old, readout = cache[item["parent_path"]["batch"]]
            mixed["pool_counts"][slot] = old["pool_counts"][slot]
            mixed["input_evidence"][slot] = old["input_evidence"][slot]
            if slot == 0:
                mixed.update({key: val for key, val in old.items() if key.startswith("raster")})
            for key, value in readout.items():
                decoded[key][slot] = value[slot]
        seen.extend(verify_neutral_batch(batch, mixed, decoded, clock_sha256=clock, gain_hz=gain))
        slot = next(i for i, row in enumerate(batch["items"]) if row is not None)
        mixed["pool_counts"][slot, 0, 0] += 1
        try:
            verify_neutral_batch(batch, mixed, decoded, clock_sha256=clock, gain_hz=gain)
        except ValueError as exc:
            require("parity failed" in str(exc), "Wrong failure for changed archived count")
        else:
            raise ValueError("Packed neutral guard accepted a modified count")
    require(len(seen) == len(set(seen)) == 60, "Offline parity fixture lost source coverage")


def prepare(output):
    from tools.kaggle_parallel_vision import state_lock, write_json

    output = output.resolve()
    require(output.is_relative_to(WORK.resolve()) and not output.exists(), "Fresh scoped work output required")
    feasibility, spec, archive, job, artifacts, source = archived_input()
    selected, counts = selected_reference(feasibility, spec, archive)
    entries, original_groups, proofs, gain, clock, cache = exact_data(selected, counts, spec, archive, job, artifacts)
    packed, occupancy = pack([x[0] for x in entries])
    verify_archival_fixture(packed, cache, clock, gain)
    scope = dict(task=TASK, mode="descriptive_full_corpus_pilot", eligible_as_final_model=False,
                 rate_window_ms=[50., 1050.], simulation_ms=3000., dt_ms=.1, method="Euler", dtype="float64",
                 neural_seed=PHYSICAL_SEED, original_parent_setting=archive["exact_setting"],
                 decision_readout=job["decision_readout"], circuit_variant=job["circuit_variant"],
                 full_neurons_per_replica=2000, replicas_per_device=20, physical_devices_requested=2)
    with state_lock(output.with_suffix(".lock")):
        require(not output.exists(), "Prepared oracle must remain immutable")
        portable = output / "portable"
        portable.mkdir(parents=True)
        npz = portable / "schedules.npz"
        indices = np.asarray([item["index"] for item, _, _ in entries], dtype=np.int64)
        np.savez_compressed(npz, indices=indices, neutral_evidence=np.stack([x[1] for x in entries]),
                            oracle_rates_hz=np.stack([x[2] for x in entries]), gain_hz=np.asarray(gain, dtype=np.float64))
        plan = portable / "plan.json"
        write_json(plan, dict(schema="goal38_K3_image_oracle_packed_plan_v1", scope=scope, batches=packed,
                              native_paths_planned=60, archived_paired_R0_paths=60,
                              candidate_phase=DATA_PHASE, mandatory_parity_phase=PARITY_PHASE,
                              canonical_technical_packed_batches=len(packed),
                              neutral_parity_all_retained_paths_required_before_candidate=True,
                              neutral_parity_mismatch_means_zero_candidate_paths=True,
                              neutral_replay_paths_are_technical_not_behavioral_repetitions=True,
                              empty_slots_zero_sensory_input=True))
        manifest = portable / "manifest.json"
        write_json(manifest, dict(schema="goal38_K3_image_oracle_rates_v1", scope=scope,
                                  indices=indices.tolist(), schedules_sha256=binding(npz)["sha256"],
                                  plan_sha256=binding(plan)["sha256"], clock_sha256=clock, original_gain_hz=gain,
                                  intervention="r_new=.75*r_old+.25*sum(r_old, axis=class)*coarse_target",
                                  coarse_target_resolution="eighths", raw_human_records_included=False,
                                  exact_human_choice_counts_included=False, per_subject_data_included=False,
                                  schedules_encode_coarse_aggregate_behavior=True, shared_connector_changed=False))
        report = output / "preparation.json"
        write_json(report, dict(schema="goal38_K3_image_oracle_offline_preparation_v1", status="prepared_not_submitted",
                                recorded_at=datetime.now(timezone.utc).isoformat(), source=binding(__file__),
                                preregistered_feasibility=binding(FEASIBILITY), original_trials=feasibility["original_trials"],
                                original_protocol=feasibility["original_protocol"], original_endpoint=archive["endpoint"],
                                original_jobs=archive["jobs_manifest"], original_inventory=archive["inventory"],
                                exact_graph_sources=source, original_activity_and_selected_readout=proofs, scope=scope,
                                portable_files=[binding(x) for x in (manifest, npz, plan)],
                                original_groups_fallback_only=original_groups, original_groups=22, slot_occupancy=occupancy,
                                packed_groups=len(packed), planned_candidate_paths=60, new_native_paths=0,
                                neutral_guard_archival_fixture_replayed=True, neutral_guard_modified_counts_rejected=True,
                                actual_packed_cuda_parity="pending_hard_gate", no_fit=True, no_upload=True,
                                scoped_archive_user_outcomes_used_for_local_diagnostic_only=True, goal_complete=False))
    return binding(report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output)))


if __name__ == "__main__":
    main()
