"""Stage exact protected t11 TRAIN schedules and separate local pair bindings."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research.goal38_k3_pool_common_pilot_input import (
    BACKEND, CHECKPOINT, CIRCUIT_VARIANT, DATA_PHASE, FrozenBatches, GAIN_HZ,
    MAPPING, REPLAY_PHASE, RHO, SCHEMA, SEED, STAGE, require,
)
from decision.config import WangConfig
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.rehearse_goal38_k3_same_mean_inputs import PROTECTED_REPEATS_SHA
from tools.replay_goal38_fixed_reporting_repeats import Archive, rows
from tools.validate_goal38_reporting_folds import checked


REHEARSAL_SHA = "77402eb4c4f186b25e28b8258d41d84dd76b8113e5af3484633aedbc8316b693"
TASK = "3class"


def visual_item(item, slot, repeat):
    require(item["repeat"] == repeat and item["expected_slot"] == slot and item["split"] == "test_noisy",
            "Frozen visual item and physical slot differ")
    return dict(index=item["index"], repeat=repeat, expected_slot=slot, split="test_noisy")


def prepare(rehearsal_path, output):
    rehearsal_ref = bind(rehearsal_path)
    require(rehearsal_ref["sha256"] == REHEARSAL_SHA, "Exact independently bound input rehearsal required")
    rehearsal = read(rehearsal_path)
    require(rehearsal["protected_repeats"]["sha256"] == PROTECTED_REPEATS_SHA
            and rehearsal["exact_paired_programs"] == 450 and rehearsal["human_outcomes_opened"] is False,
            "Expected protected R3 rehearsal without behavioral outcomes")
    audit = read(checked(rehearsal["protected_repeats"]))
    registration = read(checked(audit["registration"]))
    source = registration["input_proofs"]
    protocol = read(checked(source["protocol"]))["tasks"][TASK]["folds"]["source"][0]
    jobs = {job["kernel_slug"]: job for job in read(checked(source["neutral_jobs"]))["jobs"]}
    inventories = [source[f"neutral_inventory_{i}"] for i in range(3)]
    archive = Archive(inventories, jobs, TASK)
    by_repeat = defaultdict(list)
    for row in rows(source["neutral_endpoints"]):
        require(row["source_id"] in protocol["train_ids"], "Non-TRAIN outcome identity in the paired pilot")
        by_repeat[row["repeat"]].append(row)
    require(set(by_repeat) == {0, 1, 2} and all(len(repeat) == 150 for repeat in by_repeat.values()),
            "Each repeat must preserve all 150 selected ownTRAIN images")
    with np.load(checked(source["frozen_inputs"]), allow_pickle=False) as stored:
        frozen_hz = dict(zip(stored["index"], stored["physical_additional_rates_Hz"], strict=True))

    cfg = WangConfig(3, batch_size=20, seed=SEED, stim_on_ms=50., stim_off_ms=1050.)
    require(cfg.to_dict() == rehearsal["baseline_physical_config"], "Input rehearsal used a different native config")
    output.mkdir(parents=True, exist_ok=False)
    bindings = []
    shards = {}
    for repeat, repeat_rows in sorted(by_repeat.items()):
        folder = output / f"r{repeat}"
        folder.mkdir()
        batch_rows = defaultdict(list)
        for row in repeat_rows:
            identity = row["physical_native_path"]
            require(identity["version"] == 1 and identity["seed"] == SEED and identity["slot"] == row["slot"],
                    "Paired native seed, version or slot differs")
            batch_rows[identity["ref"], identity["batch"]].append(row)
        require(len({ref for ref, _ in batch_rows}) == 1 and sorted(i for _, i in batch_rows) == list(range(8, 21)),
                "Exact archived data grouping required")
        batches = []
        arrays = []
        anchor_file = folder / "anchor.npz"
        for (ref, index), matches in sorted(batch_rows.items()):
            prefix = f"human_outputs/batches/batch_{index:04d}/"
            meta = read(archive.get(ref, prefix + "batch.json"))
            raw = archive.get(ref, prefix + "activity.npz")
            for filename in ("batch.json", "activity.npz"):
                archive_key = f"{ref}/1/{prefix}{filename}"
                require(archive.used[archive_key] == rehearsal["archive"][archive_key],
                        "The archived batch differs from the verified rehearsal")
            with np.load(raw, allow_pickle=False) as native:
                archived_evidence = native["input_evidence"]
                require(float(native["gain_hz"]) == GAIN_HZ and archived_evidence.shape == (20, 30, 3)
                        and archived_evidence.dtype == np.float64, "Protected evidence shape or gain differs")
            setting = meta["setting"]
            require(meta["index"] == index and meta["native_seed"] == SEED and meta["input_window_ms"] == [50., 1050.]
                    and all(row["setting"] == setting for row in matches), "Batch identity or protected window differs")
            if not batches:
                require(meta["valid_slots"] == list(range(20)), "Protected replay needs the exact full original batch")
                anchor_file.write_bytes(raw.read_bytes())
                source_inv = next(inv for inv in inventories if read(checked(inv))["ref"] == ref)
                anchor = dict(relative_path="input_anchor/activity.npz", sha256=bind(anchor_file)["sha256"],
                              ref=ref, version=1, batch=index, source_job=jobs[ref]["job"],
                              source_inventory_sha256=source_inv["sha256"])
                batches.append(dict(index=0, phase=REPLAY_PHASE, setting=setting,
                                    items=[visual_item(item, slot, repeat) for slot, item in enumerate(meta["items"])]))
                arrays.append(archived_evidence)
            proposed_batch = len(batches)
            data = np.zeros_like(archived_evidence)
            items = [None] * 20
            for row in matches:
                slot, image = row["slot"], row["index"]
                original = meta["items"][slot]
                require(items[slot] is None and all(original[name] == row[name] for name in
                        ("index", "source_id", "label", "noise_level", "repeat"))
                        and np.array_equal(archived_evidence[slot] * GAIN_HZ, frozen_hz[image]),
                        "Original visual item or exact physical Hz differs")
                data[slot] = archived_evidence[slot]
                items[slot] = visual_item(original, slot, repeat)
                bindings.append(dict(index=image, source_id=row["source_id"], label=row["label"],
                                     noise_level=row["noise_level"], repeat=repeat, slot=slot,
                                     old=row["physical_native_path"], new_batch=proposed_batch))
            batches.append(dict(index=proposed_batch, phase=DATA_PHASE, setting=setting, items=items))
            arrays.append(data)
        plan = dict(schema="human_pilot_native_plan_v1", stage=STAGE, task=TASK, repeat=repeat,
                    seed=1729, neural_seed=SEED, batch_size=20, native_execution=BACKEND,
                    human_outcomes_included=False, raw_human_records_included=False, batches=batches,
                    coverage=dict(image_indices=sorted(row["index"] for row in repeat_rows), native_data_paths=150,
                                  scope="source_0_ownTRAIN_exact_repeat"))
        plan["plan_sha256"] = fingerprint(plan)
        plan_ref = save_new(folder / "plan.json", plan)
        array = folder / f"repeat_{repeat}.npz"
        np.savez_compressed(array, input_evidence=np.stack(arrays))
        array_ref = bind(array)
        manifest_ref = save_new(folder / "manifest.json", dict(schema=SCHEMA, task=TASK, gain_hz=GAIN_HZ,
                                checkpoint_sha256=CHECKPOINT, mapping_sha256=MAPPING,
                                plan_sha256=plan["plan_sha256"], file=array.name, sha256=array_ref["sha256"]))
        job = dict(native_plan=plan, tasks=[TASK], n_choices=3, native_seed=SEED, gain_hz=GAIN_HZ,
                   native_execution=BACKEND, required_GPU_workers=2, circuit_variant=CIRCUIT_VARIANT,
                   stimulus_envelope_ms=1050., expected_checkpoint_sha256={TASK: CHECKPOINT},
                   recurrent_fitting=False, snn_training=False, human_fitting=False, human_data_uploaded=False,
                   evidence_capsule=dict(manifest_sha256=manifest_ref["sha256"]))
        frozen = FrozenBatches(folder, job)
        for batch in batches:
            frozen.batch_input(batch, cfg)
        shards[str(repeat)] = dict(plan=plan_ref, input_manifest=manifest_ref, input_array=array_ref,
                                   anchor=anchor, anchor_file=bind(anchor_file))

    require(len(bindings) == 450 and len({(row["index"], row["repeat"]) for row in bindings}) == 450,
            "Expected 450 distinct baseline/candidate comparisons")
    local_bindings = save_new(output / "local_bindings.json", dict(paths=bindings, keep_local=True))
    return save_new(output / "registration.json", dict(
        schema="goal38_K3_t11_pool_common_pilot_registration_v1", status="verified_archived_TRAIN_input_only",
        rehearsal=rehearsal_ref, protected_repeats=rehearsal["protected_repeats"], source=bind(__file__),
        runtime_config=cfg.to_dict(), gain_hz=GAIN_HZ, rho=RHO, data_paths=450, technical_anchor_paths=0,
        shards=shards, local_bindings=local_bindings, raw_human_records_included=False, human_outcomes_opened=False,
        readout=dict(method="gated_sustained_same_winner", threshold_hz=20., dwell_ms=50.,
                     causal_window_ms=50., gate_fraction=.25, margin_hz=0.),
        evaluation=dict(scope="source_0_ownTRAIN", reference="exact original protected t11 R3 slots",
                        endpoints=["response distribution", "accuracy", "mean DT", "mean RT", "mean confidence"],
                        controls="same matched TRAIN observer freedom, report choice guards and repeat dispersion separately",
                        no_held_outcomes=True, new_GPU_repeat_required_for_each_path=True),
        recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rehearsal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.rehearsal.resolve(), args.output.resolve()))
