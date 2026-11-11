"""Verify the 60 exact K3 oracle paths and emit a portable GPU job contract."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from behavioral.pilot.common import write
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research import goal38_k3_image_oracle_gpu as runtime
from bridge.schedule import construct_schedule
from decision.readout import causal_rates
from tools.kaggle_parallel_vision import state_lock
from tools.prepare_goal38_k3_image_oracle import WORK, binding, checked, digest_array, read, require, slot_proof


PREPARATION_SHA = "30c2e7bce775a0317521312b623335dc805a43f198a3865a99d9405aaec5bde0"
MODULES = (
    "behavioral/research/goal38_k3_image_oracle_gpu.py",
    "behavioral/research/descriptive_native_contract.py",
    "bridge/descriptive_native_capsule.py",
    "tools/prepare_goal38_k3_image_oracle.py",
)


def anchor_files(prep):
    inventory = read(checked(prep["original_inventory"], WORK))
    require(inventory["ref"] == runtime.REF and inventory["version_number"] == 1 and inventory["backup_complete"]
            and inventory["session_status"] == "COMPLETE", "Original anchor must be terminal and preserved")
    files = {x["name"]: dict(path=x["local_path"], sha256=x["sha256"]) for x in inventory["files"]}
    prefix = f"human_outputs/batches/batch_{runtime.ANCHOR_BATCH:04d}/"
    raw = files[prefix+"activity.npz"]
    selected = files[prefix+"selected_readout.npz"]
    meta = read(checked(files[prefix+"batch.json"], WORK))
    require(raw["sha256"] == runtime.ANCHOR_RAW and selected["sha256"] == runtime.ANCHOR_READOUT
            and meta["native_seed"] == runtime.SEED and meta["setting"] == prep["scope"]["original_parent_setting"]
            and meta["decision_readout_policy"] == runtime.READOUT
            and meta["valid_slots"] == list(range(20)), "Original full t11 batch fixture changed")
    return raw, selected, meta["items"]


def copy_checked(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    path = checked(source, WORK)
    with path.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    ref = binding(target)
    require(ref["sha256"] == source["sha256"], "Staged archive input changed")
    return ref


def check_original_slots(prep, bundle):
    selected = {item["index"]: item for batch in bundle["plan"]["batches"]
                for item in batch["items"] if item is not None}
    groups = {}
    for item in selected.values():
        groups.setdefault(item["parent_path"]["batch"], []).append(item)
    records = {r["archived_batch"]: r for r in prep["original_activity_and_selected_readout"]}
    require(set(groups) == set(records) and len(groups) == 22, "Packed plans changed original group support")
    seen = []
    for batch, items in groups.items():
        record = records[batch]
        raw = runtime.load_archive(checked(record["activity"], WORK))
        saved = runtime.load_archive(checked(record["selected_readout"], WORK))
        metadata = read(checked(record["batch_metadata"], WORK))
        require(metadata["native_seed"] == runtime.SEED and metadata["decision_readout_policy"] == runtime.READOUT
                and digest_array(raw["time_ms"]) == bundle["manifest"]["clock_sha256"],
                "An original trial changed physical seed, clock or readout")
        readout = apply_policy(causal_rates(raw["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50),
                              raw["time_ms"], runtime.READOUT, window_ms=1000.)
        require(set(saved) == set(readout) and all(saved[k].dtype == readout[k].dtype
                and np.array_equal(saved[k], readout[k], equal_nan=True) for k in readout),
                "Archived selected readout cannot be reconstructed from original raw counts")
        for item in items:
            slot = item["expected_slot"]
            original = metadata["items"][slot]
            require(all(original[k] == item[k] for k in ("index", "split", "source_id", "label",
                                                         "noise_level", "repeat", "expected_slot"))
                    and slot_proof(raw, readout, slot) == item["neutral_expected"]
                    and np.array_equal(raw["input_evidence"][slot],
                                       bundle["payload"]["neutral_evidence"][bundle["positions"][item["index"]]]),
                    "Packed-neutral comparison changed an original physical image or readout")
            seen.append(item["index"])
    require(len(seen) == len(set(seen)) == 60, "Independent original slot reconstruction is incomplete")


def check_programs(bundle):
    manifest = bundle["manifest"]
    ticks = np.rint(np.linspace(50., 1050., 31)/.1).astype(int)
    neutral_paths = candidate_paths = 0
    for batch in bundle["plan"]["batches"]:
        evidence, old, retained = runtime.stimulus(bundle, batch, runtime.PARITY_PHASE)
        new_evidence, changed, valid = runtime.stimulus(bundle, batch, runtime.DATA_PHASE)
        padding = sorted(set(range(20)) - set(valid))
        require(valid == retained and np.array_equal(old, construct_schedule(evidence, runtime.GAIN, offset_ms=1050.))
                and not np.any(new_evidence[padding]) and not np.any(changed[:, padding])
                and not np.any(changed[:500]) and not np.any(changed[10500:]),
                "Old or new physical sensory timing, active slots, or padding differs")
        for slot in valid:
            index = bundle["positions"][batch["items"][slot]["index"]]
            expected = bundle["payload"]["oracle_rates_hz"][index]
            require(np.array_equal(changed[ticks[:-1], slot], expected)
                    and all(np.all(changed[start:stop, slot] == expected[bin_index])
                            for bin_index, (start, stop) in enumerate(zip(ticks[:-1], ticks[1:], strict=True))),
                    "The actual TimedArray must receive byte-identical physical candidate rates")
        neutral_paths += len(retained)
        candidate_paths += len(valid)
    evidence, anchor, slots = runtime.stimulus(bundle, {}, "protected_full_anchor")
    require(neutral_paths == candidate_paths == 60 and slots == list(range(20))
            and np.array_equal(anchor, construct_schedule(evidence, manifest["original_gain_hz"], offset_ms=1050.)),
            "Original full anchor or 60-path matched schedule cannot be reproduced")


def check_barrier(output, plan):
    """Exercise the file barrier using synthetic receipts, without launching a GPU worker."""
    with TemporaryDirectory(dir=output, prefix="local_gate_") as tmp:
        root = Path(tmp).resolve()
        require(root.is_relative_to(output), "Local test scratch escaped the fresh test output")
        peers = [root/f"gpu{i}" for i in range(2)]
        marker = root/"packed_neutral_approved.json"
        write(root/"anchor_parallel_approved.json", {"status": "verified"})
        for gpu, peer in enumerate(peers):
            rows = []
            for i in runtime.ASSIGNMENT[str(gpu)]:
                expected = [item["index"] for item in plan["batches"][i]["items"] if item is not None]
                write(peer/"neutral"/f"batch_{i:04d}"/"replay_verification.json", {"status": "verified", "retained_indices": expected})
                rows.append(dict(index=i, phase=runtime.PARITY_PHASE, n=len(expected)))
            write(peer/"neutral_finished.json", dict(status="verified", buckets=rows))
            if gpu == 0:
                runtime.approve_neutral(root, peers, plan)
                require(not marker.exists(), "The barrier accepted only one GPU")
        last = peers[1]/"neutral/batch_0005/replay_verification.json"
        good = read(last)
        write(last, dict(good, status="failed"))
        try:
            runtime.approve_neutral(root, peers, plan)
        except ValueError:
            require(not marker.exists(), "A bad bucket still opened the candidate gate")
        else:
            raise ValueError("A failed packed neutral bucket did not block candidate execution")
        write(last, good)
        runtime.approve_neutral(root, peers, plan)
        passed = read(marker)
        require(passed["status"] == "verified" and passed["retained_technical_paths"] == 60
                and passed["candidate_paths_before_approval"] == 0 and len(passed["buckets"]) == 6,
                "The all-bucket barrier does not produce exact 60-path evidence")


def preflight(preparation, output):
    started, wall = process_time(), perf_counter()
    preparation = checked({"path": preparation, "sha256": PREPARATION_SHA}, WORK)
    output = output.resolve()
    require(output.is_relative_to(WORK.resolve()) and not output.exists(), "Fresh scoped preflight directory required")
    prep = read(preparation)
    require(prep["schema"] == "goal38_K3_image_oracle_offline_preparation_v1" and prep["status"] == "prepared_not_submitted"
            and prep["packed_groups"] == 6 and prep["original_groups"] == 22 and prep["planned_candidate_paths"] == 60
            and prep["actual_packed_cuda_parity"] == "pending_hard_gate",
            "The original exact preparation must remain immutable")
    raw, selected, items = anchor_files(prep)
    source = {Path(spec["path"]).name: spec for spec in prep["portable_files"]}
    require(set(source) == {"manifest.json", "plan.json", "schedules.npz"}, "Only known oracle assets are eligible")
    fields = dict(n_choices=3, tasks=["3class"], native_execution=runtime.BACKEND,
                  circuit_variant=runtime.CIRCUIT_VARIANT, expected_checkpoint_sha256={"3class": runtime.PROTECTED["3class"]["checkpoint"]},
                  decision_readout=runtime.READOUT, native_seed=runtime.SEED, stimulus_envelope_ms=1050.,
                  required_docker_image=runtime.IMAGE, required_nvcc_version="12.8.93", required_GPU_workers=2,
                  recurrent_fitting=False, snn_training=False, human_data_uploaded=False, raw_human_records_included=False,
                  image_oracle=dict(relative_directory="oracle_input", manifest_sha256=source["manifest.json"]["sha256"]),
                  protected_anchor=dict(raw=dict(relative_path="oracle_anchor/activity.npz", sha256=raw["sha256"],
                                                  ref=runtime.REF, version=1, batch=runtime.ANCHOR_BATCH),
                                        readout=dict(relative_path="oracle_anchor/selected_readout.npz", sha256=selected["sha256"]),
                                        items=items))
    with state_lock(output.with_suffix(".lock")):
        require(not output.exists(), "Do not overwrite an immutable runtime preflight")
        package = output / "portable_runtime"
        package.mkdir(parents=True)
        members = {"oracle_input/"+name: value for name, value in source.items()}
        members.update({"oracle_anchor/activity.npz": raw, "oracle_anchor/selected_readout.npz": selected})
        portable = {name: copy_checked(ref, package/name) for name, ref in members.items()}
        bundle = runtime.preflight_job(fields, package)
        check_original_slots(prep, bundle)
        check_programs(bundle)
        check_barrier(output, bundle["plan"])
        output_file = output / "preflight.json"
        root = Path(__file__).resolve().parents[1]
        modules = {name: binding(root/name) for name in MODULES}
        require(modules[MODULES[-1]] == prep["source"], "Runtime neutral guard changed after the prepared input was sealed")
        write(output_file, dict(schema="goal38_K3_image_oracle_runtime_preflight_v1", status="verified_inputs_not_submitted",
            recorded_at=datetime.now(timezone.utc).isoformat(), source=binding(__file__), preparation=binding(preparation),
            job_fields=fields, required_portable_members=portable, required_source_members=modules,
            original_native_data_groups=22, packed_candidate_batches=6, packed_neutral_batches=6,
            original_archived_slots_reverified=60, original_full_anchor_reverified=True,
            candidate_absolute_rate_schedule_replayed=True, hardware_gate_exercised_on_synthetic_receipts_only=True,
            actual_packed_cuda_parity="pending_remote_hard_gate", no_candidate_before_all_packed_and_full_replays=True,
            original_human_outcomes_opened=False, native_executions=0, no_submission=True, fit_performed=False,
            process_seconds=process_time()-started, wall_seconds=perf_counter()-wall))
    return binding(output_file)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(preflight(args.preparation, args.output)))
