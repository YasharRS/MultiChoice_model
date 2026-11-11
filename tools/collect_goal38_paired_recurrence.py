"""Verify the complete paired recurrence bank and reproduce its fixed-clock choices."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from behavioral.research.dual_gpu import native_equal
from behavioral.research.paired_recurrence_bank import DATA_PHASE, FrozenBatches, dispatch
from decision.config import WangConfig
from tools.collect_connected_wang_results import verify_rasters
from tools.compare_goal38_fixed_clock_wang import fixed_clock_features
from tools.kaggle_parallel_vision import now, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_standalone_readback_v2 import verify_receipt
from tools.validate_goal38_reporting_folds import checked, require
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def response_rows(raw, k):
    counts = raw["pool_counts"]
    require(counts.shape == (20, k, 30000) and counts.dtype.kind in "ui" and int(counts.max()) <= 240,
            "Raw count geometry or values differ")
    verify_rasters(raw, counts, k)
    _, choice, tie, timeout = fixed_clock_features(counts, raw["time_ms"])
    return [dict(choice=int(c), tie=bool(t), timeout=bool(o)) for c, t, o in zip(choice, tie, timeout, strict=True)]


def qualified_parallel(inv, job):
    plan = job["native_plan"]
    proof = inv.json("human_outputs/parallel_execution.json")
    launch = inv.json("human_outputs/parallel_replay_approved.json")
    require(proof["status"] == "complete" and proof["dispatch"] == dispatch(plan)
            and launch["status"] == "verified" and len(set(launch["physical_devices"])) == 2
            and all(item["passed"] for item in launch["checks"].values())
            and proof["actual_extra_replay_paths_used_as_data"] == 0, "Two actual GPU replays required")
    anchor = job["baseline_anchor"]
    anchor_path = inv.get("wang_code/" + job["bundle_sha256"][:16] + "/" + anchor["relative_path"])
    require(sha(anchor_path) == anchor["sha256"], "Published ON anchor differs from the original archived bytes")
    original = arrays(anchor_path)
    results = []
    for gpu in (0, 1):
        prefix = f"human_outputs/parallel_workers/gpu{gpu}/"
        row = proof["workers"][gpu]
        gate = inv.json("human_outputs/" + row["gate_path"] + "/report.json")
        require(row["status"] == "complete" and row["gpu"] == gpu and gate["passed"] is True
                and row["physical_pci"] == launch["physical_devices"][gpu], "Physical parity or device binding differs")
        replay = arrays(inv.get(prefix + "replay_parallel/activity.npz"))
        require(native_equal(original, replay)["passed"]
                and np.array_equal(original["input_evidence"], replay["input_evidence"])
                and float(original["gain_hz"]) == float(replay["gain_hz"]),
                "Independent physical replay differs from the archived ON input")
        results.append(inv.json(prefix + "replay_parallel.json"))
    require(max(x["native_start"] for x in results) < min(x["native_end"] for x in results),
            "No measured overlap on two physical devices")


def new_paths(job, saved, submission, work):
    task = job["tasks"][0]
    k = job["n_choices"]
    require(saved["status"] == "COMPLETE" and saved["ref"] == job["kernel_slug"]
            and saved["version_number"] == 1, "Exact completed v1 job required")
    inv = WindowsArtifactInventory(work / "artifact_inventory" / (job["job"] + ".json"), job, saved, work)
    require(inv.value["backup_complete"] and not inv.unavailable, "Preserve every available output before scoring")
    pin = verify_pinned_worker(job, submission, inv)
    plan = job["native_plan"]
    report = inv.json("human_outputs/report.json")
    cfg = WangConfig(k, batch_size=20, seed=job["native_seed"], stim_on_ms=50, stim_off_ms=1050)
    require(report["status"] == "complete" and report["config"] == cfg.to_dict()
            and report["job"] == {n: v for n, v in job.items() if n != "notebook_sha256"}
            and inv.json("human_outputs/native_plan.json") == plan
            and report["result"]["trial_count"] == plan["coverage"]["native_data_paths"],
            "Frozen report and complete registered geometry required")
    source = FrozenBatches(work / task, job)
    qualified_parallel(inv, job)
    results = {}
    for batch in plan["batches"]:
        if batch["phase"] != DATA_PHASE:
            continue
        prefix = f"human_outputs/batches/batch_{batch['index']:04d}/"
        meta = inv.json(prefix + "batch.json")
        evidence, gain, slots, parameters, schedule, audit = source.batch_input(batch, cfg)
        require(all(meta[key] == val for key, val in batch.items()) and meta["valid_slots"] == slots
                and meta["native_seed"] == cfg.seed and meta["circuit_parameters"] == parameters.to_dict()
                and meta["input_window_ms"] == [50., 1050.] and meta["paired_input_sha256"] == audit["paired_input_sha256"],
                "Published stimulus, runtime parameter or slot differs")
        receipt = meta["runtime_argument_receipt"]
        receipt_name = "human_outputs/" + receipt["relative_path"]
        require(sha(inv.get(receipt_name)) == receipt["sha256"], "Parameter receipt bytes differ")
        verify_receipt(inv, receipt_name, [parameters.to_dict()] * 20, schedule)
        raw_path = inv.bound(prefix + "activity.npz", meta["artifacts"]["activity.npz"])
        if raw_path is None:
            raw_path = inv.get(prefix + "activity.npz")
        raw = arrays(raw_path)
        require(np.array_equal(raw["input_evidence"], evidence) and float(raw["gain_hz"]) == gain,
                "Raw sensory archive differs from the registered rates")
        responses = response_rows(raw, k)
        for slot in slots:
            item = batch["items"][slot]
            key = item["index"], item["repeat"]
            require(key not in results, "Repeated physical stimulus/repetition")
            results[key] = dict(output=responses[slot], physical=dict(ref=job["kernel_slug"], version=1,
                batch=batch["index"], slot=slot, seed=cfg.seed), activity=bind(raw_path))
    require(len(results) == plan["coverage"]["native_data_paths"], "Wrong verified number of new image paths")
    return results, dict(account=job["account"], ref=job["kernel_slug"], version=1,
                         verified_data_paths=len(results), inventory=bind(inv.path), runtime=pin)


def combine(task, pair_map, generated):
    k = int(task[0])

    @lru_cache(maxsize=3)
    def cached(path, digest):
        data = arrays(checked({"path": path, "sha256": digest}))
        rates = data["input_evidence"] * float(data["gain_hz"])
        return rates, response_rows(data, k)

    def archive(path, slot):
        rates, outputs = cached(path["path"], path["sha256"])
        return rates[slot], outputs[slot]

    groups = defaultdict(list)
    for item in pair_map["pairs"]:
        groups[item["original_ON_activity"]["path"]].append(item)
    pairs = []
    for group in groups.values():
        for item in group:
            key = item["index"], item["repeat"]
            on = item["original_ON"]
            left_rates, response_on = archive(item["original_ON_activity"], on["slot"])
            reuse = item.get("reused_OFF")
            if reuse:
                require(key not in generated, "Cached OFF path was simulated again")
                off, activity = reuse["physical_path"], reuse["activity"]
                right_rates, response_off = archive(activity, off["slot"])
            else:
                result = generated.pop(key)
                off, activity, response_off = result["physical"], result["activity"], result["output"]
                right_rates, checked_output = archive(activity, off["slot"])
                require(checked_output == response_off, "Fixed-clock replay differs")
            require(on["seed"] == off["seed"] and on["slot"] == off["slot"]
                    and np.array_equal(left_rates, right_rates), "Paired physical stream or rates changed")
            pairs.append(dict(item, OFF_activity=activity, OFF_physical=off, ON_response=response_on,
                              OFF_response=response_off, cached_OFF=bool(reuse)))
    pairs.sort(key=lambda row: (row["repeat"], row["index"]))
    n = 540 if k == 3 else 720
    require(not generated and len(pairs) == n*3 and all((row["repeat"], row["index"]) == divmod(i, n)
                for i, row in enumerate(pairs)), "Exact three native paths per original image required")
    return pairs


def collect(jobs_path, work, output):
    manifest = read(jobs_path)
    preparation = read(work / "preparation.json")
    require(bind(jobs_path) == preparation["jobs_manifest"], "Preparation and manifest do not match")
    terminal = read(work / "terminal_deployment_01.json")
    official = read(work / "server_submission_validation_01.json")
    require(terminal["run_id"] == manifest["run_id"] == preparation["run_id"]
            and official["jobs_manifest_sha256"] == sha(jobs_path) and official["status"] == "verified",
            "Official source/version receipts are required")
    submissions = {row["ref"]: row for row in official["jobs"]}
    generated = defaultdict(dict)
    results = []
    for job in manifest["jobs"]:
        paths, report = new_paths(job, terminal["jobs"][job["job"]], submissions[job["kernel_slug"]], work)
        task = job["tasks"][0]
        require(not generated[task].keys() & paths.keys(), "Duplicate OFF path across job accounts")
        generated[task].update(paths)
        results.append(report)
    output.mkdir()
    tasks = {}
    for task in ("3class", "4class"):
        pairs = combine(task, read(checked(preparation["tasks"][task]["pair_map"])), generated[task])
        path = output / (task + "_pairs.jsonl")
        with path.open("x", encoding="utf-8") as stream:
            for row in pairs:
                stream.write(json.dumps(row) + "\n")
        tasks[task] = dict(pairs=bind(path), native_pairs=len(pairs), cached_OFF=sum(r["cached_OFF"] for r in pairs),
                           changed_fixed_clock_responses=sum(r["ON_response"] != r["OFF_response"] for r in pairs))
    result = dict(schema="verified_goal38_paired_recurrence_R3_v1", status="verified", tasks=tasks, jobs=results,
                  source=bind(__file__), preparation=bind(work / "preparation.json"), recorded_at=now(),
                  native_paths=sum(r["verified_data_paths"] for r in results),
                  behavioral_fits_run=0, human_outcomes_used=False, final_R10=False, goal_complete=False)
    write_json(output / "comparison.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = collect(arguments.jobs.resolve(), arguments.work.resolve(), arguments.output.resolve())
    print(json.dumps({"status": result["status"], "native_paths": result["native_paths"]}))
