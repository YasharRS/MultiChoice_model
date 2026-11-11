"""Independently prove complete native K4 ON paths, then compare locked TRAIN choices."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from behavioral.research.dual_gpu import native_equal
from decision.config import WangConfig
from tools.audit_goal38_k4_dominant_evidence import aggregate_targets, checked, read_binding, require, sha, write
from tools.build_goal38_k4_dominant_evidence import ADAPTER, ON, PHASE, SEED
from tools.collect_goal38_paired_recurrence import arrays, response_rows
from tools.compare_goal38_fixed_clock_wang import fixed_clock_features
from tools.protected_kinetic_api import bind, read
from tools.review_goal38_paired_recurrence_runtime import CPU_REF, complete_transport, source_files, validate_gate
from tools.review_standalone_readback_v2 import verify_receipt
from tools.score_goal38_descriptive_native import choice_only
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory

REG_SCHEMA = "goal38_K4_dominance_native_TRAIN_registration_v1"
NATIVE_SCHEMA = "goal38_K4_dominance_verified_native_R3_v1"
SCORE_SCHEMA = "goal38_K4_dominance_paired_TRAIN_choice_v1"
CHOICE = ("choice_jsd", "accuracy_mae")
GUARDS = CHOICE + ("max_response_bias", "tie_fraction", "timeout_fraction")


def register(preparation, output):
    prep = read(preparation)
    require(prep["schema"] == "goal38_k4_dominant_evidence_preparation_v1"
            and prep["planned_new_paths"] == 1680 and prep["held_outcomes_read"] is False,
            "Only the exact prospective K4 ownTRAIN preparation is eligible")
    cold = read_binding(prep["cold_source_preflight"])
    require(cold["jobs_manifest"] == prep["jobs_manifest"]
            and cold["status"] == "verified_offline_before_submission", "Cold preflight is not the submitted source")
    screen = read_binding(prep["cpu_screen"])
    original = read_binding(read_binding(screen["registration"])["original_scope"])
    require(prep["original_protocol"] == original["protocol"]
            and prep["protected_native_bank"] == original["native"], "Protected origin changed")
    return write(output, dict(
        schema=REG_SCHEMA, status="locked_before_native_outcome_scoring",
        source=bind(__file__), preparation=bind(preparation), train_aggregate=original["train_aggregate"],
        protocol=original["protocol"], context="source_0", task="4class",
        report_basis=bind(Path(fixed_clock_features.__code__.co_filename)),
        eligibility="Three complete private pinned v1 shards; rehash all published files, exact "
                    "CPU/CUDA gate on both devices, replay original physical ON anchor twice with "
                    "observed overlap, verify every image-rate program and circuit argument, "
                    "exact local index/repeat/slot/seed and all 1,680 native paths.",
        comparison="Existing fixed-clock, same independently read causal counts for protected "
                   "actual ON and new actual ON. Aggregate original 560 source_0 TRAIN images over "
                   "all 20 class/noise cells and use three original matched physical repeats. "
                   "Noise-only control from original TRAIN pooled choices. Compare JSD, accuracy "
                   "MAE, max response bias, ties/omissions, focal rival confusion and per-repeat.",
        gate="Strict lower JSD and accuracy MAE than paired protected ON and no-image, no higher "
             "bias/ties/omissions than paired ON, positive recall each class. Passing supports "
             "further evaluation only; no held outcomes or observer fitting.",
        final_R10=False, human_fit_accepted=False, held_outcomes_read=False))


def load_registration(registration, digest):
    require(sha(registration) == digest, "Exact pre-outcome registration required")
    reg = read(registration)
    require(reg["schema"] == REG_SCHEMA and reg["source"] == bind(__file__)
            and reg["status"] == "locked_before_native_outcome_scoring" and not reg["held_outcomes_read"],
            "Unexpected comparison lock")
    checked(reg["report_basis"])
    return reg, read_binding(reg["preparation"])


def prove_parallel(inv, job, adapter, code_prefix):
    execution = inv.json("human_outputs/parallel_execution.json")
    approval = inv.json("human_outputs/parallel_replay_approved.json")
    require(execution["status"] == "complete" and execution["dispatch"] == adapter["dispatch"](job["native_plan"])
            and approval["status"] == "verified" and len(set(approval["physical_devices"])) == 2
            and all(check["passed"] for check in approval["checks"].values())
            and execution["actual_extra_replay_paths_used_as_data"] == 0, "Parallel proof failed")
    anchor = job["baseline_anchor"]
    anchor_path = inv.get(code_prefix + anchor["relative_path"])
    require(sha(anchor_path) == anchor["sha256"], "Protected ON anchor bytes changed")
    expected = arrays(anchor_path)
    replay, gates = [], []
    for dev in (0, 1):
        worker_prefix = f"human_outputs/parallel_workers/gpu{dev}/"
        worker = execution["workers"][dev]
        require(worker["status"] == "complete" and worker["gpu"] == dev
                and worker["physical_pci"] == approval["physical_devices"][dev],
                "Wrong physical CUDA device or worker")
        candidate = arrays(inv.get(worker_prefix + "replay_parallel/activity.npz"))
        require(native_equal(expected, candidate)["passed"]
                and np.array_equal(expected["input_evidence"], candidate["input_evidence"])
                and float(expected["gain_hz"]) == float(candidate["gain_hz"]), "Protected native ON replay differs")
        gates.append(validate_gate(inv, "human_outputs/" + worker["gate_path"], code_prefix + CPU_REF, 4))
        replay.append(inv.json(worker_prefix + "replay_parallel.json"))
    require(max(x["native_start"] for x in replay) < min(x["native_end"] for x in replay),
            "No measured overlap on two actual GPU devices")
    return gates


def verify_shard(job, work, saved, official):
    require(saved["status"] == "COMPLETE" and saved["version_number"] == 1 and saved["ref"] == job["kernel_slug"],
            "Exact private v1 is not successfully terminal")
    inv = WindowsArtifactInventory(work / "artifact_inventory" / (job["job"] + ".json"), job, saved, work)
    require(inv.value["backup_complete"] and not inv.unavailable, "Incomplete artifact preservation")
    pin = verify_pinned_worker(job, official, inv)
    prefix = source_files(inv, job)
    bundle = checked(dict(path=job["bundle_path"], sha256=job["bundle_sha256"]))
    with ZipFile(bundle) as archive:
        adapter = dict(__name__="goal38_k4_dominance_verified_archive")
        exec(compile(archive.read(ADAPTER), ADAPTER, "exec"), adapter)
    plan = job["native_plan"]
    cfg = WangConfig(4, batch_size=20, seed=SEED, stim_on_ms=50, stim_off_ms=1050)
    report = inv.json("human_outputs/report.json")
    require(report["status"] == "complete" and report["config"] == cfg.to_dict()
            and report["job"] == {n: v for n, v in job.items() if n != "notebook_sha256"}
            and inv.json("human_outputs/native_plan.json") == plan
            and report["result"]["trial_count"] == 560, "Runtime report, plan or scored coverage changed")
    capsule = adapter["FrozenBatches"](work / "paired_inputs", job)
    gates = prove_parallel(inv, job, adapter, prefix)
    results = {}
    for batch in plan["batches"]:
        if batch["phase"] != PHASE:
            continue
        folder = f"human_outputs/batches/batch_{batch['index']:04d}/"
        meta = inv.json(folder + "batch.json")
        evidence, gain, valid, physical, schedule, audit = capsule.batch_input(batch, cfg)
        require(all(meta[k] == v for k, v in batch.items()) and meta["valid_slots"] == valid
                and meta["native_seed"] == SEED and meta["circuit_parameters"] == physical.to_dict() == ON
                and meta["input_window_ms"] == [50., 1050.] and meta["paired_input_sha256"] == audit["paired_input_sha256"],
                "Published clock, candidate Hz, physical circuit or slots differ")
        receipt = meta["runtime_argument_receipt"]
        path = "human_outputs/" + receipt["relative_path"]
        require(sha(inv.get(path)) == receipt["sha256"], "Actual parameter receipt changed")
        complete_transport(inv.json(path))
        require(verify_receipt(inv, path, [ON] * 20, schedule)["passed"], "Device ON arguments differ")
        activity = inv.bound(folder + "activity.npz", meta["artifacts"]["activity.npz"])
        require(activity is not None, "Published raster and count artifact was not verified")
        raw = arrays(activity)
        require(np.array_equal(raw["input_evidence"], evidence) and float(raw["gain_hz"]) == gain,
                "Published sensory rates differ from the preflight program")
        responses = response_rows(raw, 4)
        for slot in valid:
            item = batch["items"][slot]
            key = item["index"], item["repeat"]
            require(key not in results, "Duplicate scored path")
            results[key] = dict(path=dict(ref=job["kernel_slug"], version=1, batch=batch["index"],
                                          slot=slot, repeat=item["repeat"], seed=SEED),
                                activity=bind(activity), response=responses[slot])
    require(len(results) == 560, "Missing path in original repeat shard")
    return results, dict(ref=job["kernel_slug"], version=1, repeat=plan["repeat"],
                         rehashed_artifacts=len(inv.verified), inventory=bind(inv.path), runtime=pin, gates=gates)


def verify(registration, digest, terminal, official_path, output):
    reg, prep = load_registration(registration, digest)
    work = Path(reg["preparation"]["path"]).parent
    official = read(official_path)
    manifest = read_binding(prep["jobs_manifest"])
    state = read(terminal)
    require(state["run_id"] == prep["run_id"] == manifest["run_id"]
            and official["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"]
            and len(official["jobs"]) == len(manifest["jobs"]) == 3, "Official private v1 receipts required")
    native, proofs = {}, []
    for job in manifest["jobs"]:
        server, = (r for r in official["jobs"] if r["ref"] == job["kernel_slug"] and r["version"] == 1)
        part, proof = verify_shard(job, work, state["jobs"][job["job"]], server)
        require(not native.keys() & part.keys(), "Duplicate path across accounts")
        native.update(part)
        proofs.append(proof)
    pair_rows = read_binding(prep["local_pair_map"])["pairs"]
    require(len(pair_rows) == len(native) == 1680, "Incomplete original paired ownTRAIN data")
    pairs = []
    for row in pair_rows:
        candidate = native.pop((row["index"], row["repeat"]))
        require(all(candidate["path"][k] == v for k, v in row["candidate"].items())
                and candidate["path"]["slot"] == row["baseline"]["slot"]
                and candidate["path"]["seed"] == row["baseline"]["seed"], "Crossed baseline and candidate streams")
        pairs.append(dict(row, measured_candidate=candidate))
    require(not native, "Unmatched candidate paths remain")
    return write(output, dict(schema=NATIVE_SCHEMA, status="verified", registration=bind(registration), source=bind(__file__),
                             terminal=bind(terminal), official_submission=bind(official_path), jobs=proofs, pairs=pairs,
                             native_paths=len(pairs), human_outcomes_used=False, technical_anchors_used_as_data=0,
                             final_R10=False, human_fit_accepted=False))


def choice_index(response):
    return response["choice"] if response["choice"] >= 0 else 4 if response["tie"] else 5


def compare_choices(pairs, targets):
    groups = sorted({(r["noise_level"], r["label"]) for r in pairs})
    human, matrices = [], {name: [] for name in ("protected_ON", "candidate_ON")}
    cell_results = []
    for noise, label in groups:
        current = [row for row in pairs if (row["noise_level"], row["label"]) == (noise, label)]
        indices = sorted({r["index"] for r in current})
        require(len(indices) == 28 and len(current) % 28 == 0, "Balanced original class/noise cell missing")
        count = sum((targets[i] for i in indices), np.zeros(4, dtype=int))
        human.append(np.r_[count, 0, 0] / count.sum())
        row = dict(noise=noise, label=label, human_choices=count.tolist(), native_paths=len(current))
        for name in matrices:
            values = Counter(choice_index(r[name]) for r in current)
            histogram = np.asarray([values[i] for i in range(6)])
            matrices[name].append(histogram / len(current))
            row[name] = histogram.tolist()
        cell_results.append(row)
    human = np.asarray(human)
    target = SimpleNamespace(matrix=human, groups=groups, k=4)
    matrices["noise_only"] = [human[[n == noise for n, _ in groups]].mean(axis=0) for noise, _ in groups]
    metrics = {name: choice_only(target, np.asarray(m)) for name, m in matrices.items()}
    reference, candidate, no_image = (metrics[name] for name in ("protected_ON", "candidate_ON", "noise_only"))
    gates = {name: (candidate[name] < min(reference[name], no_image[name]) if name in CHOICE
                    else candidate[name] <= reference[name] + 1e-12) for name in GUARDS}
    recall = [float(np.mean([c["candidate_ON"][label] / c["native_paths"] for c in cell_results
                             if c["label"] == label])) for label in range(4)]
    gates["all_class_recall_positive"] = min(recall) > 0
    return dict(metrics=metrics, gates=gates, recall=recall, cells=cell_results, all_gates_pass=all(gates.values()),
                changed_native_responses=sum(r["protected_ON"] != r["candidate_ON"] for r in pairs))


def score(registration, digest, bank_path, bank_digest, output):
    reg, _ = load_registration(registration, digest)
    require(sha(bank_path) == bank_digest, "Exact native proof digest required")
    bank = read(bank_path)
    require(bank["schema"] == NATIVE_SCHEMA and bank["registration"] == bind(registration) and bank["status"] == "verified"
            and bank["native_paths"] == 1680 and bank["human_outcomes_used"] is False,
            "A verified native bank is required before reading TRAIN outcomes")
    pairs = bank["pairs"]
    targets = aggregate_targets(reg["train_aggregate"], {r["index"] for r in pairs})

    @lru_cache(maxsize=36)
    def replay(path, digest):
        return response_rows(arrays(checked(dict(path=path, sha256=digest))), 4)

    for row in pairs:
        bound = row["baseline_activity"]
        row["protected_ON"] = replay(bound["path"], bound["sha256"])[row["baseline"]["slot"]]
        row["candidate_ON"] = row["measured_candidate"]["response"]
    return write(output, dict(schema=SCORE_SCHEMA, status="verified_paired_original_source_0_TRAIN",
        source=bind(__file__), registration=bind(registration), native=bind(bank_path), ownTRAIN_observations=11200,
        paired_paths=1680, aggregate=compare_choices(pairs, targets),
        per_repeat={str(rep): compare_choices([r for r in pairs if r["repeat"] == rep], targets) for rep in range(3)},
        held_outcomes_read=False, new_observer_fits=0, final_R10=False, human_fit_accepted=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    create, native, compare = [subs.add_parser(s) for s in ("register", "verify", "score")]
    create.add_argument("--preparation", type=Path, required=True)
    for stage in (native, compare):
        stage.add_argument("--registration", type=Path, required=True)
        stage.add_argument("--sha256", required=True)
    native.add_argument("--terminal", type=Path, required=True)
    native.add_argument("--official", type=Path, required=True)
    compare.add_argument("--native", type=Path, required=True)
    compare.add_argument("--native-sha256", required=True)
    for stage in (create, native, compare):
        stage.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "register":
        value = register(args.preparation, args.output)
    elif args.stage == "verify":
        value = verify(args.registration, args.sha256, args.terminal, args.official, args.output)
    else:
        value = score(args.registration, args.sha256, args.native, args.native_sha256, args.output)
    print(value)

