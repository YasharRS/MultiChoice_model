"""Score the frozen Goal38 reporting layer on archived full-Wang repetitions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from behavioral.pilot.observation import make_native
from behavioral.research.case_locked_readout import apply_policy, require_row_policy
from behavioral.research.pooled_observation import make_target, score
from behavioral.research.pooled_protocol import read_rows
from decision.readout import causal_rates
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_goal38_full_corpus_choice_reporting import ARMS, NORM, predict_report_probabilities
from tools.score_goal38_descriptive_native import GOAL_WORK, checked, choice_only, joint, new_path, no_image, require


SCHEMA = "goal38_frozen_reporting_archived_repeats_v1"
K3_AUDIT_SHA = "c21288a1a98a77a5bd04d38a1d1fb0cf30ac940b3615cdc28aabe95344a5f1ff"
K4_BANK_SHA = "e08f53671b6da50d35f3cd13a8c4c7414d39027f2892463b06214bfc8999e8fe"
LEVELS = (.68, .74, .80, .86, .92)
ACTIVITY = ("batch.json", "activity.npz", "selected_readout.npz")
FIELDS = ("index", "source_id", "label", "noise_level", "split", "role", "repeat", "expected_slot")


def rows(ref):
    with checked(ref).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def register(state_path, output):
    output = new_path(output)
    state = read(state_path)
    fit = read(checked(state["comparison"]))
    review = read(checked(state["independent_review"]))
    require(fit["descriptive_only"] and review["status"] == "verified_descriptive_prototype"
            and review["comparison"] == state["comparison"]
            and review["original_observations"] == 25200, "Exact independently replayed descriptive reporting model required")
    prior = read(checked(fit["registration"]))
    k3_path = GOAL_WORK / "K3_t11_archived_repeat_disagreement_01.json"
    k3_review = read(k3_path)
    require(sha(k3_path) == K3_AUDIT_SHA and k3_review["status"] == "verified_archived_R3_diagnostic"
            and k3_review["exact_same_physical_identity"]
            and k3_review["physical_equivalence"]["exact_R0_trajectory_matches"] == 150,
            "Exact 150-image archived K3 repeat audit required")
    k3 = read(checked(k3_review["registration"]))["input_proofs"]
    k4_root = GOAL_WORK.parent / "kaggle_parallel_vision" / "20261031t201300z-current-r10-20261101t213001z"
    k4_bank_path = k4_root / "verified_01" / "comparison.json"
    k4_bank = read(k4_bank_path)
    require(sha(k4_bank_path) == K4_BANK_SHA and k4_bank["status"] == "verified", "Verified K4 reference R10 required")
    k4_manifest = bind(Path(state["original_repository"]) / "dist" / "kaggle_parallel_vision"
                       / k4_root.name / "jobs_manifest.json")
    require(k4_manifest["sha256"] == k4_bank["jobs_manifest_sha256"], "K4 original submitted plans differ")
    bank_job, = [job for job in k4_bank["jobs"] if job["task"] == "4class"]
    require(bank_job["full_repeated_coverage"]["native_data_paths"] == 7200, "K4 archive coverage differs")
    k4_jobs = [job for job in read(checked(k4_manifest))["jobs"] if job["n_choices"] == 4]
    require({job["kernel_slug"] for job in k4_jobs} == set(bank_job["shard_refs"]), "K4 shard references differ")
    prior_tasks = {}
    for task, spec in prior["tasks"].items():
        result = fit["results"][task]["result"]
        checked(result)
        prior_tasks[task] = dict(spec, result=result)
    registration = dict(schema=SCHEMA, status="locked_before_repeat_scoring", recorded_at=now(),
        source=bind(__file__), fit=state["comparison"], independent_review=state["independent_review"],
        trials=prior["trials"], prior_tasks=prior_tasks, levels=LEVELS,
        k3=dict(audit=bind(k3_path), repeat_endpoints=k3["neutral_endpoints"],
                repeat_jobs=k3["neutral_jobs"], original_jobs=k3["t11_jobs"],
                inventories=[k3["t11_inventory"], *(k3[f"neutral_inventory_{i}"] for i in range(3))],
                images=150, repeats=3, target_trials=3000),
        k4=dict(audit=bind(k4_bank_path), repeat_jobs=k4_manifest,
                repeat_endpoints=dict(path=bank_job["endpoint_path"], sha256=bank_job["endpoint_sha256"]),
                inventories=[bind(k4_root / "artifact_inventory" / (j["job"] + ".json")) for j in k4_jobs],
                images=720, repeats=10, target_trials=14400),
        policy=dict(primary="Score every non-fit repeat and the equal-weight pooled non-fit repeats on the same human targets.",
                    controls="Identical native paths: hard winner, frozen winner/noise, frozen trajectory/noise. "
                             "No-image frequencies and continuous means by noise use the original full human corpus.",
                    guard="Reference R0 replayed first. Same physical sensory rates and locked circuit within image. "
                          "All three arms preserve tie/timeout mass. Continuous reports retain the original observer.",
                    boundary="Neural repeat stability conditional on shared images and humans; neither held-human testing "
                             "nor independence across images sharing random substreams. No refits, selection, or new simulation."))
    for spec in (registration["k3"], registration["k4"]):
        for ref in (*spec["inventories"], spec["repeat_jobs"], spec["repeat_endpoints"]):
            checked(ref)
    with state_lock(output):
        require(not output.exists(), "Registration already exists")
        write_json(output, registration)
    return bind(output)


class Archive:
    def __init__(self, refs, jobs, task):
        self.inventories = {}
        self.used = {}
        for ref in refs:
            inv = read(checked(ref))
            job = jobs[inv["ref"]]
            require(inv["ref"] not in self.inventories and inv["backup_complete"] and inv["session_status"] == "COMPLETE"
                    and inv["version_number"] == 1 and inv["job"] == job["job"] and inv["account"] == job["account"],
                    "Expected complete exact-version artifact inventory")
            weights = inv["input_weights"]
            require(weights["backup_complete"] and len(weights["files"]) == 1, "Frozen input weights unavailable")
            weight, = weights["files"]
            require(weight["sha256"] == job["expected_checkpoint_sha256"][task]
                    and sha(weight["local_path"]) == weight["sha256"], "Frozen checkpoint differs")
            files = {r["name"]: r for r in inv["files"]}
            require(len(files) == len(inv["files"]), "Duplicate artifact names")
            self.inventories[inv["ref"]] = (Path(inv["local_directory"]).resolve(), files)

    def get(self, ref, name):
        root, files = self.inventories[ref]
        item = files[name]
        path = Path(item["local_path"]).resolve(strict=True)
        require(path.is_relative_to(root) and item["backup_status"] in ("verified", "downloaded")
                and path.stat().st_size == item["downloaded_bytes"] and sha(path) == item["sha256"],
                "Unverified native file: " + name)
        self.used[f"{ref}/1/{name}"] = dict(path=str(path), sha256=item["sha256"])
        return path


def selected_number(a, key, slot):
    value = float(a[key][slot])
    return value if np.isfinite(value) else None


def features_at_decision(rates, clock, row):
    k = rates.shape[0]
    if row["choice"] < 0:
        return np.full((4, k), np.nan)
    tick = int(round((50 + 1000 * row["L_s"]) / .1))
    require(500 <= tick < len(clock) and abs(clock[tick] - 50 - 1000 * row["L_s"]) < 1e-8, "Off-grid decision")
    history = rates[:, 500:tick + 1]
    return np.stack((np.arange(k) == row["choice"], np.log1p(history[:, -1]),
                     np.log1p(history[:, max(0, history.shape[1] - 501)]), np.log1p(history.mean(axis=1))))


def extract(archive, jobs, endpoints, task):
    k = int(task[0])
    grouped = defaultdict(list)
    for row in endpoints:
        p = row["physical_native_path"]
        require(p["version"] == 1 and p["batch"] == row["batch"] and p["slot"] == row["slot"] == row["expected_slot"]
                and p["seed"] == row["native_seed"] and row["task"] == task and row["split"] == "test_noisy",
                "Endpoint is outside the registered actual native path")
        grouped[p["ref"], p["batch"]].append(row)
    features, programs = {}, {}
    for count, ((ref, batch), batch_rows) in enumerate(sorted(grouped.items()), 1):
        prefix = f"human_outputs/batches/batch_{batch:04d}/"
        meta_path, activity_path, readout_path = (archive.get(ref, prefix + name) for name in ACTIVITY)
        job, meta = jobs[ref], read(meta_path)
        planned = job["native_plan"]["batches"][batch]
        policy = job["decision_readout"]
        require(all(meta[key] == planned[key] for key in ("index", "setting", "items", "phase"))
                and meta["index"] == batch and meta["decision_readout_policy"] == policy
                and meta["native_seed"] == job["native_plan"]["neural_seed"], "Native batch plan differs")
        with np.load(activity_path, allow_pickle=False) as z:
            counts, clock, evidence, gain = (z["pool_counts"], z["time_ms"], z["input_evidence"], float(z["gain_hz"]))
        require(counts.shape == (20, k, 30000) and counts.dtype.kind in "ui" and np.max(counts) <= 240
                and np.allclose(clock, np.arange(30000) / 10, rtol=0, atol=1e-8)
                and evidence.shape == (20, 30, k) and np.isfinite(evidence).all() and np.min(evidence) >= 0
                and gain > 0 and np.max(evidence) * gain * .0001 <= 1., "Native activity or rate grid differs")
        rates = causal_rates(counts)
        decisions = apply_policy(rates, clock, policy, window_ms=meta["setting"]["window_ms"])
        with np.load(readout_path, allow_pickle=False) as selected:
            require(all(np.allclose(selected[key], value, atol=1e-8, rtol=1e-10, equal_nan=True)
                        for key, value in decisions.items()), "Native readout did not replay from saved spikes")
            for row in batch_rows:
                slot = row["slot"]
                item = meta["items"][slot]
                require_row_policy(row, policy)
                require(item is not None and row["setting"] == meta["setting"] and row["phase"] == meta["phase"]
                        and row["native_seed"] == meta["native_seed"] and slot in meta["valid_slots"]
                        and all(item[key] == row[key] for key in FIELDS)
                        and all(selected[key][slot] == row[key] for key in ("choice", "tie", "timeout")),
                        "Endpoint metadata or discrete readout differs")
                latency = selected_number(selected, "neural_latency_ms", slot)
                gap = selected_number(selected, "confidence_rate_gap_hz", slot)
                require((None if latency is None else latency / 1000) == row["L_s"] and gap == row["gap_hz"],
                        "Endpoint time or gap differs")
                key = (row["repeat"], row["index"])
                require(key not in features, "Duplicate native image/repeat")
                features[key] = features_at_decision(rates[slot], clock, row)
                programs[key] = evidence[slot] * gain
        if count % 40 == 0 or count == len(grouped):
            print(f"{task} native archive {count}/{len(grouped)} batches", flush=True)
    return features, programs


def score_views(target, endpoints, features, fitted, observer, norms):
    native = make_native(endpoints, target.k)
    actual = score(target, native, observer)
    require(all(not part["missing_model_groups"] for part in actual["endpoint_errors"].values()),
            "A class/noise cell has no time/confidence reports")
    fixed = {n: actual[n] for n in ("DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")}
    all_views = dict(native_winner=native.matrix)
    valid = np.array([r["choice"] >= 0 for r in endpoints])
    require(np.all(np.isfinite(features[valid])) and np.isnan(features[~valid]).all(), "Native omission feature mismatch")
    noise = np.array([r["noise_level"] for r in endpoints])
    conditions = {g: i for i, g in enumerate(target.groups)}
    codes = np.array([conditions[r["noise_level"], r["label"]] for r in endpoints])
    for arm in ARMS:
        x = features[valid, :1] if arm == ARMS[0] else features[valid]
        p = predict_report_probabilities(x.reshape(len(x), -1), noise[valid],
                fitted[arm + "_weights"], fitted[arm + "_offset"], fitted[arm + "_scale"])
        reports = np.zeros((len(endpoints), target.k + 2))
        reports[valid, :target.k] = p
        for i in np.flatnonzero(~valid):
            reports[i, target.k + int(not endpoints[i]["tie"])] = 1.
        all_views[arm] = np.stack([np.average(reports[codes == i], axis=0, weights=native.weights[codes == i])
                                   for i in range(len(conditions))])
        require(np.allclose(all_views[arm][:, -2:], native.matrix[:, -2:], atol=1e-13, rtol=0),
                "Tie or timeout mass changed")
    result = {}
    for name, matrix in all_views.items():
        metrics = choice_only(target, matrix) | fixed
        passed = {n: metrics[n] <= norms[key] for n, key in NORM.items()}
        result[name] = dict(metrics=metrics, normalized_joint=joint(metrics, norms),
                            original_margin_checks=passed, passed_all=all(passed.values()), response_matrix=matrix.tolist())
    return dict(paths=len(endpoints), condition_groups=target.groups, views=result, continuous_curves=actual["curves"])


def run_task(task, reg, human):
    k = int(task[0])
    spec, plan = reg["prior_tasks"][task], reg[f"k{k}"]
    record = read(checked(spec["result"]))
    with np.load(checked(record["arrays"]), allow_pickle=False) as z:
        fitted = dict(z)
    archived = rows(plan["repeat_endpoints"])
    indices = {r["index"] for r in archived}
    index = sorted(indices)
    originals = [r for r in rows(spec["endpoints"]) if r["repeat"] == 0 and r["index"] in indices]
    expected_per_condition = plan["images"] // (len(LEVELS) * k)
    require(len(originals) == len(index) == plan["images"] and len(archived) == len(index) * plan["repeats"]
            and Counter((r["noise_level"], r["label"]) for r in originals)
                == {(n, c): expected_per_condition for n in LEVELS for c in range(k)},
            "Archive coverage changed")
    jobs = read(checked(plan["repeat_jobs"]))["jobs"]
    if k == 3:
        jobs += [j for j in read(checked(plan["original_jobs"]))["jobs"] if j["job"] == "wang-g33ax-3c-t11"]
    else:
        jobs = [j for j in jobs if j["n_choices"] == k]
    jobs = {j["kernel_slug"]: j for j in jobs}
    archive = Archive(plan["inventories"], jobs, task)
    feature, rates = extract(archive, jobs, archived, task)
    original = {r["index"]: r for r in originals}
    samples = {}
    for row in archived:
        i, repeat = row["index"], row["repeat"]
        anchor, path = original[i], row["physical_native_path"]
        require(all(row[key] == anchor[key] for key in ("source_id", "label", "noise_level"))
                and row["setting"]["circuit"] == anchor["setting"]["circuit"]
                and np.allclose(rates[repeat, i], rates[0, i], rtol=1e-15, atol=1e-13),
                "Archived repeat has changed stimulus, circuit or physical sensory program")
        if repeat == 0:
            require(all(row[key] == anchor[key] for key in ("choice", "tie", "timeout", "L_s", "gap_hz"))
                    and np.allclose(feature[repeat, i], fitted["features"][i], atol=2e-13, rtol=0, equal_nan=True),
                    "Fit-repeat features or endpoints changed")
        samples[repeat, i] = (row, (path["seed"], path["slot"]))
    require(set(samples) == {(r, i) for r in range(plan["repeats"]) for i in index}
            and all(len({samples[r, i][1] for r in range(plan["repeats"])}) == plan["repeats"] for i in index)
            and (k != 4 or all(samples[0, i][0]["physical_native_path"] == original[i]["physical_native_path"] for i in index)),
            "Expected distinct within-image streams and original R0 binding")
    support = {(r["source_id"], r["noise_level"], r["label"]) for r in originals}
    scoped = [r for r in human if (r["source_id"], float(r["noise_level"]), int(r["true_label_vision"])) in support]
    require(len(scoped) == plan["target_trials"] and len(support) == len(index)
            and set(Counter((r["source_id"], float(r["noise_level"]), int(r["true_label_vision"])) for r in scoped).values()) == {20},
            "Human stimulus/observation alignment changed")
    target = make_target(scoped, k, norms=spec["norm"])
    training_target = make_target(human, k, norms=spec["norm"])
    observer = read(checked(spec["observer"]))["fit"]
    repeat_sets = {f"R{r}": [r] for r in range(plan["repeats"])}
    repeat_sets["excluding_fit_repeat"] = list(range(1, plan["repeats"]))
    repeat_sets["including_fit_repeat"] = list(range(plan["repeats"]))
    scores = {}
    for name, repeats in repeat_sets.items():
        keys = [(r, i) for r in repeats for i in index]
        scores[name] = score_views(target, [samples[key][0] for key in keys], np.stack([feature[key] for key in keys]),
                                   fitted, observer, spec["norm"])
    if k == 4:
        for arm in ARMS:
            require(all(abs(scores["R0"]["views"][arm]["metrics"][n] - record["arms"][arm]["metrics"][n]) < 1e-12
                        for n in NORM), "Full K4 fit-repeat score did not replay")
    return dict(status="verified", task=task, actual_archived_repeats=plan["repeats"], actual_images=len(index),
                original_human_observations=len(scoped), archived_paths=len(archived), scored_readouts=scores,
                no_image=no_image(target, training_target), original_margins=spec["norm"],
                human_response_matrix=target.matrix.tolist(), condition_groups=target.groups,
                rehashed_native_files=archive.used, score_unchanged_from_saved_fit_repeat=k == 4)


def run(registration, digest, output):
    reg = read(registration)
    require(sha(registration) == digest and reg["source"] == bind(__file__) and reg["schema"] == SCHEMA
            and reg["status"] == "locked_before_repeat_scoring", "Exact preregistration required")
    cpu, started = time.process_time(), time.perf_counter()
    output = new_path(output)
    output.mkdir()
    human = read_rows(checked(reg["trials"]))
    tasks = {}
    for task in ("3class", "4class"):
        rows_task = [r for r in human if r["task"] == task]
        report = run_task(task, reg, rows_task)
        path = output / (task + ".json")
        write_json(path, report)
        tasks[task] = bind(path)
    result = output / "comparison.json"
    write_json(result, dict(schema=SCHEMA, status="verified_archived_neural_repeat_stability",
                            registration=bind(registration), tasks=tasks, newly_simulated_neural_paths=0,
                            human_generalization_test=False, goal_complete=False, recorded_at=now(),
                            process_seconds=time.process_time() - cpu, wall_seconds=time.perf_counter() - started))
    return bind(result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="stage", required=True)
    make = stage.add_parser("register")
    make.add_argument("--state", type=Path, required=True)
    make.add_argument("--output", type=Path, required=True)
    score_archive = stage.add_parser("run")
    score_archive.add_argument("--registration", type=Path, required=True)
    score_archive.add_argument("--sha256", required=True)
    score_archive.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(register(args.state, args.output) if args.stage == "register"
                     else run(args.registration, args.sha256, args.output)))
