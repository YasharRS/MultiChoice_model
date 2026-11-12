"""Replay reciprocal competitor readiness at exact archived W0 K4 commitments."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research import case_locked_readout, gated_sustained_readout, sustained_readout
from decision.readout import causal_rates
from tools import audit_goal40_k4_reservoir_input_scope as sensory
from tools import goal39_k4_archive as archive
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.vision_artifacts import _io_path
from tools.validate_goal38_reporting_folds import checked, require


OUT = archive.WORK / "pooled_human_fit_20261112_v41"
EARLIER = archive.WORK / "goal37_k4_rival_availability_02" / "registration.json"
EARLIER_SHA = "1c16d48fb00b3a32b40a99b83e31ca932245dbdc75d1b35ab8c45754a2c360d9"
HUMAN = OUT / "k4_reciprocal_human_reliability_01.json"
HUMAN_SHA = "8308b470afc3da1092d8272e373a14e7bb49694cedd218a92f580e057adb0f99"
SCHEMA = "goal41_K4_W0_R10_focal_native_rivals_v1"
POLICY = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=0.)
DT = .1
ONSET = 500
WINDOW = 500
LIMIT = 240
STEPS = 30000
PHASE = "full_current_noisy_repeated_evaluation"
FOCAL = {2: 3, 3: 2}
SALT = 20261112
DRAWS = 10000
INDEX = re.compile(rb'"index"\s*:\s*(\d+)')
SOURCES = (Path(__file__), Path(archive.__file__), Path(sensory.__file__), Path(case_locked_readout.__file__),
           Path(gated_sustained_readout.__file__), Path(sustained_readout.__file__),
           Path(causal_rates.__code__.co_filename))


def inputs():
    earlier_ref, human_ref = bind(EARLIER), bind(HUMAN)
    require(earlier_ref["sha256"] == EARLIER_SHA and human_ref["sha256"] == HUMAN_SHA,
            "Prior exact W0 and published focal aggregate provenance required")
    prior = read(checked(earlier_ref))
    refs = {name: prior["inputs"][name] for name in ("protocol", "jobs", "deployment", "endpoint", "bank")}
    refs.update(earlier_registration=earlier_ref, published_human_aggregate=human_ref,
                visual_inspection=bind(sensory.FILES["visual_inspection"][0]))
    require(refs["visual_inspection"]["sha256"] == sensory.FILES["visual_inspection"][1]
            and refs["protocol"]["sha256"] == archive.PROTOCOL_SHA256
            and refs["endpoint"]["sha256"] == archive.ENDPOINTS_SHA256
            and refs["bank"]["sha256"] == archive.BANK_SHA256, "Exact visual or archived W0 references differ")
    protocol = read(checked(refs["protocol"]))
    frozen, gain, samples, ids, ticks = sensory.frozen_inputs(read(checked(refs["visual_inspection"])), protocol)
    focal = {i: samples[i] for i in ids if samples[i]["label"] in FOCAL and samples[i]["noise_level"] == .92}
    require(Counter(r["label"] for r in focal.values()) == {2: 28, 3: 28}
            and len({r["source_id"] for r in focal.values()}) == 56 and ticks[0] == ONSET,
            "Expected the exact two focal source_0 ownTRAIN class/noise cells")
    return refs, focal, frozen, gain, ticks


def scoped(path):
    require(path.resolve().parent == OUT.resolve() and not path.exists(), "Use a fresh focal report")
    return path.resolve()


def register(output):
    start = process_time()
    output = scoped(output)
    refs, focal, _, _, _ = inputs()
    return save_new(output, dict(schema=SCHEMA, status="locked_before_native_focal_trace_replay",
        sources=[bind(path) for path in SOURCES], inputs=refs, policy=POLICY,
        focal_indices=list(focal), trials=560, training_signature=archive.TRAIN_SIGNATURE,
        threshold_support="Strict >240 spikes per 500-tick causal rolling window for 501 consecutive observations "
            "after onset; test at archived unique commit and any earlier completion. The rival need not lead.",
        unique_leader_control="Same threshold and dwell plus strict largest of all four pools. "
            "Replay the original first commitment from exact raw counts. Rival eligibility uses only data through commitment.",
        sensory="Exact archived sensory Hz matches frozen W0. Record reciprocal rank, dose and strict domination "
            "by true pool over first 300 ms, full 1000 ms and through archived unique commit, where defined.",
        abstentions="Retain tie and timeout as observed categories; all commit-relative measurements undefined for both.",
        bootstrap="Percentile intervals from 10,000 seed-20261112 resamples of 28 intact image/source groups per "
            "direction, keeping all 10 measured slot streams together. Conditions on the archived shared physical seed.",
        interpretation="An optimistic threshold-only availability audit, not a new decision rule, calibrated choice "
            "probability, or causal intervention. Compare only to published aggregate focal human shares.",
        raw_human_rows_opened=False, held_outcomes_read=False, new_native_paths=0, new_model_fits=0,
        process_seconds=process_time()-start, recorded_at=now()))


def archived_batches(refs, focal):
    verified = read(checked(refs["bank"]))
    terminal = read(checked(refs["deployment"]))
    jobs = read(checked(refs["jobs"]))
    selected, = (row for row in verified["jobs"] if row["task"] == archive.TASK)
    shards = {row["ref"]: row for row in verified["shards"] if row["task"] == archive.TASK}
    require(verified["status"] == selected["status"] == "verified"
            and verified["all_background_and_preferred_controls_pass"] is True
            and verified["jobs_manifest_sha256"] == refs["jobs"]["sha256"]
            and verified["deployment_sha256"] == refs["deployment"]["sha256"]
            and selected["endpoint_sha256"] == refs["endpoint"]["sha256"]
            and selected["decision_readout"] == POLICY
            and selected["locked_candidate"]["mapping_sha256"] == archive.MAPPING_SHA256
            and selected["full_repeated_coverage"]["native_data_paths"] == 7200
            and len(shards) == 3, "Independent W0 exact-version bank changed")
    inventories, batches, expected = {}, {}, {}
    for job in jobs["jobs"]:
        if job["tasks"] != [archive.TASK]:
            continue
        ref = job["kernel_slug"]
        saved = terminal["jobs"][job["job"]]
        shard = shards[ref]
        plan = job["native_plan"]
        require(saved["status"] == "COMPLETE" and saved["ref"] == ref
                and saved["version_number"] == shard["version"] == job["expected_version_number"] == 1
                and shard["status"] == "verified" and plan["plan_sha256"] == shard["plan_sha256"]
                and plan["neural_seed"] == archive.SEED and job["decision_readout"] == POLICY
                and job["expected_checkpoint_sha256"] == {archive.TASK: archive.CHECKPOINT_SHA256},
                "Wrong native bank, checkpoint, readout or neural seed")
        inventory_path = Path(refs["deployment"]["path"]).parent / "artifact_inventory" / (job["job"] + ".json")
        inv_ref = bind(inventory_path)
        require(inv_ref["sha256"] == shard["inventory_sha256"], "Frozen inventory SHA changed")
        inventory = read(checked(inv_ref))
        require(inventory["ref"] == ref and inventory["version_number"] == 1
                and inventory["session_status"] == "COMPLETE" and inventory["backup_complete"]
                and not inventory["listing_stale"], "Incomplete archived shard")
        files = {row["name"]: row for row in inventory["files"]}
        require(len(files) == len(inventory["files"]), "Duplicate inventory name")
        inventories[ref] = inv_ref
        for batch in plan["batches"]:
            if batch["phase"] != PHASE:
                continue
            slots = {s: row for s, row in enumerate(batch["items"]) if row is not None and row["index"] in focal}
            if not slots:
                continue
            number = batch["index"]
            require(batch["setting"] == selected["locked_candidate"], "Archived batch settings changed")
            batch_key = ref, number
            require(batch_key not in batches, "Duplicate exact-version batch")
            batches[batch_key] = dict(plan=batch, slots=slots, files=files, directory=inventory["local_directory"])
            for slot, item in slots.items():
                idx, repeat = item["index"], item["repeat"]
                require(0 <= slot < 20 and slot == item["expected_slot"] and (idx, repeat) not in expected
                        and item["split"] == "test_noisy" and item["role"] == "full_current_noisy_R10"
                        and all(item[k] == focal[idx][k] for k in archive.SOURCE_FIELDS),
                        "Duplicate or inconsistent focal item")
                expected[idx, repeat] = dict(ref=ref, version=1, batch=number, slot=slot, seed=archive.SEED)
    require(set(inventories) == set(shards)
            and set(expected) == {(i, r) for i in focal for r in range(10)}
            and all(len({expected[i, r]["slot"] for r in range(10)}) == 10 for i in focal),
            "Exact focal R10 support or physical slot uniqueness changed")
    return batches, inventories, expected


def archived_endpoints(ref, expected, focal):
    rows = {}
    with checked(ref).open("rb") as stream:
        for line in stream:
            match = INDEX.search(line)
            require(match is not None, "Archived row has no stimulus index")
            if int(match[1]) not in focal:
                continue
            row = json.loads(line)
            key = row["index"], row["repeat"]
            p = expected[key]
            c, t, o = (row[k] for k in ("choice", "tie", "timeout"))
            require(key not in rows and row["physical_native_path"] == p and row["batch"] == p["batch"]
                    and row["slot"] == row["expected_slot"] == p["slot"] and row["native_seed"] == p["seed"]
                    and all(row[k] == focal[key[0]][k] for k in archive.SOURCE_FIELDS)
                    and row["task"] == archive.TASK and row["split"] == "test_noisy" and row["phase"] == PHASE
                    and type(c) is int and -1 <= c <= 3 and type(t) is type(o) is bool
                    and int(c >= 0) + int(t) + int(o) == 1, "Invalid original focal endpoint")
            case_locked_readout.require_row_policy(row, POLICY)
            rows[key] = row
    require(set(rows) == set(expected), "Saved focal R10 endpoints are incomplete")
    return rows


def artifact(batch, number, name):
    entry = batch["files"][f"human_outputs/batches/batch_{number:04d}/{name}"]
    path = Path(entry["local_path"]).resolve()
    require(path.is_relative_to(Path(batch["directory"]).resolve()) and entry["currently_published"]
            and entry["backup_status"] in ("downloaded", "verified"), "Raw batch file escaped its exact backup")
    path = _io_path(path)
    require(path.stat().st_size == entry["downloaded_bytes"] and archive.digest(path) == entry["sha256"],
            "Raw archived batch SHA256 or length changed")
    return path, dict(path=str(path), sha256=entry["sha256"], bytes=entry["downloaded_bytes"])


def first_complete(mask):
    edges = np.flatnonzero(np.diff(np.pad(mask.astype(np.int8), (1, 1))))
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        if end - start >= WINDOW + 1:
            return ONSET + int(start) + WINDOW
    return None


def contender(rolling, c, rival, tick):
    require(c in range(4) and ONSET+WINDOW <= tick < STEPS, "Invalid actual commitment")
    prefix = rolling[:, ONSET:tick+1]
    above = prefix[rival] > LIMIT
    winner = prefix.argmax(axis=0)
    unique = (prefix == prefix.max(axis=0)).sum(axis=0) == 1
    eligible = (prefix.max(axis=0) > LIMIT) & unique
    completed = [first_complete(eligible & (winner == k)) for k in range(4)]
    require(completed == [tick if k == c else None for k in range(4)], "Integer replay changed the original decision")
    first = first_complete(above)
    support = bool(above[-(WINDOW+1):].all())
    require(first is not None or not support, "Threshold-only support accounting changed")
    return dict(at_commit_threshold_dwell=support, prior_threshold_dwell=first is not None and first < tick,
                ever_above_threshold_by_commit=bool(above.any()),
                first_threshold_completion_tick=first, ever_prior_unique_above_threshold=bool((eligible[:-1] & (winner[:-1] == rival)).any()),
                at_commit_rival_hz=float(rolling[rival, tick] / 12.), at_commit_winner_hz=float(rolling[c, tick] / 12.))


def sensory_profile(hz, ticks, label, rival, stop):
    weights = np.clip(stop-ticks[:-1], 0, np.diff(ticks))
    used = weights > 0
    require(bool(used.any()), "Sensory comparison requires a nonempty causal prefix")
    means = weights @ hz / weights.sum()
    return dict(mean_rival_hz=float(means[rival]), mean_true_hz=float(means[label]),
                rival_rank=1+int((means > means[rival]).sum()), true_dominates_every_observed_bin=bool(
                    np.all(hz[used, label] > hz[used, rival])), rival_is_silent=bool((hz[used, rival] == 0.).all()))


def replay_batch(ref, number, batch, endpoints, frozen, gain, ticks):
    artifacts = {key: artifact(batch, number, name) for key, name in
                 (("metadata", "batch.json"), ("activity", "activity.npz"), ("selected", "selected_readout.npz"))}
    meta = read(artifacts["metadata"][0])
    require(all(meta[k] == v for k, v in batch["plan"].items()) and meta["native_seed"] == archive.SEED
            and meta["decision_readout_policy"] == POLICY and meta["model_sha256"] == archive.MAPPING_SHA256
            and meta["input_window_ms"] == [50., 1050.] and meta["bin_boundaries_ms"] == (ticks*DT).tolist(),
            "Archived exact batch metadata differs")
    slots = list(batch["slots"])
    with np.load(artifacts["activity"][0], allow_pickle=False) as raw:
        count, clock, evidence = (raw[k] for k in ("pool_counts", "time_ms", "input_evidence"))
        require(count.shape == (20, 4, STEPS) and count.dtype.kind in "iu" and count.min() >= 0 and count.max() <= 240
                and evidence.shape == (20, 30, 4) and evidence.dtype == np.float64
                and clock.shape == (STEPS,) and np.allclose(clock, np.arange(STEPS)*DT, atol=1e-8, rtol=0.)
                and float(raw["gain_hz"]) == gain, "Exact archived count, input or physical clock differs")
        count, evidence = count[slots], evidence[slots]
    np.testing.assert_array_equal(evidence, frozen[[batch["slots"][s]["index"] for s in slots]])
    exact = case_locked_readout.apply_policy(causal_rates(count, dt_ms=DT, pool_size=240, window_ms=50.),
                                             clock, POLICY, window_ms=1000.)
    with np.load(artifacts["selected"][0], allow_pickle=False) as saved:
        require(set(saved.files) == set(exact), "Archived selected readout differs")
        for key, data in exact.items():
            np.testing.assert_allclose(data, saved[key][slots], rtol=1e-10, atol=1e-8, equal_nan=True)
    rows = []
    for i, slot in enumerate(slots):
        item = batch["slots"][slot]
        index, repeat, label = item["index"], item["repeat"], item["label"]
        row = endpoints[index, repeat]
        c, t, o = (row[k] for k in ("choice", "tie", "timeout"))
        require(all(row[k] == exact[k][i] for k in ("choice", "tie", "timeout"))
                and row["setting"] == meta["setting"] and row["physical_native_path"]["ref"] == ref,
                "Actual focal decision differs from raw count replay")
        rival = FOCAL[label]
        hz = evidence[i] * gain
        require(np.allclose(row["input_mean_hz"], np.diff(ticks) @ hz / (ticks[-1] - ticks[0]),
                            rtol=1e-11, atol=1e-9), "Original focal sensory mean differs")
        if c < 0:
            require(row["L_s"] is None and row["gap_hz"] is None, "Abstention has a synthetic decision time")
            tick, ready, through_commit = None, None, None
        else:
            time_ms = exact["crossing_time_ms"][i]
            tick = round(time_ms / DT)
            require(abs(time_ms - tick*DT) < 1e-8 and abs(row["L_s"] - (time_ms-50.)/1000.) < 1e-9
                    and abs(row["gap_hz"] - exact["confidence_rate_gap_hz"][i]) < 1e-8,
                    "Archived unique decision time or gap differs")
            rolling = count[i, :, :tick+1].cumsum(axis=1, dtype=np.int64)
            rolling[:, WINDOW:] -= rolling[:, :-WINDOW].copy()
            ready = contender(rolling, c, rival, tick)
            through_commit = sensory_profile(hz, ticks, label, rival, tick+1)
        rows.append(dict(index=index, repeat=repeat, source_id=item["source_id"], label=label, rival=rival,
                         physical=row["physical_native_path"], choice=c, tie=t, timeout=o, decision_tick=tick,
                         readiness=ready, sensory_first_300ms=sensory_profile(hz, ticks, label, rival, ONSET+3000),
                         sensory_full_1000ms=sensory_profile(hz, ticks, label, rival, ticks[-1]),
                         sensory_through_commit=through_commit))
    return rows, [receipt for _, receipt in artifacts.values()]


def summary(paths):
    images = defaultdict(list)
    for row in paths:
        images[row["index"]].append(row)
    require(len(images) == 28 and all(len(x) == 10 for x in images.values()), "Expected 28 intact R10 sources")
    indicators = {}
    for name in ("at_commit_threshold_dwell", "prior_threshold_dwell", "ever_above_threshold_by_commit",
                 "ever_prior_unique_above_threshold"):
        indicators[name] = np.array([[None if r["readiness"] is None else r["readiness"][name] for r in image]
                                     for image in images.values()], dtype=float)
    rng = np.random.default_rng(SALT)
    boot = rng.integers(0, len(images), size=(DRAWS, len(images)))
    measures = {}
    for name, values in indicators.items():
        counts = np.nansum(values, axis=1)
        valid = np.isfinite(values).sum(axis=1)
        denominators = valid[boot].sum(axis=1)
        fractions = np.divide(counts[boot].sum(axis=1), denominators, out=np.full(DRAWS, np.nan),
                              where=denominators > 0.)
        fractions = fractions[np.isfinite(fractions)]
        measures[name] = dict(ready_paths=int(counts.sum()), defined_unique_paths=int(valid.sum()),
            images_with_support=int((counts > 0.).sum()), share_of_all_paths=float(counts.sum()/len(paths)),
            share_of_unique=float(counts.sum()/valid.sum()) if valid.sum() else None,
            source_bootstrap_unique_95=np.quantile(fractions, (.025, .975)).tolist() if len(fractions) else None)
    representative = [rows[0] for rows in images.values()]
    sensory = {}
    for key in ("sensory_first_300ms", "sensory_full_1000ms"):
        values = [row[key] for row in representative]
        sensory[key] = dict(rival_silent_images=sum(r["rival_is_silent"] for r in values),
                            true_dominates_every_bin_images=sum(r["true_dominates_every_observed_bin"] for r in values),
                            rival_ranks=dict(Counter(str(r["rival_rank"]) for r in values)),
                            median_rival_hz=float(np.median([r["mean_rival_hz"] for r in values])),
                            median_true_hz=float(np.median([r["mean_true_hz"] for r in values])))
    support_classes = Counter()
    for row in paths:
        ready = row["readiness"]
        if ready is None:
            support_classes["no_unique_commit"] += 1
        elif ready["at_commit_threshold_dwell"]:
            support_classes["sustained_at_commit"] += 1
        elif ready["prior_threshold_dwell"]:
            support_classes["sustained_earlier_only"] += 1
        elif ready["ever_above_threshold_by_commit"]:
            support_classes["above_but_no_complete_dwell"] += 1
        else:
            support_classes["never_above_threshold"] += 1
    return dict(images=len(images), paths=len(paths), ties=sum(r["tie"] for r in paths),
                timeouts=sum(r["timeout"] for r in paths), reciprocal_choices=sum(r["choice"] == r["rival"] for r in paths),
                true_class_choices=sum(r["choice"] == r["label"] for r in paths),
                readiness=measures, support_classes=dict(support_classes), sensory=sensory)


def run(registration, digest, output):
    start, wall = process_time(), perf_counter()
    output = scoped(output)
    ref = bind(registration)
    lock = read(checked(ref))
    refs, focal, frozen, gain, ticks = inputs()
    require(ref["sha256"] == digest and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_native_focal_trace_replay" and lock["inputs"] == refs
            and lock["sources"] == [bind(path) for path in SOURCES] and lock["focal_indices"] == list(focal)
            and lock["policy"] == POLICY and lock["trials"] == 560, "Exact prospective diagnostic required")
    with reserve(archive.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        batches, inventories, expected = archived_batches(refs, focal)
        endpoints = archived_endpoints(refs["endpoint"], expected, focal)
        paths, used = [], []
        for (kernel, number), batch in sorted(batches.items()):
            rows, artifacts = replay_batch(kernel, number, batch, endpoints, frozen, gain, ticks)
            paths.extend(rows)
            used.extend(artifacts)
        require(len(paths) == len({(p["index"], p["repeat"]) for p in paths}) == 560, "Incomplete physical focal replay")
        human = read(checked(refs["published_human_aggregate"]))
        require(human["focal_images"] == 56 and human["focal_human_rows"] == 1120 and not human["held_outcomes_read"],
                "Use only the existing published focal aggregates")
        result = {}
        for label, rival in FOCAL.items():
            name = f"{archive.CLASSES[label]}_to_{archive.CLASSES[rival]}"
            focal_paths = [row for row in paths if row["label"] == label]
            measure = summary(focal_paths)
            before = human["archived_protected_counts_reconciled"][name]
            require(measure["reciprocal_choices"] == before["protected_R10_reciprocal"] == 0
                    and measure["paths"] == before["protected_R10_paths"] == 280, "Archived human aggregate and W0 paths differ")
            measure["published_human_reciprocal_choices"] = before["human_reciprocal_choices"]
            measure["published_human_observations"] = 560
            result[name] = measure
    return save_new(output, dict(schema=SCHEMA, status="verified_W0_focal_native_contenders",
        registration=ref, source=bind(__file__), inventories=inventories, artifacts_rehashed=used,
        batches_replayed=len(batches), focal=result, paths=paths, original_choices_changed=False,
        raw_human_rows_opened=False, held_outcomes_read=False, new_native_paths=0, new_model_fits=0,
        process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    lock, analyze = (actions.add_parser(name) for name in ("register", "run"))
    for action in (lock, analyze):
        action.add_argument("--output", required=True, type=Path)
    analyze.add_argument("--registration", required=True, type=Path)
    analyze.add_argument("--sha256", required=True)
    args = cli.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
