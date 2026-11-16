"""Bind full-corpus archived Wang paths to their frozen inputs and physical streams."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tools import prepare_goal47_regional_rates as locked
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


WORK = locked.WORK
ARCHIVE = WORK / "kaggle_parallel_vision"
PROTOCOL = WORK / "pooled_human_fit_20261101/protocol_01.json"
PROTOCOL_SHA = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
CENSUS = WORK / "pooled_human_fit_20261112_v45/K4_full_intrinsic_rival_archive_registration_01.json"
CENSUS_SHA = "8137f92a7bbf08dad0e87714d25ade57b25c3ec9474a1afaf8e8be01c18d5b25"
W0_RUN = "20261031t201300z-current-r10-20261101t213001z"
W0_REPORT = ARCHIVE / W0_RUN / "verified_01/comparison.json"
W0_REPORT_SHA = "e08f53671b6da50d35f3cd13a8c4c7414d39027f2892463b06214bfc8999e8fe"
T11_DISPATCH = ARCHIVE / "t11-confidence-r10-20261116t094826z/preparation_index.json"
T11_DISPATCH_SHA = "a8f65b12ac308518f1c40b701c14128b12ea114fcecc9172d2a621469e79b4df"
TASKS = {"3class": ("t11", 540), "4class": ("W0", 720)}
SOURCE_FIELDS = ("source_id", "label", "noise_level")
SETTING_FIELDS = ("mapping_sha256", "evidence_case", "gain", "contrast", "window_ms")
POLICY_FIELDS = {"threshold_hz": "threshold_hz", "readout_rule": "rule",
                 "readout_margin_hz": "margin_hz", "readout_dwell_ms": "dwell_ms",
                 "readout_gate_fraction": "gate_fraction"}
TOL = 1e-9
SCHEMA = "final_wang_frozen_input_archive_audit_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_hash(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True,
                             allow_nan=False).encode("utf-8")).hexdigest()


def open_pinned(path, digest):
    ref = {"path": str(Path(path).resolve()), "sha256": digest}
    return ref, locked.read(locked.checked(ref))


def endpoint_binding(record):
    return {"path": record["endpoint_path"], "sha256": record["endpoint_sha256"]}


def read_rows(ref):
    with locked.checked(ref).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def frozen_input(task, config):
    path = locked.checked(config["manifest"])
    capsule = locked.load_capsule(path.parent, config["manifest"]["sha256"],
                                  task, config["SNN_checkpoint_sha256"])
    options = config["input_settings"]
    name = options["evidence_case"]
    case = capsule.cases[name]
    require(case["mapping_sha256"] == config["head_sha256"]
            and case["positive_scale95"] == config["static_clean_visual_TRAIN_q95"] and options["window_ms"] == 1000.,
            "Frozen head, q95 or window differs")
    gain = capsule.gain_hz(name, options["gain"])
    evidence = capsule.arrays[name]["test_noisy"]
    hz = locked.rates(evidence, gain, options["contrast"])
    rows = capsule.samples["test_noisy"]
    k, n = int(task[0]), TASKS[task][1]
    require(hz.shape == (n, 30, k) and hz.dtype == np.float64
            and Counter((r["label"], r["noise_level"]) for r in rows) ==
            Counter({(c, l): 36 for c in range(k) for l in (.68, .74, .8, .86, .92)}),
            "Expected complete original task and noise support")
    policy = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50.,
                  gate_fraction=.25 if k == 3 else 0.)
    return dict(config=config, samples=rows, hz=hz,
                mean_hz=np.average(hz, axis=1, weights=np.diff(locked.TICKS)),
                rate_sha256=sha256(hz.astype("<f8", copy=False).tobytes(order="C")).hexdigest(),
                setting=options | {"mapping_sha256": config["head_sha256"]},
                policy=policy, gain_hz=gain)


def index_jobs(ref):
    jobs = locked.read(locked.checked(ref))["jobs"]
    indexed = {job["kernel_slug"]: job for job in jobs}
    require(len(indexed) == len(jobs), "Duplicate physical notebook refs")
    return indexed


def validate_rows(ref, task, source, repetitions, jobs=None, matched=None):
    """Independently check hash, coverage, frozen schedule means, and each planned native path."""
    k, n = int(task[0]), TASKS[task][1]
    endpoints = {}
    streams = set()
    setting = None
    rates = []
    keys = []
    choices = Counter()
    for row in read_rows(ref):
        physical = row["physical_native_path"]
        i, repeat = row["index"], row["repeat"]
        slot, seed, batch = (physical[key] for key in ("slot", "seed", "batch"))
        key = i, repeat
        path = physical["ref"], physical["version"], batch, slot
        require(type(i) is int and 0 <= i < n and type(repeat) is int and repeat in repetitions
                and key not in endpoints and path not in streams and physical["version"] == 1
                and type(slot) is int and 0 <= slot < 20 and type(batch) is int and batch >= 0
                and type(seed) is int and seed > 0
                and row["native_seed"] == seed and row["batch"] == batch
                and row["slot"] == row["expected_slot"] == slot and row["task"] == task
                and row["split"] == "test_noisy", "Duplicate, incomplete or unbound physical path")
        require(all(row[field] == source["samples"][i][field] for field in SOURCE_FIELDS),
                "Archived stimulus does not match the frozen source, class and noise")
        if setting is None:
            setting = row["setting"]
        require(row["setting"] == setting and row["candidate"] == setting["id"]
                and all(setting[field] == source["setting"][field] for field in SETTING_FIELDS)
                and all(row[field] == source["policy"][policy] for field, policy in POLICY_FIELDS.items()),
                "Archived points mix settings or changed evidence/readout")
        if jobs is not None:
            job = jobs[physical["ref"]]
            plan = job["native_plan"]
            planned = plan["batches"][batch]
            item = planned["items"][slot]
            require(job["tasks"] == [task] and job["expected_version_number"] == 1
                    and job["expected_checkpoint_sha256"][task] == source["config"]["SNN_checkpoint_sha256"]
                    and job["decision_readout"] == source["policy"] and plan["batch_size"] == 20
                    and planned["index"] == batch and planned["setting"] == setting and planned["phase"] == row["phase"]
                    and seed == planned.get("native_seed", plan["neural_seed"])
                    and item and all(item[field] == row[field]
                                     for field in ("index", "split", "repeat", "expected_slot", *SOURCE_FIELDS)),
                    "Endpoint does not match the exact physical notebook plan")
        if matched is not None:
            require((seed, slot) == (matched[key]["native_seed"], matched[key]["slot"]),
                    "Comparison would use different seed or physical slot")
        choice, tie, timeout = (row[field] for field in ("choice", "tie", "timeout"))
        require(type(choice) is int and -1 <= choice < k and type(tie) is bool and type(timeout) is bool
                and int(choice >= 0) + int(tie) + int(timeout) == 1,
                "Expected actual categorical choice, tie or timeout")
        values = np.asarray([row["L_s"], row["gap_hz"]], dtype=np.float64)
        require(bool(np.isfinite(values).all()) == (choice >= 0)
                and (choice >= 0 or (row["L_s"] is None and row["gap_hz"] is None)),
                "Invalid native latency or rate gap")
        choices[str(choice) if choice >= 0 else "tie" if tie else "timeout"] += 1
        endpoints[key] = row
        streams.add(path)
        rates.append(row["input_mean_hz"])
        keys.append(i)
    require(endpoints.keys() == {(i, repeat) for i in range(n) for repeat in repetitions},
            "Missing images or requested repetitions")
    require(all(len({(endpoints[i, r]["native_seed"], endpoints[i, r]["slot"]) for r in repetitions})
                == len(repetitions) for i in range(n)), "A native random stream was reused within a stimulus")
    measured = np.asarray(rates, dtype=np.float64)
    require(measured.shape == (len(endpoints), k) and np.isfinite(measured).all()
            and np.min(measured) >= 0, "Missing/invalid sensory rates")
    error = float(np.max(np.abs(measured - source["mean_hz"][keys])))
    require(error <= TOL, "Archived means do not match the exact frozen tick-weighted input")
    return endpoints, dict(endpoints=ref, setting=setting, images=n, paths=len(endpoints),
                           repeats_per_image=len(repetitions), repeats=sorted(repetitions),
                           seed_slot_binding_sha256=canonical_hash(
                               [[i, r, row["native_seed"], row["slot"]] for (i, r), row in sorted(endpoints.items())]),
                           R0_seed_slot_binding_sha256=canonical_hash(
                               [[i, row["native_seed"], row["slot"]] for (i, r), row in sorted(endpoints.items()) if r == 0]),
                           max_endpoint_mean_error_hz=error, native_choice_counts=dict(choices))


def archive_activity_proof(path, source, refs, expected):
    """Verify every reference activity archive once and compare its input bins bitwise."""
    inventories = {}
    for ref in refs:
        inventory = locked.read(locked.checked(ref))
        require(inventory["status"] == "backed_up" and inventory["version_number"] == 1
                and inventory["backup_complete"], "Reference file inventory is not complete")
        files = {entry["name"]: entry for entry in inventory["files"]}
        require(len(files) == len(inventory["files"]), "Duplicate artifact name")
        inventories[inventory["ref"]] = ref, Path(inventory["local_directory"]).resolve(), files
    batches = {}
    for (i, repeat), row in expected.items():
        physical = row["physical_native_path"]
        key = physical["ref"], physical["batch"]
        if key not in batches:
            inv, root, files = inventories[key[0]]
            item = files[f"human_outputs/batches/batch_{key[1]:04d}/activity.npz"]
            raw_ref = {"path": item["local_path"], "sha256": item["sha256"]}
            raw_path = Path(raw_ref["path"]).resolve()
            require(raw_path.is_relative_to(root) and raw_path.is_relative_to(path.resolve())
                    and item["backup_status"] in ("downloaded", "verified"), "Activity path is unverified")
            with np.load(locked.checked(raw_ref), allow_pickle=False) as data:
                evidence = data["input_evidence"]
                require(evidence.ndim == 3 and evidence.shape[:2] == (20, 30)
                        and evidence.dtype == np.float64 and float(data["gain_hz"]) == source["gain_hz"],
                        "Archive activity evidence precision or gain changed")
                hz = evidence * float(data["gain_hz"])
            batches[key] = (inv, raw_ref, hz)
        np.testing.assert_array_equal(batches[key][2][physical["slot"]], source["hz"][i])
    return [dict(ref=ref, batch=batch, inventory=inv, activity=raw)
            for (ref, batch), (inv, raw, _) in sorted(batches.items())]


def pending_t11(source, original, dispatch_ref, verification):
    index = locked.read(locked.checked(dispatch_ref))
    registration = locked.read(locked.checked(index["registration"]))
    require(registration["schema"] == "t11_confidence_r10_registration_v1"
            and registration["original"]["original_t11_R0_endpoints"] == original[1]["endpoints"]
            and registration["exact_circuit"] == original[1]["setting"]
            and registration["locked_readout"] == source["policy"]
            and registration["each_repeat_has_all_540_images"] and not registration["raw_human_uploaded"],
            "Pending t11 study does not bind to original reference")
    slots = {i: int(row["slot"]) for (i, _), row in original[0].items()}
    planned_streams, proofs, jobs = {}, [], {}
    seed_plan = {int(r): seed for r, seed in registration["seeds"].items()}
    require(set(seed_plan) == set(range(10)) and len(set(seed_plan.values())) == 10,
            "The t11 R10 seed design reuses a physical stream")
    for ref in index["preparations"]:
        prepared = locked.read(locked.checked(ref))
        bundle = prepared["source_bundle"]
        require(prepared["registration"] == index["registration"] and not prepared["raw_human_data_uploaded"]
                and prepared["expected_version"] == 1 and prepared["new_native_image_paths"] == 1620,
                "Unexpected t11 source-shard preparation")
        new_jobs = index_jobs(prepared["jobs_manifest"])
        job, = new_jobs.values()
        jobs.update(new_jobs)
        plan = job["native_plan"]
        require(job["kernel_slug"] == prepared["expected_ref"] and job["n_choices"] == 3
                and job["decision_readout"] == source["policy"] and job["fixed_vision_and_connector"]
                and not job["human_fitting"] and job["repeat_ids"] == prepared["repeat_ids"]
                and job["bundle_sha256"] == bundle["sha256"], "Wrong t11 pending run manifest")
        with ZipFile(locked.checked(bundle)) as source_zip:
            with source_zip.open("t11_confidence_r10_inputs/evidence.npz") as stream:
                with np.load(stream, allow_pickle=False) as archive:
                    candidates = [archive[key] for key in archive.files
                                  if archive[key].shape == (82, 20, 30, 3)]
                    require(len(candidates) == 1 and candidates[0].dtype == np.float64,
                            "Missing exact planned sensory schedules")
                    raw_evidence = candidates[0]
        for batch in plan["batches"][1:]:
            for slot, row in enumerate(batch["items"]):
                i, repeat, seed = row["index"], row["repeat"], batch["native_seed"]
                require((i, repeat) not in planned_streams and 0 <= i < 540
                        and repeat in job["repeat_ids"] and seed == seed_plan[repeat]
                        and slot == row["expected_slot"] == slots[i] and batch["setting"] == registration["exact_circuit"]
                        and row["split"] == "test_noisy",
                        "Fresh t11 plan is not tied to its original item and physical slot")
                compiled = raw_evidence[batch["index"], slot] * source["gain_hz"]
                np.testing.assert_array_equal(compiled, source["hz"][i])
                planned_streams[i, repeat] = seed, slot
        deployment = locked.read(prepared["deployment"])
        observed = deployment["jobs"][job["job"]]
        require(observed["ref"] == job["kernel_slug"] and observed["version_number"] == 1, "Expected exact submitted v1")
        proofs.append(dict(preparation=ref, bundle=bundle, manifest=prepared["jobs_manifest"],
                           ref=job["kernel_slug"], version=1, repeats=prepared["repeat_ids"],
                           observed_at=now(), status=observed["status"],
                           published_backups_complete=bool(observed.get("backup_complete"))))
    require(planned_streams.keys() == {(i, r) for i in range(540) for r in range(1, 10)},
            "Pending shard plan does not cover every image/repeat")
    result = dict(dispatch_index=dispatch_ref, registration=index["registration"], shards=proofs,
                  planned_streams_sha256=canonical_hash([[i, r, seed, slot]
                      for (i, r), (seed, slot) in sorted(planned_streams.items())]),
                  planned_image_repeats=len(planned_streams), verified_reuse=False, verified_paths=0,
                  disposition="Wait for complete, independently verified R10 artifact before reuse")
    if verification is not None:
        proof_ref = locked.bind(verification)
        proof = locked.read(locked.checked(proof_ref))
        require(proof["schema"] == "verified_exact_t11_full_confidence_R10_v1" and proof["status"] == "verified"
                and proof["dispatch_index"] == dispatch_ref and proof["registration"] == result["registration"]
                and proof["native_paths"] == 5400 and proof["identical_frozen_input_schedules"],
                "Incomplete or unrelated t11 R10 verification")
        rows, summary = validate_rows(proof["endpoints"], "3class", source, set(range(10)))
        for key, row in rows.items():
            i, repeat = key
            if repeat == 0:
                require(row == original[0][key], "Original archived t11 R0 endpoint changed")
            else:
                require((row["native_seed"], row["slot"]) == planned_streams[key],
                        "Collected t11 R10 stream does not match the registered repeat")
                physical = row["physical_native_path"]
                batch = jobs[physical["ref"]]["native_plan"]["batches"][physical["batch"]]
                item = batch["items"][physical["slot"]]
                require(item["index"] == i and item["repeat"] == repeat and batch["native_seed"] == row["native_seed"],
                        "Collected t11 R10 endpoint has foreign batch or slot")
        result.update(verified_reuse=True, verification=proof_ref, endpoint_bank=summary, verified_paths=5400,
                      disposition="Complete exact native R10 bank may be used as the t11 reference")
    return result


def run(output, t11_verification=None):
    output = output.resolve()
    require(output.is_relative_to(WORK.resolve()) and not output.exists(), "Use a new file under work")
    cohort_ref, cohort = open_pinned(PROTOCOL, PROTOCOL_SHA)
    require(all(cohort["tasks"][task]["subjects"] == 20 and cohort["tasks"][task]["human_rows"] == n * 20
                for task, (_, n) in TASKS.items()), "Original 25,200-trial cohort differs")
    census_ref, census = open_pinned(CENSUS, CENSUS_SHA)
    frozen_ref, spec = open_pinned(locked.FROZEN, locked.FROZEN_SHA256)
    endpoints_ref, endpoints = open_pinned(locked.ENDPOINTS, locked.ENDPOINTS_SHA256)
    banks = [(ref, locked.read(locked.checked(ref))) for ref in census["banks"]]
    require(len(banks) == 5 and all(bank["schema"] == "verified_six_intrinsic_full_noisy_R1_v30"
                                   and bank["status"] == "verified" for _, bank in banks),
            "Original verified intrinsic universe differs")
    t11_bank_ref, t11_bank = next((ref, bank) for ref, bank in banks
                                if any(row["job"] == "wang-g33ax-3c-t11" for row in bank["candidates"]))
    t11_setting, = [row for row in t11_bank["candidates"] if row["job"] == "wang-g33ax-3c-t11"]
    t11_inventory, = [row["inventory"] for row in t11_bank["jobs"] if row["job"] == t11_setting["job"]]
    w0_bank_ref, w0_bank = open_pinned(W0_REPORT, W0_REPORT_SHA)
    require(w0_bank["status"] == "verified", "Original W0 R10 is unverified")
    w0_setting, = [job for job in w0_bank["jobs"] if job["task"] == "4class"]
    w0_jobs = locked.ROOT.parent / "Multichoice_model/dist/kaggle_parallel_vision" / W0_RUN / "jobs_manifest.json"
    w0_manifest, _ = open_pinned(w0_jobs, w0_bank["jobs_manifest_sha256"])
    w0_inventories = []
    for job in index_jobs(w0_manifest).values():
        if job["tasks"] == ["4class"]:
            shard, = [row for row in w0_bank["shards"] if row["ref"] == job["kernel_slug"]]
            require(shard["status"] == "verified" and shard["version"] == 1, "Unverified W0 shard")
            w0_inventories.append({"path": str(ARCHIVE / W0_RUN / "artifact_inventory" / (job["job"] + ".json")),
                                   "sha256": shard["inventory_sha256"]})
    by_task = {task: frozen_input(task, spec["tasks"][task]) for task in TASKS}
    baselines = {}
    summaries = {}
    for task, record, bank_ref, jobs_ref, repetitions, inventories in (
            ("3class", t11_setting, t11_bank_ref, t11_bank["jobs_manifest"], {0}, [t11_inventory]),
            ("4class", w0_setting, w0_bank_ref, w0_manifest, set(range(10)), w0_inventories)):
        ref = endpoint_binding(record)
        require(ref == endpoints["tasks"][task]["endpoints"], "Protected endpoint source changed")
        source = by_task[task]
        rows, summary = validate_rows(ref, task, source, repetitions, jobs=index_jobs(jobs_ref))
        raw_proof = archive_activity_proof(Path(bank_ref["path"]).parent.parent, source, inventories, rows)
        baselines[task] = rows, summary
        summaries[task] = summary | dict(identity=TASKS[task][0], archive=bank_ref, jobs_manifest=jobs_ref,
            actual_reference_activity=raw_proof, frozen_capsule=source["config"]["manifest"],
            float64_rate_tensor_sha256=source["rate_sha256"], rate_tick_edges=locked.TICKS.tolist(),
            physical_gain_hz=source["gain_hz"], policy=source["policy"],
            checkpoint_sha256=source["config"]["SNN_checkpoint_sha256"],
            checkpoint_activation_bound_by_capsule=True, rate_unit="Poisson command rate Hz",
            fold0_human_supervised_evidence=(task == "3class"))
    candidates = []
    for ref, bank in banks:
        jobs = index_jobs(bank["jobs_manifest"])
        done = locked.read(locked.checked(bank["terminal_state"]))
        verified = {entry["job"]: entry for entry in bank["jobs"]}
        for row in bank["candidates"]:
            task, name = row["task"], row["job"]
            source = by_task[task]
            inventory_ref = verified[name]["inventory"]
            inv = locked.read(locked.checked(inventory_ref))
            job = jobs[inv["ref"]]
            saved = done["jobs"][name]
            require(verified[name]["status"] == "verified" and verified[name]["parallel"]["status"] == "verified"
                    and inv["backup_complete"] and inv["version_number"] == 1 and inv["status"] == "backed_up"
                    and job["job"] == name and saved["ref"] == inv["ref"] and saved["status"] == "COMPLETE"
                    and saved["version_number"] == 1 and row["context"] == "source_0",
                    "Unverified candidate native bank")
            reasons = []
            setting = row["candidate"]
            if (not row["full_presented_stimulus_coverage"] or row["native_repeats_per_image"] != 1
                    or row["native_paths"] != TASKS[task][1]):
                reasons.append("incomplete full-corpus R1 coverage")
            if (row["connector_weights_changed"] or row["sensory_event_precision_changed"] or
                    any(setting[field] != source["setting"][field] for field in SETTING_FIELDS)):
                reasons.append("different physical input or frozen head")
            if not row["readout_eligible"]:
                reasons.append("original nominal background/preferred controls failed")
            if setting == baselines[task][1]["setting"]:
                reasons.append("protected reference already included")
            summary = dict(endpoints=endpoint_binding(row), setting=setting)
            if not any("coverage" in reason or "physical input" in reason for reason in reasons):
                _, summary = validate_rows(summary["endpoints"], task, source, {0}, jobs=jobs, matched=baselines[task][0])
            candidates.append(dict(task=task, job=name, archive=ref, inventory=inventory_ref, **summary,
                                   endpoint_verified=("paths" in summary),
                                   selection_eligible_full_corpus_R1=not reasons, exclusions=reasons))
    require(len(candidates) == 30, "Original published intrinsic candidate census differs")
    dispatch_ref, _ = open_pinned(T11_DISPATCH, T11_DISPATCH_SHA)
    t11 = pending_t11(by_task["3class"], baselines["3class"], dispatch_ref, t11_verification)
    return save_new(output, dict(schema=SCHEMA, status="verified_archive_eligibility", source=locked.bind(__file__),
        cohort_protocol=cohort_ref, reviewed_intrinsic_census=census_ref, frozen_inputs=frozen_ref,
        original_endpoint_registration=endpoints_ref, references=summaries, candidates=candidates, t11_R10=t11,
        eligible_nonreference_candidates={task: sum(item["task"] == task and item["selection_eligible_full_corpus_R1"]
                                                     for item in candidates) for task in TASKS},
        excluded_families=dict(wrong_legacy_3class_R10="different connector and native circuit",
                               goal38_prototypes="changed connector or descriptive choice reporting",
                               focal_guards_or_TR_only="incomplete image support",
                               nominal_and_anchor_paths="not independent measured stimulus responses"),
        note="Archive eligibility establishes native physical provenance only. Historical proposals used the same cohort. "
             "Rescore historical candidates versus paired R0 from both references, never mix R1 and R10 selection metrics.",
        raw_human_rows_read=False, new_fits=0, new_native_paths=0, new_remote_submissions=0, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--t11-verification", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.t11_verification)))
