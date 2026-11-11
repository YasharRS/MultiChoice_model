"""Reconstruct causal report features from a verified descriptive native candidate."""

from pathlib import Path

import numpy as np

from behavioral.research import descriptive_native_contract as contract
from tools.collect_goal38_descriptive_native import decode
from tools.collect_goal37_temporal_contrast import OUTPUT, arrays, endpoint_rows, same_arrays
from tools.fit_goal38_full_corpus_choice_reporting import FEATURES, TASKS, load_endpoints
from tools.protected_kinetic_api import read, sha
from tools.score_goal38_descriptive_native import BANK_SCHEMA, checked, require
from tools.windows_artifact_inventory import WindowsArtifactInventory


def open_candidate(bank_ref, task):
    """Require one complete collected v1 run and the exact frozen connector plan."""
    n = TASKS[task]
    bank = read(checked(bank_ref))
    require(bank["schema"] == BANK_SCHEMA and bank["task"] == task and bank["status"] == "verified"
            and bank["readout_eligible"] is True and bank["scientific_status"] == "native_paths_complete"
            and bank["native_data_paths"] == bank["paired_baseline_paths"] == n
            and bank["native_repetitions_per_image"] == 1 and bank["final_R10_confirmation"] is False
            and bank["image_indices"] == list(range(n)), "Complete verified descriptive R0 candidate required")
    preparation = read(checked(bank["preparation"]))
    manifest = read(checked(bank["jobs_manifest"]))
    terminal = read(checked(bank["terminal_state"]))
    official = read(checked(bank["official_submission"]))
    require(preparation["jobs_manifest"] == bank["jobs_manifest"] and preparation["native_plan"] == bank["plan"]
            and terminal["run_id"] == manifest["run_id"] and preparation["task"] == task
            and official["status"] == "verified" and official["jobs_manifest_sha256"] == bank["jobs_manifest"]["sha256"],
            "Collected run, plan or official source identity changed")
    job, = manifest["jobs"]
    submitted, = official["jobs"]
    entry = terminal["jobs"][job["job"]]
    plan = read(checked(bank["plan"]))
    require(job["tasks"] == [task] and job["n_choices"] == int(task[0])
            and job["native_plan"] == plan and plan["task"] == task
            and plan["decision_readout"] == job["decision_readout"] and plan["neural_seed"] == contract.SEED
            and entry["status"] == "COMPLETE" and entry["version_number"] == submitted["version"] == 1
            and entry["ref"] == submitted["ref"] == job["kernel_slug"]
            and entry["source_fingerprint"] == submitted["source_fingerprint"]
            and submitted["is_private"] is True and submitted["enable_gpu"] is True,
            "Exact native task, v1 ref, locked readout, seed and server source required")
    contract.dispatch(plan)
    candidate, = plan["candidates"]
    work = Path(bank["preparation"]["path"]).parent
    inventory = WindowsArtifactInventory(checked(bank["inventory"]), job, entry, work)
    require(inventory.value["backup_complete"] is True and not inventory.unavailable
            and len(inventory.verified) == bank["published_files_rehashed"],
            "Verified archive inventory no longer matches the native collection")
    proof = bank["source_proof"]
    code = f"wang_code/{job['bundle_sha256'][:16]}/"
    capsule = job["descriptive_evidence"]
    evidence_name = code + capsule["relative_directory"] + "/manifest.json"
    require(proof["bundle"] == preparation["source_bundle"]
            and proof["bundle"]["sha256"] == job["bundle_sha256"]
            and sha(inventory.get(code + "source_manifest.json")) == proof["manifest_sha256"]
            and sha(inventory.get(evidence_name)) == capsule["manifest_sha256"],
            "Published source or candidate evidence manifest differs from the collected job")
    evidence = inventory.json(evidence_name)
    require(evidence["task"] == task and evidence["stimulus_count"] == n
            and evidence["candidate_mapping_sha256"] == candidate["mapping_sha256"]
            and evidence["frozen_checkpoint_sha256"]
                == job["expected_checkpoint_sha256"][task] == bank["frozen_checkpoint"]["sha256"]
            and evidence["gain_multiplier"] == candidate["gain"]
            and evidence["contrast"] == candidate["contrast"]
            and evidence["input_window_ms"] == [50., 1050.]
            and evidence["raw_human_rows_included"] is False
            and evidence["human_response_targets_included"] is False,
            "Collected candidate connector or frozen SNN identity differs")
    return bank, job, plan, candidate, inventory


def feature_rows(bank_ref, task):
    """Return original ordered R0 endpoints, [image,4,class] features and uniqueness."""
    bank, job, plan, candidate, inventory = open_candidate(bank_ref, task)
    k, n = int(task[0]), TASKS[task]
    endpoints = load_endpoints(bank["candidate_endpoint"], n)
    features = np.full((n, len(FEATURES), k), np.nan, dtype=np.float64)
    seen = set()
    for batch in plan["batches"]:
        if batch["phase"] != contract.DATA:
            continue
        prefix = OUTPUT + f"batches/batch_{batch['index']:04d}/"
        meta = inventory.json(prefix + "batch.json")
        slots = [slot for slot, item in enumerate(batch["items"]) if item is not None]
        require(batch["setting"] == candidate and all(meta[key] == value for key, value in batch.items())
                and meta["valid_slots"] == slots and meta["padded_slots"] == sorted(set(range(20)) - set(slots))
                and meta["native_seed"] == contract.SEED and meta["input_window_ms"] == [50., 1050.]
                and meta["model_sha256"] == candidate["mapping_sha256"]
                and meta["evidence_case"] == candidate["evidence_case"]
                and meta["evidence_capsule_sha256"] == job["descriptive_evidence"]["manifest_sha256"]
                and meta["decision_readout_policy"] == job["decision_readout"]
                and meta["selected_readout_backend"] == "exact_case_locked_policy_v1",
                "Published slot, clock, candidate head or readout provenance differs")
        activity = "activity.npz"
        readout = "selected_readout.npz"
        for name in (activity, readout):
            inventory.bound(prefix + name, meta["artifacts"][name])
        raw = arrays(inventory.get(prefix + activity))
        rates, selected = decode(raw, k, job["decision_readout"])
        require(same_arrays(arrays(inventory.get(prefix + readout)), selected),
                "Stored readout does not replay from archived physical counts")
        for reconstructed in endpoint_rows(job, task, batch, slots, selected, contract.SEED):
            i = reconstructed["index"]
            row = endpoints[i]
            require(i not in seen and all(row[key] == value for key, value in reconstructed.items()),
                    "Collected endpoint, choice, latency, gap or physical native path differs")
            seen.add(i)
            winner = row["choice"]
            if winner < 0:
                continue
            slot = row["slot"]
            tick = int(round(selected["crossing_time_ms"][slot] / .1))
            require(500 <= tick < len(raw["time_ms"]), "Crossing time outside the native clock")
            features[i] = np.stack((
                np.arange(k) == winner,
                np.log1p(rates[slot, :, tick]),
                np.log1p(rates[slot, :, max(tick - 500, 500)]),
                np.log1p(rates[slot, :, 500:tick + 1].mean(axis=1)),
            ))
    unique = np.asarray([row["choice"] >= 0 for row in endpoints])
    require(seen == set(range(n)) and np.isfinite(features[unique]).all() and np.isnan(features[~unique]).all(),
            "Incomplete native features or features assigned to a rejection")
    return endpoints, features, unique

