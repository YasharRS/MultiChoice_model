"""Score all three paired Goal37 temporal shards on original source_0 TRAIN.

The identity arm must reproduce archived native choices before any human
outcome is parsed. Shards are disjoint data support, never competing models.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from behavioral.pilot.common import fingerprint
from behavioral.research.goal32_native_objective import (
    bind, bound, calibrate_and_verify, choice_gate, own_rows, read, sha,
)
from behavioral.research.population_gain_fit import GUARDS
from behavioral.research.temporal_contrast import SCHEMA as INPUT_SCHEMA
from tools.kaggle_parallel_vision import prepare_job, safe_message, write_json
from tools.score_column_joint_owntrain import matrix_result, stream_rows, archived_eligibility

BANK_SCHEMA = "verified_goal37_temporal_contrast_ownTRAIN_R1_v1"
SCHEMA = "goal37_temporal_TRAIN_choice_result_v1"
TASK = "3class"
REPLAY_FIELDS = ("choice", "tie", "timeout", "L_s", "gap_hz")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(spec):
    require(bind(spec["path"]) == spec, "Bound source or artifact changed")
    return Path(spec["path"]).resolve()


def load_inputs(registration, bank_path):
    reg, bank = read(registration), read(bank_path)
    require(reg["schema"] == "goal37_temporal_contrast_registration_v1" and reg["task"] == TASK
            and reg["context"] == "source_0" and reg["early_elapsed_ms"] == 300.0
            and reg["early_multipliers"] == [1.0, 0.5] and reg["new_native_paths_expected"] == 300
            and reg["held_outcomes_read"] is reg["raw_human_uploads"] is False,
            "Exact prospective Goal37 temporal registration required")
    checked(reg["goal"])
    for source in reg["source_bindings"]:
        checked(source)
    original = bound(reg["original_choice_screen"])
    require(original["schema"] == "goal36_column_joint_ownTRAIN_screen_v1" and original["context"] == "source_0"
            and original["protocol"] == reg["protocol"] and original["choice_guards"] == list(GUARDS),
            "Original unchanged ownTRAIN objective and guards required")
    for relative, digest in original["source_sha256"].items():
        require(sha(ROOT / relative) == digest, "Original scoring implementation changed")
    parity = bound(original["parity_proof"])
    require(parity["human_data_files_read"] is False and parity["new_native_paths"] == 0,
            "Original outcome-free control provenance required")
    control, = [row for row in parity["controls"] if row["role"] == "K3 neutral center"]
    protocol = bound(reg["protocol"])
    parent_jobs = bound(reg["parent_jobs"])
    parent, = [job for job in parent_jobs["jobs"] if job["tasks"] == [TASK]]
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified"
            and bank["protocol"] == reg["protocol"] and bank["held_human_outcomes_read"] is False
            and bank["native_data_paths"] == 300,
            "A complete independently verified actual native temporal bank is required")
    collector = next(s for s in reg["source_bindings"] if Path(s["path"]).name == "collect_goal37_temporal_contrast.py")
    require(bank["collector"] == collector, "Independent collector source differs")
    checked(bank["collector"])
    manifest, terminal, design, server = [bound(bank[key]) for key in
                                         ("jobs_manifest", "terminal_state", "design", "official_submission")]
    jobs = manifest["jobs"]
    names = {j["job"] for j in jobs}
    require(len(jobs) == len(names) == 3 and names == set(terminal["jobs"]) == set(design["jobs"])
            and manifest["run_id"] == terminal["run_id"] == design["run_id"]
            and manifest["run_id"].startswith("goal37-temporal-contrast-")
            and manifest["native_measurement_design"] == bank["design"]
            and design["schema"] == "goal37_temporal_native_design_v1"
            and design["registration"] == bind(registration) and design["parent_jobs"] == reg["parent_jobs"]
            and design["protocol"] == reg["protocol"] and design["early_elapsed_ms"] == 300.0
            and design["raw_human_uploads"] is design["changed_neural_graph"] is False,
            "Exact three-shard run, epoch and prospective design required")
    selection = design["original_selection"]
    fold = protocol["tasks"][TASK]["folds"]["source"][0]
    require(selection == parent["column_joint_spec"]["pilot_selection"]
            and len(selection["rows"]) == len(selection["image_indices"]) == 150
            and selection["TRAIN_signature"] == fold["train_signature"]
            and fingerprint(selection["rows"]) == selection["table_sha256"]
            and selection["image_indices"] == [r["index"] for r in selection["rows"]]
            and len(set(selection["image_indices"])) == 150
            and set(selection["selected_source_ids"]).issubset(fold["train_ids"]),
            "Original complete 150-image TRAIN support differs")
    old_jobs = bound(parity["joint_jobs_manifest"])["jobs"]
    require(all(j["column_joint_spec"]["pilot_selection"] == selection for j in old_jobs if j["tasks"] == [TASK]),
            "Archived matched control has another pilot support")
    require(server["status"] == "verified" and server["jobs_manifest_sha256"] == bank["jobs_manifest"]["sha256"],
            "Official exact submission proof differs")
    official = {r["ref"]: r for r in server["jobs"]}
    reviewed = {r["job"]: r for r in bank["jobs"]}
    require(len(official) == len(server["jobs"]) == 3 and set(official) == {j["kernel_slug"] for j in jobs}
            and len(reviewed) == len(bank["jobs"]) == 3 and set(reviewed) == names,
            "Every exact shard needs independent provenance")
    bundle_hashes, frozen_parents = set(), []
    for job in jobs:
        name, account = job["job"], job["account"]
        shard = reg["accounts"].index(account)
        selection_part = job["temporal_contrast_spec"]["pilot_selection"]
        wanted = [r for r in selection["rows"] if r["inner_source_block"] in reg["source_shards"][shard]]
        saved, proof = terminal["jobs"][name], official[job["kernel_slug"]]
        require(selection_part["rows"] == wanted and selection_part["image_indices"] == [r["index"] for r in wanted]
                and selection_part["table_sha256"] == fingerprint(wanted)
                and job["goal37_registration"] == bind(registration) and job["tasks"] == [TASK]
                and job["run_id"] == manifest["run_id"] and job["native_seed"] == 2026110201
                and job["new_native_image_paths"] == 2 * len(wanted)
                and job["connector_weights_changed"] is job["recurrent_fitting"] is job["snn_training"] is False
                and job["raw_human_records_included"] is job["human_data_uploaded"] is False
                and design["jobs"][name] == dict(spec=job["temporal_contrast_spec"], point_requests=job["temporal_contrast_requests"])
                and saved["ref"] == proof["ref"] == job["kernel_slug"]
                and saved["version_number"] == proof["version"] == 1 and saved["status"] == "COMPLETE"
                and proof["is_private"] is proof["enable_gpu"] is True
                and saved["source_fingerprint"] == proof["source_fingerprint"] == prepare_job(job)[2],
                "Shard support, original physical contract or exact submission changed")
        require(sha(job["bundle_path"]) == job["bundle_sha256"] == job["bundle_input"]["sha256"],
                "Native source archive changed")
        bundle_hashes.add(job["bundle_sha256"])
        require(sha(job["evidence_origin_manifest"]) == job["evidence_origin_manifest_sha256"]
                == job["evidence_capsule"]["manifest_sha256"], "Frozen evidence source changed")
        frozen_parents.append(read(job["evidence_origin_manifest"])["parent"])
        inv = bound(reviewed[name]["inventory"])
        require(reviewed[name]["status"] == "verified" and inv["backup_complete"] is True
                and inv["ref"] == job["kernel_slug"] and inv["version_number"] == 1
                and inv["session_status"] == "COMPLETE" and not inv.get("listing_stale"),
                "Every published terminal shard must be preserved")
    require({j["account"] for j in jobs} == set(reg["accounts"]) and len(bundle_hashes) == 1
            and all(p == frozen_parents[0] for p in frozen_parents)
            and frozen_parents[0]["mapping_sha256"] == control["parent_mapping_sha256"]
            and frozen_parents[0]["circuit"] == control["physical_circuit"]
            and frozen_parents[0]["contrast"] == control["effective_contrast"] == .25,
            "All shards must use the same frozen K3 connector and Wang epoch")
    return reg, bank, jobs, selection, fold, protocol, original, control, frozen_parents[0]


def merge_shards(bank, jobs, selection, bank_root, policy, parent):
    samples = {r["index"]: r for r in selection["rows"]}
    expected, grouped = {}, {1.0: [], .5: []}
    identities = {1.0: set(), .5: set()}
    for job in jobs:
        subset = {r["index"]: r for r in job["temporal_contrast_spec"]["pilot_selection"]["rows"]}
        requests = job["temporal_contrast_requests"]
        require(len(requests) == 2 and {r["parameters"]["early_multiplier"] for r in requests} == {1., .5},
                "Every shard requires the same two registered arms")
        for request in requests:
            key = request["evaluation_key"]
            require(key not in expected and request["parameters"] in ({"early_multiplier": 1.}, {"early_multiplier": .5}),
                    "Duplicate or changed shard request")
            require(key == fingerprint(dict(schema=INPUT_SCHEMA, task=TASK, context="source_0",
                    parameters=request["parameters"], support=job["temporal_contrast_spec"]["pilot_selection"]["table_sha256"])),
                    "Registered shard evaluation fingerprint differs")
            expected[key] = (job, request, subset)
    seen = set()
    for entry in bank["candidates"]:
        key = entry["evaluation_key"]
        require(key in expected and key not in seen, "Duplicate or foreign temporal native entry")
        seen.add(key)
        job, request, subset = expected[key]
        multiplier = request["parameters"]["early_multiplier"]
        require(entry["job"] == job["job"] and entry["task"] == TASK and entry["context"] == "source_0"
                and entry["parameters"] == request["parameters"] and entry["candidate"] == "tc-" + key[:14]
                and entry["image_indices"] == list(subset) and entry["native_paths"] == len(subset)
                and entry["native_repeats_per_image"] == 1 and type(entry["readout_eligible"]) is bool
                and entry["full_presented_stimulus_coverage"] is entry["final_R10_confirmation"] is False
                and Path(entry["endpoint_path"]).resolve().is_relative_to(bank_root.resolve()),
                "Native entry cannot borrow another arm or shard")
        identity = fingerprint(dict(parent=parent, early_multiplier=multiplier))
        require(request["model_identity"] == identity, "Shard learned/model identity differs")
        rows, streams = stream_rows(dict(path=entry["endpoint_path"], sha256=entry["endpoint_sha256"]),
                                    TASK, subset, policy, subset=False)
        grouped[multiplier].append(dict(entry=entry, rows=rows, streams=streams))
        identities[multiplier].add(identity)
    require(seen == set(expected), "Incomplete temporal native candidate coverage")
    merged = {}
    for multiplier, parts in grouped.items():
        rows, streams = [], {}
        require(len(parts) == len(jobs) == 3 and len(identities[multiplier]) == 1, "All three shards must contribute each fixed model")
        for part in parts:
            require(not set(streams).intersection(part["streams"]), "Temporal source shards overlap")
            rows.extend(part["rows"])
            streams.update(part["streams"])
        require(set(streams) == set(samples) and len(rows) == len(samples), "Every arm requires the entire original TRAIN support")
        merged[multiplier] = dict(rows=sorted(rows, key=lambda r: r["index"]), streams=streams,
                                 model_identity=next(iter(identities[multiplier])),
                                 readout_eligible=all(p["entry"]["readout_eligible"] for p in parts),
                                 shard_evaluations=[p["entry"]["evaluation_key"] for p in parts])
    require(merged[1.]["streams"] == merged[.5]["streams"], "Both arms must pair all physical slots and random streams")
    return merged


def replay_identity(actual, archived, streams, old_streams):
    if streams != old_streams:
        return dict(passed=False, stream_alignment_passed=False, compared_images=0,
                    exact_fields=list(REPLAY_FIELDS), mismatches=[],
                    reason="Different archived physical image/slot/seed support")
    old = {r["index"]: r for r in archived}
    mismatch = []
    for row in actual:
        fields = [key for key in REPLAY_FIELDS if row[key] != old[row["index"]][key]]
        if fields:
            mismatch.append(dict(index=row["index"], fields=fields))
    return dict(passed=not mismatch, stream_alignment_passed=True, compared_images=len(actual),
                exact_fields=list(REPLAY_FIELDS), mismatches=mismatch)


def calibrate(result, train, merged, fold, original, output):
    report = dict(schema="goal37_temporal_TRAIN_observers_v1", choice_result=bind(output / "choice_result.json"),
                  status="no_choice_qualified_candidate", held_human_outcomes_read=False,
                  human_fit_accepted=False, goal_complete=False, candidates=[])
    if result["status"] != "verified_TRAIN_choice_screen":
        report["status"] = "technical_baseline_rejected_no_fit"
    elif result["candidate"]["eligible_for_matched_observer_fit"]:
        controls = bound(original["original_observer_contract"])
        try:
            ref = calibrate_and_verify(train, merged[1.]["rows"], TASK, fold, output / "observers/reference", controls)
            report["reference"] = ref
        except (ValueError, RuntimeError, OSError, AssertionError) as exc:
            report.update(status="invalid_reference_fit", reason=safe_message(exc))
        else:
            try:
                fit = calibrate_and_verify(train, merged[.5]["rows"], TASK, fold, output / "observers/early_half", controls)
                total = fit["objective"]["total"]
                report.update(status="TRAIN_calibrations_reviewed", candidates=[dict(status="valid", objective=fit,
                              J_reg=total, improvement_over_reference=ref["objective"]["total"] - total,
                              actual_native_objective=True, held_human_outcomes_read=False)])
            except (ValueError, RuntimeError, OSError, AssertionError) as exc:
                report.update(status="invalid_candidate_fit", candidates=[dict(status="invalid_objective", reason=safe_message(exc),
                              actual_native_objective=True, held_human_outcomes_read=False)])
    write_json(output / "observer_result.json", report)
    return report


def score(registration, bank_path, output, *, with_calibration=False):
    registration, bank_path, output = map(lambda p: Path(p).resolve(), (registration, bank_path, output))
    require(not output.exists(), "Preserve each independent temporal score")
    reg, bank, jobs, selection, fold, protocol, original, control, parent = load_inputs(registration, bank_path)
    merged = merge_shards(bank, jobs, selection, bank_path.parent, control["locked_readout"], parent)
    samples = {r["index"]: r for r in selection["rows"]}
    old, old_streams = stream_rows(control["archived_endpoint"], TASK, samples, control["locked_readout"], subset=True)
    replay = replay_identity(merged[1.]["rows"], old, merged[1.]["streams"], old_streams)
    output.mkdir(parents=True, exist_ok=False)
    for multiplier, part in merged.items():
        path = output / ("baseline_endpoints.jsonl" if multiplier == 1. else "early_half_endpoints.jsonl")
        with path.open("x", encoding="utf-8") as stream:
            for row in part["rows"]:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        part["endpoint"] = bind(path)
    result = dict(schema=SCHEMA, registration=bind(registration), native_bank=bind(bank_path), source=bind(__file__),
                  context="source_0", task=TASK, images=150, native_repeats=1, native_data_paths=300,
                  merged_endpoints={str(m): p["endpoint"] for m, p in merged.items()},
                  source_shards_combined=True, shard_selection_performed=False, baseline_replay=replay,
                  held_human_outcomes_read=False, human_fit_accepted=False, goal_complete=False,
                  created_at=datetime.now(timezone.utc).isoformat(), human_rows_parsed=0)
    train = []
    if not replay["passed"] or not merged[1.]["readout_eligible"] or not archived_eligibility(control):
        result.update(status="technical_baseline_replay_rejected", reason="Archived exact baseline replay or controls failed")
    else:
        trials = protocol["dataset"]
        require(sha(trials["trials_path"]) == trials["trials_sha256"], "Original human table changed")
        sources = set(selection["selected_source_ids"])
        train = [r for r in own_rows(trials["trials_path"], TASK, fold) if r["source_id"] in sources]
        require(len(train) == 3000, "All20 original people and150 original TRAIN stimuli required")
        target, ref_native, reference, component = matrix_result(train, merged[1.]["rows"], 3, fold)
        _, native, metrics, candidate_component = matrix_result(train, merged[.5]["rows"], 3, fold)
        gate = choice_gate(metrics, reference, merged[.5]["readout_eligible"])
        reduction = component - candidate_component
        result.update(status="verified_TRAIN_choice_screen", human_rows_parsed=len(train),
                      groups=[list(g) for g in target.groups], human_response_matrix=target.matrix.tolist(),
                      reference=dict(model_identity=merged[1.]["model_identity"], metrics=reference, choice_component=component,
                                     response_matrix=ref_native.matrix.tolist()),
                      candidate=dict(model_identity=merged[.5]["model_identity"], parameters={"early_multiplier": .5}, metrics=metrics,
                                     original_choice_gate=gate, constraint_deltas={n: metrics[n] - reference[n] for n in GUARDS},
                                     choice_component=candidate_component, choice_component_reduction=reduction,
                                     eligible_for_matched_observer_fit=bool(gate["eligible"] and reduction > 1e-12),
                                     response_matrix=native.matrix.tolist()))
    write_json(output / "choice_result.json", result)
    if with_calibration:
        calibrate(result, train, merged, fold, original, output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "bank", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    result = score(args.registration, args.bank, args.output, with_calibration=args.calibrate)
    print(json.dumps(dict(status=result["status"], images=result["images"], held_human_outcomes_read=False)))
    raise SystemExit(0 if result["status"] == "verified_TRAIN_choice_screen" else 2)
