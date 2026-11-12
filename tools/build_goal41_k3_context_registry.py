"""Freeze K3 fold ownership and reusable native coverage without human held scoring."""

from argparse import ArgumentParser
import hashlib
import json
from math import isclose
from pathlib import Path

from tools.kaggle_parallel_vision import now, state_lock, write_json


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
POOLED = WORK / "pooled_human_fit_20261101"
GOAL_WORK = WORK / "pooled_human_fit_20261112_v41"
KAGGLE = WORK / "kaggle_parallel_vision"
REFERENCE = KAGGLE / "20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json"
BRIDGE = KAGGLE / "20261031t201300z-human-bridge-20261102t094400z/verified_01/comparison.json"
CONTRAST = KAGGLE / "20261031t201300z-human-head-contrast-20261102t125721z/verified_01/comparison.json"
T11_RUN = KAGGLE / "goal33-Ax-native-20261104t233000z"
T11 = T11_RUN / "verified_native_01/comparison.json"
T11_OBJECTIVE = T11_RUN / "Ax_ownTRAIN_objectives/3class/wang-g33ax-3c-t11/result.json"
CAPSULE = POOLED / "human_bridge_native_inputs_01/human_evidence/manifest.json"
HEAD_REVIEW = POOLED / "human_spike_likelihood_TRAIN_review_01/3class_TRAIN_verification.json"
OBSERVER_DIR = POOLED / "human_bridge_native_observers_01"
OBSERVER_REVIEW = POOLED / "human_bridge_native_observers_TRAIN_review_01/TRAIN_verification.json"
CONTRAST_REVIEW = POOLED / "human_head_contrast_observers_TRAIN_review_01/TRAIN_verification.json"
NOIMAGE = GOAL_WORK / "original_fold_noimage_bank_01/bank.json"
QUALIFIED = {"source_0", "source_2", "source_3", "subject_4"}
CONTEXTS = {f"{group}_{fold}" for group in ("source", "subject") for fold in range(5)}
STREAM_FIELDS = ("source_id", "noise_level", "label", "native_seed", "slot")
VISUAL_MAPPING = "5ffa78db6547a7ff901ca5dfc5dcf4091ecf6da2a2b2f945a61b69ef8ea50d67"
PINNED = {
    REFERENCE: "e08f53671b6da50d35f3cd13a8c4c7414d39027f2892463b06214bfc8999e8fe",
    BRIDGE: "d9e77bf05b002a89f0222bf5cb5f73c2d40cca6a75e8a4556ba4a2b80a64206e",
    CONTRAST: "2aa47626afc6e514ae5df247c72dc8dee44e9190efaae6bfd1e2078b09c1503a",
    T11: "94dfe82fb4ebbcc9691297d277b45702378c4a3e40bce173dab2c46eb7ed990a",
    T11_OBJECTIVE: "9f1f0f51ffe4d8e0a0d195acd11fbba4de1e468d11d4cedf3b2656a6d9eaf7d9",
    CAPSULE: "50bf42404a4360b46df9ba3a5871a3aab0932037122c24fe8ea863807093f9d1",
    HEAD_REVIEW: "4f310c89c457ae80fef5ad5052a7c96a7a9f20ae2580e842d52cb1c506c67a87",
    OBSERVER_REVIEW: "ef469d438befbb2e9db4a8d15c24a523d1d80e0b0c6e13228080d979d7e6f7b7",
    CONTRAST_REVIEW: "83ee77365de430b2b03e0105711094a5fe6a25bac21baa5be81e5c297d0002d6",
    NOIMAGE: "1eba20847cc77a46c8380c2df12fbd29c09b6f580df004352395b74660f86bf5",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bind(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def checked(reference):
    path = Path(reference["path"])
    require(bind(path) == reference, f"Changed fold registry input: {path.name}")
    return path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def endpoint(entry):
    value = dict(path=entry["endpoint_path"], sha256=entry["endpoint_sha256"])
    checked(value)
    return value


def streams(reference, repeats):
    """Inspect native stimulus/stream identities only. No human files are loaded."""
    path = checked(reference)
    by_repeat = {repeat: {} for repeat in range(repeats)}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            index, repeat = row["index"], row["repeat"]
            require(row["task"] == "3class" and row["split"] == "test_noisy"
                    and repeat in by_repeat and index not in by_repeat[repeat],
                    "Mismatched native task, repeat or index")
            by_repeat[repeat][index] = tuple(row[field] for field in STREAM_FIELDS)
    require(all(set(images) == set(range(540)) for images in by_repeat.values()), "Incomplete native stimulus coverage")
    for index in range(540):
        items = [images[index] for images in by_repeat.values()]
        require(len({item[:3] for item in items}) == 1 and len({item[3:] for item in items}) == repeats,
                "Changed native image or nonindependent repeated stream")
    return by_repeat[0]


def observer(reference, signature, train_rows, native_paths):
    result = read(checked(reference))
    require(result["status"] == "TRAIN_calibrations_locked" and result["training_signature"] == signature
            and result["training_rows"] == train_rows and result["native_paths"] == native_paths
            and not result["held_evaluation_performed"], "Observer is not matched to the original ownTRAIN partition")
    return result


def noimage_matches(reference, frozen):
    for row in frozen["noise_map"]:
        legacy = reference["noimage_TRAIN_mapping"][str(row["noise"])]
        require(len(row["response"]) == len(legacy["choice"]), "No-image choice width differs")
        require(all(isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(row["response"], legacy["choice"], strict=True))
                and all(isclose(value, legacy[name], rel_tol=1e-12, abs_tol=1e-10) for name, value in row["means"].items()),
                "Frozen no-image map disagrees with independently reviewed matched observer")


def matched_native(entry, reference_streams):
    candidate = endpoint(entry)
    require(entry["readout_eligible"] and entry["native_paths"] == 540 and entry["native_repeats_per_image"] == 1
            and streams(candidate, 1) == reference_streams, "Full paired native R1 required")
    return dict(endpoint=candidate, circuit_identity=entry["candidate"], repeats=1, all_noisy_stimuli=540)


def build():
    inputs = {path: bind(checked(dict(path=str(path), sha256=digest))) for path, digest in PINNED.items()}
    goal = bind(ROOT / "research/HUMAN_FIT_GOAL_20261112_v41.json")
    protocol_ref = read(goal["path"])["original_protocol"]
    protocol = read(checked(protocol_ref))["tasks"]["3class"]
    require(protocol["human_rows"] == 10800 and protocol["subjects"] == 20 and protocol["sources"] == 108,
            "Original K3 cohort required")
    visual_bank, bridge_bank, contrast_bank = (read(path) for path in (REFERENCE, BRIDGE, CONTRAST))
    require(all(bank["status"] == "verified" for bank in (visual_bank, bridge_bank, contrast_bank)), "Unverified native bank")
    visual, = (row for row in visual_bank["jobs"] if row["task"] == "3class")
    visual_r10 = endpoint(visual)
    visual_streams = streams(visual_r10, 10)
    visual_shards = [dict(ref=row["ref"], version=row["version"]) for row in visual_bank["shards"] if row["task"] == "3class"]
    require(visual["readout_eligible"] and visual["locked_candidate"]["mapping_sha256"] == VISUAL_MAPPING
            and visual["full_repeated_coverage"]["native_data_paths"] == 5400 and len(visual_shards) == 2
            and {row["ref"] for row in visual_shards} == set(visual["shard_refs"])
            and all(row["version"] == 1 for row in visual_shards), "Expected protected visual-only bank")
    bridge_job, = bridge_bank["jobs"]
    require(bridge_job["version"] == 1 and bridge_job["status"] == "verified", "Expected exact K3 human bridge version")
    contrast_jobs = [dict(ref=row["ref"], version=row["version"]) for row in contrast_bank["jobs"] if row["status"] == "verified"]
    require(len(contrast_jobs) == 3 and all(row["version"] == 1 for row in contrast_jobs), "Expected exact contrast bank versions")
    capsule = read(CAPSULE)
    heads = {row["name"]: row for row in read(HEAD_REVIEW)["contexts"]}
    bridge = {row["context"]: row for row in bridge_bank["candidates"]}
    contrast = {(row["context"], row["contrast_fraction"]): row for row in contrast_bank["candidates"]}
    review = read(OBSERVER_REVIEW)
    plan = read(checked(review["plan"]))
    require(plan["native_bank"] == inputs[BRIDGE] and plan["held_evaluation_performed"] is False
            and review["status"] == "verified" and not review["invalid"] and len(review["checked"]) == 28
            and set(review["exact_reference_fallbacks"]) == CONTEXTS - QUALIFIED, "Expected original matched ownTRAIN observers")
    reviewed = {(row["context"], row["arm"], row["kind"]): row["TRAIN_result"] for row in review["checked"]
                if row["no_held_outcomes_used"]}
    selector = read(CONTRAST_REVIEW)
    selections = {row["context"]: row for row in selector["selection"]}
    require(selector["status"] == "verified" and selector["baseline_TRAIN_review"] == inputs[OBSERVER_REVIEW]
            and set(selections) == set(heads) == CONTEXTS and len(reviewed) == 28
            and set(capsule["contexts"]) == set(bridge) == QUALIFIED
            and set(contrast) == {(name, fraction) for name in QUALIFIED for fraction in (.5, .25)},
            "Historical head or observer branch coverage differs")
    null = read(NOIMAGE)
    require(null["protocol"] == protocol_ref and not null["held_behavior_scored"] and null["context_count"] == 20,
            "Original ownTRAIN no-image controls required")
    rows = {}
    worker_ledgers = {}
    for grouping, folds in protocol["folds"].items():
        ledger_path = OBSERVER_DIR / grouping / "TRAIN_task.json"
        worker_ledgers[grouping] = bind(ledger_path)
        ledger = read(ledger_path)
        require(ledger["status"] == "TRAIN_observers_locked" and not ledger["held_evaluation_performed"],
                "Matched observer worker did not lock")
        contexts = {row["name"]: row for row in ledger["contexts"]}
        require(set(contexts) == {f"{grouping}_{i}" for i in range(5)}, "Incomplete observer worker fold coverage")
        for fold in folds:
            name = f"{grouping}_{fold['fold']}"
            signature = fold["train_signature"]
            head, fitted, selection = heads[name], contexts[name], selections[name]
            qualified = name in QUALIFIED
            source_ids = set(fold["train_ids"])
            native_train_count = sum(grouping == "subject" or data[0] in source_ids for data in visual_streams.values())
            require(head["status"] == "verified" and head["ownTRAIN_signature"] == fitted["training_signature"] == signature
                    and head["ownTRAIN_gate_qualified"] is fitted["pipeline_uses_new_head"] is qualified
                    and not head["own_context_held_outcomes_used"] and not selection["held_outcomes_used"]
                    and selection["pipeline_uses_human_head"] is qualified, "Fold ownership or gate disagrees")
            checked(head["model"])
            ref = fitted["models"]["reference"]["TRAIN_result"]
            base = fitted["models"]["pipeline"]["TRAIN_result"]
            require(all(reviewed[name, "reference", kind] == ref for kind in ("histogram", "parametric")),
                    "Reference TRAIN review does not match")
            ref_fit = observer(ref, signature, fold["train_rows"], native_train_count)
            noimage = null["tasks"]["3class"]["contexts"][name]
            require(noimage["ownTRAIN_signature"] == signature and noimage["train_rows"] == fold["train_rows"],
                    "No-image TRAIN ownership differs")
            noimage_matches(ref_fit, noimage)
            fraction = selection["contrast_fraction"]
            native = selected_native = None
            if qualified:
                cap = capsule["contexts"][name]
                require(cap["ownTRAIN_signature_sha256"] == signature and cap["source_model_sha256"] == head["model"]["sha256"]
                        and cap["mapping_sha256"] == bridge[name]["candidate"]["mapping_sha256"]
                        and cap["independently_TRAIN_gate_qualified"] and not cap["held_responses_used_for_learning"],
                        "Human capsule ownership differs")
                require(all(reviewed[name, "pipeline", kind] == base for kind in ("histogram", "parametric")),
                        "Pipeline TRAIN review does not match")
                observer(base, signature, fold["train_rows"], native_train_count)
                native = matched_native(bridge[name], visual_streams)
                alternatives = {}
                for value in (.5, .25):
                    arm = contrast[name, value]
                    require(arm["candidate"]["mapping_sha256"] == cap["mapping_sha256"], "Contrast head differs")
                    alternatives[str(value)] = matched_native(arm, visual_streams)
                selected_native = native if fraction == 1. else alternatives[str(fraction)]
                native["contrast_controls"] = alternatives
            else:
                require(base == ref and fraction == 1., "Unqualified head must use exact visual fallback")
            selected_observer = selection["TRAIN_result"]
            if fraction == 1.:
                require(selected_observer == base, "Unchanged contrast must retain the exact matched TRAIN observer")
            else:
                observer(selected_observer, signature, fold["train_rows"], native_train_count)
            rows[name] = dict(
                grouping=grouping, fold=fold["fold"], ownTRAIN_signature=signature, human_TRAIN_rows=fold["train_rows"],
                human_held_rows_metadata_only=fold["validation_rows"], native_R1_TRAIN_paths=native_train_count,
                converged_cpu_head=head["model"], human_head_passed_ownTRAIN_gate=qualified,
                historical_role="qualified_owned_head" if qualified else "visual_reference_fallback",
                original_human_bridge_native=native, original_human_bridge_observer=base,
                registered_contrast_fraction=fraction,
                registered_contrast_branch=selected_native["endpoint"] if selected_native else "visual_native_repeat0",
                registered_contrast_observer=selected_observer, visual_repeat0_observer=ref,
                no_image_TRAIN_map_sha256=noimage["noise_map_sha256"], no_image_matches_original_observer=True,
                exact_t11_parameter_selection_owner=name == "source_0",
            )
    t11_bank = read(T11)
    t11, = (row for row in t11_bank["candidates"] if row["job"] == "wang-g33ax-3c-t11")
    t11_job, = (row for row in t11_bank["jobs"] if row["job"] == t11["job"])
    t11_inventory = read(checked(t11_job["inventory"]))
    objective = read(T11_OBJECTIVE)
    reference_p0 = objective["reference_endpoint"]
    t11_native = matched_native(t11, streams(reference_p0, 1))
    require(t11_job["status"] == t11_bank["status"] == "verified"
            and t11_inventory["version_number"] == 1 and t11_inventory["backup_complete"]
            and objective["candidate_endpoint"] == t11_native["endpoint"]
            and objective["status"] == "valid" and objective["independent_observer_replay_passed"]
            and objective["context"] == t11["context"] == "source_0"
            and objective["original_TRAIN_signature"] == rows["source_0"]["ownTRAIN_signature"]
            and objective["actual_output_head_sha256"] == t11["candidate"]["mapping_sha256"]
            == capsule["contexts"]["source_0"]["mapping_sha256"]
            and not objective["held_human_outcomes_read"], "Exact t11 source_0 ownership differs")
    for name in ("candidate_calibration", "reference_calibration"):
        calibration = read(checked(objective[name]))
        require(not calibration["held_evaluation_performed"]
                and calibration["human_TRAIN_rows"] == rows["source_0"]["human_TRAIN_rows"]
                and calibration["native_paths"] == rows["source_0"]["native_R1_TRAIN_paths"],
                "Exact t11 matched observer has different TRAIN coverage")
    return dict(
        schema="goal41_k3_context_owned_native_coverage_registry_v1", status="readiness_frozen", recorded_at=now(),
        source=bind(Path(__file__)), goal=goal, protocol=protocol_ref,
        inputs={path.relative_to(WORK).as_posix(): reference for path, reference in inputs.items()},
        matched_observer_worker_ledgers=worker_ledgers, contexts=rows, context_count=len(rows),
        visual=dict(bank=inputs[REFERENCE], endpoint=visual_r10, circuit_identity=visual["locked_candidate"],
                    actual_native_paths=5400, repeats=10, matched_bridge_reference_repeat=0, shards=visual_shards),
        human_bridge=dict(bank=inputs[BRIDGE], ref=bridge_job["ref"], version=bridge_job["version"],
                          distinct_full_R1_heads=len(bridge), visual_fallback_contexts=sorted(CONTEXTS - QUALIFIED)),
        contrast=dict(bank=inputs[CONTRAST], shards=contrast_jobs, ownTRAIN_selector=inputs[CONTRAST_REVIEW]),
        t11=dict(bank=inputs[T11], native=t11_native, owner="source_0", allowed_contexts=["source_0"],
                 disallowed_contexts=sorted(CONTEXTS - {"source_0"}), ref=t11_inventory["ref"], version=1,
                 ownTRAIN_signature=rows["source_0"]["ownTRAIN_signature"], objective=inputs[T11_OBJECTIVE],
                 matched_reference_endpoint=reference_p0, matched_candidate_observer=objective["candidate_calibration"],
                 matched_reference_observer=objective["reference_calibration"], full_R10_verified=False,
                 transfer_rule="Neither the source_0 head nor its human-TRAIN-selected Wang kinetics transfer to another fold. Select and lock parameters using that context's ownTRAIN before a prospective comparison."),
        scope="Historical context-owned pipeline and visual fallbacks are reproducible on paired R1. They do not establish one new full-fold t11 pipeline, a final identity or acceptance.",
        human_trial_files_opened=False, held_human_outcomes_read=False, held_scores_recomputed=False,
        new_native_paths=0, new_fits=0, human_fit_accepted=False, goal_complete=False,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to(GOAL_WORK.resolve()) and output.name == "registry.json", "Use a fresh Goal41 registry path")
    with state_lock(output):
        require(not output.exists(), "Preserve the existing ownership registry")
        result = build()
        write_json(output, result)
        print(json.dumps(dict(output=bind(output), contexts=result["context_count"], t11_owner=result["t11"]["owner"])))


if __name__ == "__main__":
    main()
