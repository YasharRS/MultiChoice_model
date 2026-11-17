"""Register an accuracy-plus-RT cost and replay preserved paired Wang R3 candidates."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from behavioral.pilot.observation import make_native
from tools import score_final_wang_additive_dt as previous
from tools import score_wang_accuracy_rt as scorer
from tools.audit_t11_saved_r3_choices import TIER, read_candidate
from tools.control_final_wang_feedback import read_t11_certificate
from tools.propose_final_wang_fit import bind, checked, require, save
from tools.review_final_wang_hosted import digest
from tools.vision_artifacts import _io_path
from tools.watch_sized_wang_hosted import local_receipt


TASKS = ("3class", "4class")
SCHEMA = "wang_accuracy_rt_archive_v1"


def reference_context(finalizer, old_objective, pooled_ref, task):
    selected = finalizer["tasks"][task]
    review = checked(selected["independent"])
    lineage = checked(selected["continuation"])
    require(selected["status"] == "independently_verified" and review["task"] == task
            and review["kaggle_version"] == 3 and review["whole_version_preserved"] is True
            and review["local_objective_registration"] == old_objective
            and lineage["child_review"] == selected["independent"]
            and lineage["status"] == "verified_append_only_optimizer_and_native_evidence",
            "Use the independently verified exact v3 checkpoint")
    original = previous.fixed.old
    spec, image_keys, target = original.load_target(Path(pooled_ref["path"]), task)
    reference_file = spec["archived_baseline"]
    if task == "3class":
        certificate_ref = finalizer["inputs"]["t11_reference"]
        witness, certificate = read_t11_certificate(Path(certificate_ref["path"]))
        require(witness == certificate_ref and certificate["repeats_per_image"] == 10,
                "The independently verified t11 reference changed")
        reference_file = certificate["endpoints"]
    reference = original.reference_rows(spec, image_keys, task, len(TIER), reference_file)
    offset = scorer.calibrate_rt(target, {key: row for key, row in reference.items() if key[1] == 0})
    return target, reference, review, dict(reference_endpoints=reference_file, reference_repeat=0,
        offset_s=offset, margins=spec["margins"], source_review=selected["independent"],
        inventory=review["inventory"], stimuli=len(image_keys), observations=len(target.rows))


def read_preserved_candidate(inventory, identity, reference):
    folder = Path(inventory["local_directory"]).resolve(strict=True)
    files = {row["name"]: row for row in inventory["files"]}
    require(len(files) == len(inventory["files"]), "Duplicate archived artifact name")
    expected = [f"wang_fit/native/trials/{identity}/repeat-{repeat:02d}/complete.json" for repeat in TIER]
    verified = {}
    for name in expected:
        row = files[name]
        require(row["currently_published"] is True, "Archived checkpoint was not published by the exact version")
        verified[name] = _io_path(Path(local_receipt(row, folder)["path"]))
    return read_candidate(SimpleNamespace(files=files, verified=verified), identity, reference)


def fit_archive(target, reference, review, plan):
    inventory = checked(plan["inventory"])
    require(inventory["backup_complete"] is True and inventory["listing_stale"] is False
            and inventory["session_status"] == "COMPLETE" and inventory["ref"] == review["kaggle_ref"]
            and inventory["version_number"] == review["kaggle_version"],
            "A complete exact-version artifact inventory is required")
    margins, offset = plan["margins"], plan["offset_s"]
    baseline = scorer.score_arm(target, reference, margins, offset)
    blind = scorer.score_no_image(target, margins)
    candidates, endpoints = [], {}
    for measured in review["measured_reports"]:
        if tuple(measured["repeat_ids"]) != TIER or not (measured["complete_coverage"]
                                                        and measured["native_controls_eligible"]):
            continue
        parameters = measured["parameters"]
        identity = digest(parameters)
        require(identity not in endpoints, "Duplicate full R3 candidate")
        rows, artifacts = read_preserved_candidate(inventory, identity, reference)
        measure = scorer.score_arm(target, rows, margins, offset)
        comparison = scorer.compare_arms(baseline, measure, blind, margins)
        candidates.append(dict(identity=identity, parameters=parameters, checkpoint_files=artifacts,
                               measurement=measure, comparison=comparison))
        endpoints[identity] = rows
    require(candidates, "No independently reviewed full paired R3 candidates")
    ranked = sorted((row for row in candidates if row["comparison"]["J"] is not None),
                    key=lambda row: (row["comparison"]["J"], row["identity"]))
    eligible = [row for row in ranked if row["comparison"]["eligible_for_promotion"]]
    selected = eligible[0] if eligible else None
    result = dict(reference=baseline, no_image=blind, candidates=candidates,
                  lowest_cost_candidate=ranked[0]["identity"] if ranked else None,
                  selected_identity=selected["identity"] if selected else "reference",
                  selected_reason="lowest_J_with_choice_guards_and_both_baselines" if selected else
                                  "no_candidate_improves_cost_with_all_choice_guards",
                  archive_R3_only=True, final_R10_acceptance_verified=False)
    return result, endpoints[result["selected_identity"]] if selected else reference


def posthoc_confidence(target, rows, frozen):
    native = make_native(list(rows.values()), target.k)
    confidence = previous.fixed.means(native, frozen)["C"]
    observed = target.means["C"]
    require(confidence.shape == observed.shape, "Original confidence condition coordinates changed")
    valid = np.isfinite(confidence) & np.isfinite(observed)
    return dict(valid_conditions=int(valid.sum()), expected_conditions=len(observed),
                mean_absolute_error_0_100=float(np.abs(confidence - observed).mean()) if valid.all() else None)


def run(finalizer_path, output):
    finalizer_ref = bind(finalizer_path)
    finalizer = checked(finalizer_ref)
    handoff = checked(finalizer["inputs"]["handoff"])
    old_objective, lock, frozen, _ = previous.open_lock(Path(handoff["objective"]["path"]))
    require(old_objective == handoff["objective"], "Archived objective identity changed")
    pooled_ref = lock["pooled_registration"]
    contexts = {task: reference_context(finalizer, old_objective, pooled_ref, task) for task in TASKS}

    output.mkdir(exist_ok=False, parents=True)
    registration = save(output / "registration.json", dict(schema=SCHEMA, status="registered_before_archive_scoring",
        source=bind(__file__), scorer=bind(scorer.__file__), native_archive=finalizer_ref,
        pooled_registration=pooled_ref, previous_objective=old_objective,
        objective="0.5*(accuracy_mae/human_human_accuracy + RT_mean_mae_s/human_human_RT)",
        conditions="equal weight for each true class and noise level",
        RT_rule="neural latency plus one fixed offset calibrated on original reference repeat 0 per task",
        human_RT_endpoint="response-screen clock to valid confidence-arc click",
        RT_offset_interpretation="empirical time alignment",
        choice_guards=["choice_jsd", "accuracy_mae", "max_response_bias", "tie_fraction", "timeout_fraction"],
        confidence_used_in_new_cost=False, descriptor="retrospective same-cohort archive sensitivity",
        archiving_selection_used_confidence_in_prior_study=True, repeats=list(TIER),
        tasks={task: context[3] for task, context in contexts.items()}))

    outcomes = {task: fit_archive(*context) for task, context in contexts.items()}
    selection = save(output / "selection.json", dict(schema=SCHEMA, status="accuracy_RT_selection_locked",
        registration=registration, tasks={task: result for task, (result, _) in outcomes.items()}))
    confidence = {}
    for task, (result, selected_rows) in outcomes.items():
        target, reference = contexts[task][:2]
        calibration = frozen["tasks"][task]["calibration"]
        confidence[task] = dict(selected_identity=result["selected_identity"],
            selected=posthoc_confidence(target, selected_rows, calibration),
            reference=posthoc_confidence(target, reference, calibration))
    report = save(output / "confidence_after_selection.json", dict(schema=SCHEMA,
        status="archived_confidence_assessed_after_new_selection", selection=selection,
        mapping="previous reference-frozen confidence calibration from the same cohort",
        confidence_refits=0, independent_confidence_prediction=False,
        new_native_runs=0, tasks=confidence))
    return dict(registration=registration, selection=selection, confidence_report=report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--finalizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(run(args.finalizer, args.output))
