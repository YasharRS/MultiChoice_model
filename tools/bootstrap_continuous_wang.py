"""Seed the continuing Wang search with verified, same-objective archive results."""

from argparse import ArgumentParser
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from behavioral.research.final_wang_native import STEPS, load_capsule
from decision.synaptic_precision import SynapticCircuit
from tools import control_final_wang_feedback as feedback
from tools import score_final_wang_additive_dt as scorer
from tools.collect_goal38_descriptive_native import write_rows
from tools.final_wang_kaggle_gpu import digest
from tools.import_final_wang_hosted_t11 import compare, rows_for
from tools.propose_final_wang_fit import (
    CHOICE_GUARDS, SCHEMA, bind, checked, circuit, measurement_circuit, read, require, save,
)


REPO = Path(__file__).resolve().parents[1]
WORK = REPO.parent / "work"
ARCHIVE = WORK / "final_wang_full_corpus_20261116"
PROFILES = {"t11": ("3class", 540, 10800), "W0": ("4class", 720, 14400)}


def feedback_history(receipt, objective, task):
    report = checked(receipt)
    require(report["task"] == task and report["objective"] == objective,
            "Archived feedback uses another task or objective")
    return report


def add_nominal(records, parameters, passed, receipt, summary=None, *, evidence_kind):
    physical = circuit(parameters).to_dict()
    previous = next((row for row in records if row["parameters"] == physical), None)
    if previous is not None:
        require(previous["passed"] is passed, "Same circuit has contradictory archived nominal controls")
        return
    records.append(dict(parameters=physical, passed=passed, receipt=receipt, summary=summary,
                        evidence_kind=evidence_kind))


def hosted_nominal(records, receipt, objective, task):
    proof = checked(receipt)
    require(proof["task"] == task and proof["objective"] == objective["sha256"],
            "Independent editor review uses another task or objective")
    for row in proof["measured_reports"]:
        if row["repeat_ids"] != [0]:
            continue
        require(row["task"] == task, "Editor record has the wrong task")
        passed = row["native_controls_eligible"]
        require((passed is False and row["status"] == "native_control_ineligible" and row["J"] is None)
                or (passed is True and row["actual_native_objective"] is True
                    and row["complete_coverage"] is True and math.isfinite(row["J"])),
                "Editor record has no verified nominal outcome")
        add_nominal(records, row["parameters"], passed, receipt, evidence_kind="independently_replayed_editor")
    return proof


def exact_nominal_failure(records, receipt, task):
    bank = checked(receipt)
    if bank["status"] == "verified_terminal_technical_failure":
        return
    require(bank["task"] == task and bank["terminal_status"] == "COMPLETE"
            and bank["scientific_status"] == "native_control_infeasible",
            "Only verified terminal scientific failures label nominal infeasibility")
    physical = feedback.unavailable_point(bank, task)
    require(physical == bank["remote_candidate_setting"]["circuit"] and bank["nominal_controls"],
            "Nominal result has no compatible physical probe")
    add_nominal(records, physical, False, receipt, bank["nominal_controls"], evidence_kind="verified_gpu_bank")


def validate_measurements(state, objective, task, images, observations):
    seen = []
    for row in state["measurements"]:
        receipt = row["score"]
        result = checked(receipt)
        physical = circuit(row["parameters"]).to_dict()
        require(row["repeat_ids"] == [0] and result["task"] == task and result["repeats"] == 1
                and result["registration"] == objective and result["actual_native_objective"] is True
                and result["complete_coverage"] is True and result["original_observations"] == observations
                and result["observer_refits"] == 0 and result["RT_scored"] is False
                and set(result["guard_deltas"]) == set(CHOICE_GUARDS)
                and all(math.isfinite(v) for v in (result["J"], *result["guard_deltas"].values()))
                and measurement_circuit(result) == physical and physical not in seen,
                "Archived R1 result has incompatible coverage, objective, circuit or tier")
        seen.append(physical)
        if "bank" in result:
            feedback.validate_return(result, objective, task)
            bank = checked(result["bank"])
            with Path(bank["endpoints"]["path"]).open(encoding="utf-8-sig") as stream:
                count = sum(bool(line.strip()) for line in stream)
            require(count == images and bind(bank["endpoints"]["path"]) == bank["endpoints"],
                    "Archived R1 endpoints have the wrong image count or hash")
            # Older comparable R1 paths lack a current-protocol nominal probe.
            if "native_data_paths" in bank:
                add_nominal(state["nominal_observations"], physical, True, result["bank"],
                            bank.get("nominal_controls"), evidence_kind="verified_gpu_bank")
    require(state["incumbent_parameters"] in seen, "No comparable archived reference R1 measurement")


def import_W0_editor(disposition_ref, args, output):
    """Recover the same scorer schema and exact endpoints as the native controller."""
    objective, _, _, pooled = args
    disposition = checked(disposition_ref)
    review_ref = disposition["independent_review"]
    proof = checked(review_ref)
    archive_ref = disposition["source_zip"]
    frozen = bind(ARCHIVE / "full_Kaggle_GPU_Fit_02/W0/W0_wang_fit_input.bin")
    task, images, _ = PROFILES["W0"]
    require(disposition["objective"] == objective["sha256"] and proof["task"] == task
            and proof["objective"] == objective["sha256"] and bind(archive_ref["path"]) == archive_ref
            and proof["snapshot_archive_sha256"] == archive_ref["sha256"]
            and proof["package_sha256"] == frozen["sha256"]
            and disposition["eligible_for_global_R10_lock"] is False,
            "Hosted W0 result does not bind the original exact package and objective")
    spec, ids, _, _ = scorer.fixed.pooled_spec(pooled, task)
    reference = scorer.fixed.old.reference_rows(spec, ids, task, 3)
    run = {"ref": disposition["ref"], "version_number": disposition["version"]}
    output.mkdir()
    r1, r3 = [], []
    with TemporaryDirectory() as temp, ZipFile(frozen["path"]) as bundle, ZipFile(archive_ref["path"]) as archive:
        bundle.extractall(temp)
        root = Path(temp)
        job = read(root / "base_job.json")
        plan = read(root / "paired_plan.json")["repeats"]
        capsule = load_capsule(job, root)
        duration = np.diff(STEPS) / (STEPS[-1] - STEPS[0])
        input_hz = np.einsum("t,itk->ik", duration, capsule.evidence * capsule.gain)
        for record in proof["measured_reports"]:
            tiers = record["repeat_ids"]
            if tiers not in ([0], [0, 1, 2]) or record["actual_native_objective"] is not True:
                continue
            parameters = circuit(record["parameters"]).to_dict()
            rows = rows_for(archive, parameters, plan, reference, input_hz, run, tiers)
            require(len(rows) == images * len(tiers), "Hosted W0 paths do not cover all stimuli")
            folder = output / f"{digest(parameters)[:16]}_R{len(tiers)}"
            folder.mkdir()
            endpoints = write_rows(folder / "endpoints.jsonl", rows)
            bank = save(folder / "bank.json", dict(
                schema="final_wang_hosted_editor_replayed_bank_v1", status="verified", task=task,
                native_controls_eligible=True, repeats_per_image=len(tiers), native_data_paths=len(rows),
                physical_parameters=parameters, reference_endpoints=spec["archived_baseline"], endpoints=endpoints,
                independent_review=review_ref, frozen_package=frozen, remote_archive=archive_ref,
                ref=run["ref"], version=run["version_number"],
                physical_batch_numbering="native order within repeat, concatenated across repeats",
            ))
            if len(tiers) == 1:
                report = scorer.score(*args, task, 1, bank=checked(bank))
                compare(record, report)
                r1.append(dict(parameters=parameters, repeat_ids=tiers,
                               score=save(folder / "score.json", dict(report, bank=bank))))
            else:
                review = feedback.review_R3(Path(objective["path"]), Path(bank["path"]), folder / "R3_review.json")
                replay = checked(review)
                compare(record, replay["pooled_score"])
                np.testing.assert_allclose(record["per_repeat_J_delta"], [
                    row["paired_J_delta"] for row in replay["per_repeat_comparisons"]
                ], rtol=0, atol=1e-12)
                r3.append(review)
    require(len(r1) == len(r3) == 1, "Expected the archived verified W0 R1 and paired R3")
    return r1, r3


def bootstrap(output):
    output = Path(output)
    require(not output.exists(), "A new archival bootstrap output path is required")
    execution_ref = bind(REPO / "research/GOAL49_EXECUTION_20261116.json")
    execution = checked(execution_ref)
    audit_ref = bind(WORK / execution["audit"]["path"])
    require(audit_ref["sha256"] == execution["audit"]["sha256"],
            "The v49 execution audit differs from its Git registration")
    audit = checked(audit_ref)
    require(audit["status"] == "registered_execution_complete_acceptance_thresholds_not_met",
            "Expected a previously completed search with measured unresolved fit")
    objective = audit["registration"]
    args = scorer.open_lock(Path(objective["path"]))
    require(args[0] == objective, "Frozen score registration changed")
    t11 = checked(audit["outcomes"]["t11"])
    t11_feedback = feedback_history(t11["canonical_reconciled_feedback"], objective, "3class")
    join_ref = bind(ARCHIVE / "W0_two_R3_join_03/joined_config.json")
    join = checked(join_ref)
    W0_feedback = feedback_history(join["feedback"], objective, "4class")
    variability = t11_feedback["repeat_variability"]
    require(join["objective"] == objective and variability == join["variability"] == W0_feedback["repeat_variability"]
            and join["history"] == W0_feedback["history_after"], "Search histories disagree on frozen inputs")
    guides = checked(variability)
    require(guides["schema"] == feedback.VARIABILITY_SCHEMA and guides["registration"] == objective,
            "Reference repeat guide belongs to another objective")
    if not output.parent.exists():
        output.parent.mkdir()
    result = dict(schema=SCHEMA, objective_registration=objective, repeat_variability=variability,
                  bootstrap_sources=dict(previous_execution=execution_ref, audit=audit_ref,
                                         t11_feedback=t11["canonical_reconciled_feedback"], W0_join=join_ref),
                  tasks={})
    for name, (task, images, observations) in PROFILES.items():
        outcome = checked(audit["outcomes"][name])
        history_ref = t11_feedback["history_after"] if name == "t11" else join["history"]
        history = checked(history_ref)
        require(history["schema"] == SCHEMA and history["objective_registration"] == objective,
                "An archived history belongs to another search")
        state = deepcopy(history["tasks"][task])
        require(not state["pending"], "Do not import active or unreconciled archive requests")
        state["expanded_parameters"] = state["incumbent_parameters"]
        state["nominal_observations"] = []
        state["paired_R3_reviews"] = list(outcome["paired_R3_reviews"] if name == "t11"
                                          else outcome["exact_paired_results"])
        state["archive_history"] = history_ref
        final = audit["results"][name]
        state["reference_lock"], state["reference_R10"] = final["identity"], final["score"]
        identity = checked(state["reference_lock"])
        reference = checked(state["reference_R10"])
        require(final["task"] == task and final["stimuli"] == images and final["observations"] == observations
                and final["R10_paths"] == images * 10 and identity["identity_kind"] == "frozen_reference"
                and identity["objective"] == objective
                and SynapticCircuit.from_dict(identity["physical_setting"]["circuit"]).to_dict()
                    == state["incumbent_parameters"]
                and reference["registration"] == objective and reference["task"] == task
                and reference["repeats"] == 10 and reference["complete_coverage"] is True
                and reference["original_observations"] == observations
                and guides["tasks"][task]["repeat_ids"] == list(range(10)),
                "Archived reference identity, coverage or scoring contract does not match")
        if name == "t11":
            state["reference_certificate"] = outcome["reference_certificate"]
            certified, certificate = feedback.read_t11_certificate(state["reference_certificate"]["path"])
            require(certified == state["reference_certificate"] and certificate["repeats_per_image"] == 10
                    and guides["tasks"][task]["reference_certificate"] == certified,
                    "The t11 reference variability must use the sealed native R10")
            for receipt in outcome["all_exact_R1_control_failures"]:
                exact_nominal_failure(state["nominal_observations"], receipt, task)
            for receipt in {r["replay_proof"]["path"]: r["replay_proof"]
                            for r in state["archived_nominal_rejections"]}.values():
                hosted_nominal(state["nominal_observations"], receipt, objective, task)
        else:
            for folder in ("W0_wave_02_early_feedback_01", "W0_wave_02_early_feedback_02",
                           "W0_wave_02_early_feedback_04"):
                receipt = bind(ARCHIVE / folder / "feedback_01/feedback.json")
                report = feedback_history(receipt, objective, task)
                for row in report["unusable_results"]:
                    exact_nominal_failure(state["nominal_observations"], row["bank"], task)
            editor = outcome["hosted_paired_result"]
            hosted_nominal(state["nominal_observations"], checked(editor)["independent_review"], objective, task)
            extra_R1, extra_R3 = import_W0_editor(editor, args, output.with_name(f"{output.stem}_W0_editor"))
            state["measurements"].extend(extra_R1)
            state["paired_R3_reviews"].extend(extra_R3)
        validate_measurements(state, objective, task, images, observations)
        state["paired_R3_rejections"] = [
            receipt for receipt in state["paired_R3_reviews"] if checked(receipt)["eligible_to_lock"] is False
        ]
        feedback.verified_paired_rejections(state["paired_R3_rejections"], objective, task)
        for point in (*state["reservations"], *(r["parameters"] for r in state["nominal_observations"])):
            if point not in state["reservations"]:
                state["reservations"].append(point)
            circuit(point)
        result["tasks"][task] = state
    return save(output, result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(bootstrap(parser.parse_args().output)))
