"""Audit all new R1 path transitions against the v50 frozen Wang reference."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools import audit_final_wang_choice_transitions as paired
from tools import control_final_wang_feedback as feedback
from tools import score_final_wang_additive_dt as scorer
from tools.propose_final_wang_fit import CHOICE_GUARDS, SCHEMA, bind, checked, measurement_circuit, require, save


def cell_contributions(report, classes):
    cells = report["cells"]
    n = len(cells)
    for cell in cells:
        label = classes.index(cell["true_class"])
        target = SimpleNamespace(matrix=np.asarray([cell["human_response"]]),
                                 groups=[(cell["noise"], label)], k=len(classes))
        before = np.asarray([cell["reference_counts"]]) / cell["paired_paths"]
        after = np.asarray([cell["challenger_counts"]]) / cell["paired_paths"]
        before_jsd = scorer.fixed.old.choice_only(target, before)["choice_jsd"]
        after_jsd = scorer.fixed.old.choice_only(target, after)["choice_jsd"]
        cell["choice_jsd_change"] = after_jsd - before_jsd
        cell["all_cell_guard_contribution"] = dict(
            choice_jsd=cell["choice_jsd_change"] / n, accuracy_mae=cell["accuracy_MAE_change"] / n,
            response_bias_signed=dict(zip(classes, ((after - before)[0, :len(classes)] / n).tolist(), strict=True)),
            tie_fraction=float((after - before)[0, -2] / n),
            timeout_fraction=float((after - before)[0, -1] / n),
        )
    for key in ("choice_jsd", "accuracy_mae", "tie_fraction", "timeout_fraction"):
        np.testing.assert_allclose(sum(cell["all_cell_guard_contribution"][key] for cell in cells),
                                   report["guard_delta"][key], rtol=0, atol=paired.TOL)
    for row in report["response_bias_by_class"]:
        label = row["answer"]
        np.testing.assert_allclose(sum(cell["all_cell_guard_contribution"]["response_bias_signed"][label] for cell in cells),
                                   row["signed_change"], rtol=0, atol=paired.TOL)


def focal_result(cell, output_order, rival):
    idx = output_order.index(rival)
    matrix = cell["counts"]
    n = cell["paired_paths"]
    return dict(paired_paths=n, human=cell["human_response"][idx],
                reference_choices=cell["reference_counts"][idx], candidate_choices=cell["challenger_counts"][idx],
                reference_fraction=cell["reference_counts"][idx] / n,
                candidate_fraction=cell["challenger_counts"][idx] / n,
                net_choices=cell["net_outcome_count_change"][idx],
                switches_into_rival={label: matrix[i][idx] for i, label in enumerate(output_order)
                                     if i != idx and matrix[i][idx]},
                switches_out_of_rival={label: matrix[idx][i] for i, label in enumerate(output_order)
                                       if i != idx and matrix[idx][i]})


def focal_comparison(result, archive, task, classes):
    output = [*classes, "tie", "timeout"]
    require(archive["output_order"] == output, "Archived and new output order must match")
    current = {(c["noise"], c["true_class"]): c for c in result["cells"]}
    past = {(c["noise"], c["true_class"]): c for c in archive["cells"]}
    pairs = []
    for label, rival in paired.FOCAL[task]:
        key = .92, label
        curr = focal_result(current[key], output, rival)
        prev = focal_result(past[key], output, rival)
        require(abs(curr["human"] - prev["human"]) <= paired.TOL, "The same human response cohort is required")
        pairs.append(dict(true_class=label, rival=rival, noise=key[0], current_R1=curr, archival_R3=prev,
                          current_observation=("increased_rival_choices" if curr["net_choices"] > 0
                                               else "decreased_rival_choices" if curr["net_choices"] < 0
                                               else "unchanged_rival_choices")))
    return pairs


def verified_job(job, row, score, task):
    bank = checked(score["bank"])
    params = measurement_circuit(score)
    require(job["task"] == task and job["score"] == row["score"] and job["bank"] == score["bank"]
            and job["parameters"] == row["parameters"] == params == bank["remote_candidate_setting"]["circuit"]
            and job["request_id"] == bank["request_id"] and job["ref"] == bank["ref"]
            and job["version"] == bank["version"] and job["preparation"] == bank["preparation"]
            and bank["terminal_status"] == "COMPLETE" and bank["scientific_status"] == "native_paths_complete"
            and bank["nominal_controls"]["preferred"]["eligible"] is True
            and len(set(bank["parallel"]["physical_devices"])) == 2
            and bank["parallel"]["full_anchor"]["checks"]["passed"] is True,
            "A recovered measurement must bind its exact native submission and verified controls")
    report = checked(job["feedback"])
    require(report["task"] == task and report["objective"] == score["registration"]
            and row["score"] in report["newly_received_real_costs"], "Expected original verified R1 feedback")
    return bank


def run(controller_state, archive_path, output):
    controller_ref = bind(controller_state)
    controller = checked(controller_ref)
    old, live = checked(controller["bootstrap"]), checked(controller["history"])
    require(controller["schema"] == "continuous_wang_controller_v1" and old["schema"] == live["schema"] == SCHEMA
            and old["objective_registration"] == live["objective_registration"], "Frozen controller history is required")
    objective = live["objective_registration"]
    archive_ref = bind(archive_path)
    archive = checked(archive_ref)
    require(archive["schema"] == paired.SCHEMA and archive["objective"] == objective,
            "The archived benchmark must use the same locked objective")
    args = scorer.open_lock(Path(objective["path"]))
    require(args[0] == objective, "Behavioral objective changed")
    jobs = {job["score"]["sha256"]: job for job in controller["jobs"] if job["status"] == "R1_cost_received"}
    output_tasks = {}
    observed = set()
    for task, model in (("3class", "t11"), ("4class", "W0")):
        spec, identities, target, margins = scorer.fixed.pooled_spec(args[-1], task)
        former = old["tasks"][task]["measurements"]
        records = live["tasks"][task]["measurements"]
        require(records[:len(former)] == former, "Archive receipts or measurement ordering changed")
        candidates = []
        for row in records[len(former):]:
            ident = row["score"]["sha256"]
            require(ident in jobs and ident not in observed, "Missing or duplicate verified live job receipt")
            observed.add(ident)
            job = jobs[ident]
            score = checked(row["score"])
            feedback.validate_return(score, objective, task)
            bank = verified_job(job, row, score, task)
            require(bank["native_data_paths"] == len(identities)
                    and score["original_observations"] == len(target.rows) and score["margins"] == margins,
                    "Frozen complete human and native coverage is required")
            native = scorer.fixed.old
            reference = native.reference_rows(spec, identities, task, 1, bank["paired_reference_endpoints"])
            challenger = native.validate_native(native.rows(bank["endpoints"]), task, identities,
                                                spec["matched_conditions"], 1)
            native.pair(challenger, reference)
            cells = paired.transitions(reference, challenger, target.k)
            result = paired.summarize(cells, score, target.k, spec["classes"])
            cell_contributions(result, spec["classes"])
            result.pop("transitions_by_repeat")
            require(set(score["matched_reference_choice_guards"]) == set(CHOICE_GUARDS)
                    and result["original_guard_failed"] == [name for name in CHOICE_GUARDS
                                                            if not score["matched_reference_choice_guards"][name]],
                    "Outcome transitions must reproduce the original choice guards")
            result.update(ref=bank["ref"], version=bank["version"], request_id=bank["request_id"],
                          exact_score=row["score"], bank=score["bank"], feedback=job["feedback"],
                          reference_endpoints=bank["paired_reference_endpoints"],
                          parameters=row["parameters"], J=score["J"],
                          reference_J=score["arms"]["reference"]["objective"]["J"],
                          changed_native_choices=int(sum(matrix.sum() - matrix.trace() for matrix in cells.values())),
                          native_controls=bank["nominal_controls"],
                          focal_comparison=focal_comparison(result, archive["reviews"][model], task, spec["classes"]))
            candidates.append(result)
        output_tasks[model] = dict(task=task, images=len(identities), original_observations=len(target.rows),
                                   output_order=[*spec["classes"], "tie", "timeout"], candidates=candidates)
    require(observed == set(jobs) and bool(observed), "Every new verified controller R1 cost must be reviewed")
    return save(output, dict(schema="continuous_wang_R1_paired_choice_transition_audit_v1", objective=objective,
        controller_snapshot=controller_ref, immutable_history=controller["history"], archived_R3_report=archive_ref,
        source=bind(__file__), tasks=output_tasks, total_candidates=len(observed),
        scope="Same images, actual paired R0 paths, original response categories and locked readout. "
              "The archival R3 row is descriptive context across different circuit settings/repeat tier. "
              "This report does not estimate trajectories, replicate effects, or establish a global frozen-input bound.",
        new_native_paths=0, new_fits=0, remote_submissions=0, selected_new_identity=False))


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("controller-state", "archive-path", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    print(json.dumps(run(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
