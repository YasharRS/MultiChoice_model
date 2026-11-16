"""Score verified historical Wang R1 endpoints under the frozen pooled objective."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from decision.synaptic_precision import SynapticCircuit
from tools import score_final_wang_fit as scorer
from tools.audit_final_wang_archive import PROTOCOL_SHA, SCHEMA, TASKS, WORK, canonical_hash, require
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.prepare_goal47_regional_rates import bind, checked, read


def score_candidate(item, params, archive, registration, root):
    label = item["job"]
    bank = root / f"{label}_bank.json"
    score = root / f"{label}_score.json"
    detail = root / f"{label}.log"
    receipt = root / f"{label}_receipt.json"
    record = dict(task=item["task"], job=label, archive=item["archive"], endpoints=item["endpoints"],
                  parameters=params, repeat_ids=[0])
    try:
        checked(item["endpoints"])
        bank_ref = save_new(bank, dict(schema="verified_historical_final_wang_candidate_v1",
            status="verified", task=item["task"], repeats_per_image=1, native_controls_eligible=True,
            endpoints=item["endpoints"], archived_inventory=item["inventory"], archive_audit=archive,
            paired_archived_reference_R0=True, new_native_paths=0))
        with detail.open("x", encoding="utf-8", newline="\n") as log, redirect_stdout(log):
            result_ref = scorer.score(registration, bank, score)
        result = read(checked(result_ref))
        require(result["bank"] == bank_ref and result["candidate_setting"] == item["setting"]
                and result["registration"] == bind(registration) and result["complete_coverage"]
                and result["repeats"] == 1, "Archive score differs from verified candidate")
        eligible = (result["status"] == "scored" and result["actual_native_objective"]
                    and result["arms"]["candidate"]["status"] == result["arms"]["reference"]["status"] == "converged"
                    and result["J"] is not None)
        record.update(status="usable_measurement" if eligible else "observer_invalid_excluded",
                      score=result_ref, used_for_optimizer=eligible,
                      J=result["J"], metrics=result["arms"]["candidate"]["metrics"],
                      reference_metrics=result["arms"]["reference"]["metrics"],
                      choice_guards=result["matched_reference_choice_guards"],
                      joint_better_than=result["joint_better_than"],
                      eligible_for_promotion=result["eligible_for_promotion"], log=bind(detail))
    except (OSError, ValueError, KeyError, RuntimeError, ArithmeticError, TimeoutError) as error:
        record.update(status="execution_or_validation_failure_preserved", used_for_optimizer=False,
                      error_type=type(error).__name__, error=str(error))
        if detail.exists():
            record["log"] = bind(detail)
    return record, save_new(receipt, record)


def normalized(values):
    return SynapticCircuit.from_dict(values).to_dict()


def inputs(ref, archive, initial, tasks, checks, *, complete):
    return dict(schema="final_wang_search_inputs_v1", objective_registration=ref, archive_audit=archive,
                initial_reference_scores=initial, tasks=tasks, decisions=checks,
                old_archive_draws_only=True, archival_scores_complete=complete,
                same_cohort_descriptive=True, new_native_paths=0, recorded_at=now())


def run(archive_path, registration, initial_path, output):
    output = output.resolve()
    require(output.is_relative_to(WORK.resolve()) and not output.exists(), "Use a new folder under work")
    archive_ref, objective_ref, initial_ref = map(bind, (archive_path, registration, initial_path))
    audited, objective, initial = (read(checked(ref)) for ref in (archive_ref, objective_ref, initial_ref))
    require(audited["schema"] == SCHEMA and audited["status"] == "verified_archive_eligibility"
            and audited["cohort_protocol"] == objective["protocol"]
            and objective["protocol"]["sha256"] == PROTOCOL_SHA
            and initial["schema"] == "final_wang_search_inputs_v1"
            and initial["objective_registration"] == objective_ref, "Wrong approved archive/cohort/objective")
    tasks, used, baseline_arms = {}, {}, {}
    for task in TASKS:
        row = initial["tasks"][task]
        seed, = row["measurements"]
        baseline = read(checked(seed["score"]))
        reference = audited["references"][task]
        params = normalized(reference["setting"]["circuit"])
        require(row["incumbent_parameters"] == seed["parameters"] == params and seed["repeat_ids"] == [0]
                and reference["endpoints"] == objective["tasks"][task]["archived_baseline"] == baseline["reference"]
                and baseline["task"] == task and baseline["repeats"] == 1
                and baseline["registration"] == objective_ref and baseline["actual_native_objective"]
                and baseline["arms"]["reference"]["status"] == "converged", "Missing exact R1 reference score")
        tasks[task] = dict(incumbent_parameters=params, reservations=[], measurements=[seed])
        baseline_arms[task] = baseline["arms"]["reference"]["metrics"]
        used[task] = {canonical_hash(params)}
    checks, queue = [], {task: [] for task in tasks}
    for item in audited["candidates"]:
        task, name = item["task"], item["job"]
        params = normalized(item["setting"]["circuit"])
        token = canonical_hash(params)
        if not item["selection_eligible_full_corpus_R1"] or token in used[task]:
            checks.append(dict(task=task, job=name, endpoints=item["endpoints"],
                               status="excluded_before_scoring", exclusions=item["exclusions"] or ["duplicate circuit"]))
            continue
        require(item["endpoint_verified"] and item["repeats"] == [0]
                and item["R0_seed_slot_binding_sha256"] == audited["references"][task]["R0_seed_slot_binding_sha256"],
                "Candidate lacks exact paired historical R1 proof")
        used[task].add(token)
        queue[task].append((item, params))
    output.mkdir(parents=True)
    ordered = [items[i] for i in range(max(map(len, queue.values()))) for items in queue.values() if len(items) > i]
    partial = output / "search_inputs_partial.json"
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(score_candidate, item, params, archive_ref, registration, output)
                   for item, params in ordered]
        for future in as_completed(futures):
            decision, proof = future.result()
            checks.append({k: decision[k] for k in ("task", "job", "status")} | {"receipt": proof})
            if decision["used_for_optimizer"]:
                task = decision["task"]
                require(decision["reference_metrics"] == baseline_arms[task],
                        "Reference recalibration changed under the same pooled R1 objective")
                tasks[task]["measurements"].append({k: decision[k] for k in ("parameters", "repeat_ids", "score")})
            counts = {task: len(row["measurements"]) for task, row in tasks.items()}
            print(json.dumps(dict(job=decision["job"], status=decision["status"],
                                  J=decision.get("J"), measurements=counts)), flush=True)
            if not partial.exists() and min(counts.values()) >= 4:
                print(json.dumps(save_new(partial, inputs(objective_ref, archive_ref, initial_ref, tasks, checks, complete=False))),
                      flush=True)
    return save_new(output / "search_inputs.json",
                    inputs(objective_ref, archive_ref, initial_ref, tasks, checks, complete=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.registration, args.initial, args.output)), flush=True)
