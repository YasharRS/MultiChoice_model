"""Fit the same reporting model on the actual shared-connector Wang paths for both tasks."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import time

from tools.fit_goal38_full_corpus_choice_reporting import (
    ARMS, CONFIG, CONTINUOUS, FEATURES, GOAL_WORK, TASKS, WORK, design, fit_report, observed,
)

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target, score
from behavioral.research.pooled_protocol import read_rows
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read
from tools.review_goal38_full_corpus_choice_reporting import accuracy_distance, predict_report_probabilities
from tools.score_goal38_descriptive_native import NORM_KEYS, choice_only, joint
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal38_shared_connector_and_matched_reporting_descriptive_v1"
REVIEWS = {"3class": "K3_full_corpus_score_review_01.json", "4class": "K4_full_corpus_score_review_02.json"}


def register(state_path, output):
    from tools.goal38_candidate_causal_features import feature_rows

    state = read(state_path)
    fit = read(checked(state["comparison"]))
    reviewed = read(checked(state["independent_review"]))
    original = read(checked(fit["registration"]))
    require(reviewed["status"] == "verified_descriptive_prototype" and reviewed["comparison"] == state["comparison"]
            and original["config"] == CONFIG and original["arms"] == list(ARMS)
            and original["features"] == list(FEATURES), "Use the exact independently reviewed protected reporting model")
    tasks = {}
    for task, name in REVIEWS.items():
        review_ref = bind(GOAL_WORK / name)
        review = read(checked(review_ref))
        scored = read(checked(review["score"]))
        bank = read(checked(review["bank"]))
        protected = fit["results"][task]["result"]
        reference = read(checked(protected))
        require(review["status"] == "verified" and review["task"] == scored["task"] == bank["task"] == task
                and scored["bank"] == review["bank"] and scored["status"] == "scored_descriptive"
                and scored["arms"]["candidate"]["status"] == "converged" and bank["status"] == "verified"
                and bank["native_data_paths"] == bank["paired_baseline_paths"] == TASKS[task]
                and bank["native_repetitions_per_image"] == 1
                and scored["margins"] == original["tasks"][task]["norm"]
                and reference["original_observations"] == 20 * TASKS[task],
                "Exact candidate and protected matched R0 archives required")
        tasks[task] = dict(native_bank=review["bank"], candidate_score=review["score"], candidate_review=review_ref,
                           protected_reporting=protected, margins=scored["margins"])
    return save_new(output, dict(schema=SCHEMA, status="registered_before_matched_composition_fit",
        goal=state["goal"], protected_review=state["independent_review"], prior_fitter=original["source"],
        adapter=bind(feature_rows.__code__.co_filename), source=bind(__file__), trials=original["trials"], tasks=tasks,
        config=CONFIG, reporting_features=FEATURES, reporting_arms=ARMS,
        continuous_report="Exact same fitted time and numeric confidence observer for each existing candidate and protected circuit.",
        comparison="Identical shared reporting family on both connectors, along with raw native choice and no-image controls.",
        raw_choices_retained=True, same_cohort_full_corpus_only=True, held_outcomes_used=False,
        new_native_repeats=0, final_R10=False, recorded_at=now()))


def replay(arm, features, noise, unique, codes, target, endpoints, weights, offset, scale):
    data = features[unique, :1] if arm == ARMS[0] else features[unique]
    probabilities = predict_report_probabilities(data.reshape(len(data), -1), noise, weights, offset, scale)
    k = target.k
    matrix = np.zeros((len(endpoints), k + 2))
    matrix[unique, :k] = probabilities
    for index, row in enumerate(endpoints):
        if not unique[index]:
            matrix[index, k + int(not row["tie"])] = 1
    return probabilities, np.stack([matrix[codes == cell].mean(0) for cell in range(len(target.groups))]), matrix


def task_run(task, spec, human, folder):
    from tools.goal38_candidate_causal_features import feature_rows

    clock = time.thread_time()
    with reserve(WORK / "cpu_fit_slots", timeout=30):
        native, features, unique = feature_rows(spec["native_bank"], task)
        k = int(task[0])
        n = TASKS[task]
        require(len(native) == n and len(human) == 20*n and features.shape == (n, len(FEATURES), k),
                "Every original participant and actual native stimulus is required")
        target = make_target(human, k, norms=spec["margins"])
        fractions = observed(human, native, k)
        groups = {cell: j for j, cell in enumerate(target.groups)}
        codes = np.array([groups[row["noise_level"], row["label"]] for row in native])
        sizes = np.bincount(codes, minlength=len(groups))
        require(np.all(sizes == 36), "Presented class/noise support differs")
        physical = make_native(native, k)
        fixed = physical.matrix.copy()
        fixed[:, :k] = 0
        registered = read(checked(spec["candidate_score"]))["arms"]
        raw = registered["candidate"]
        protected = read(checked(spec["protected_reporting"]))
        current = score(target, physical, raw["observation_fit"])
        original = dict(choice_only(target, physical.matrix), **{key: current[key] for key in CONTINUOUS})
        require(all(np.isclose(value, raw["metrics"][key], rtol=0, atol=1e-12) for key, value in original.items())
                and np.allclose(physical.matrix, raw["response_matrix"], rtol=0, atol=1e-13),
                "Existing raw native choice and observation fits failed reproduction")

        noise = np.array([row["noise_level"] for row in native])[unique]
        saved = dict(features=features, valid_paths=unique, group_codes=codes, raw_choice=physical.matrix,
                     native_choice=np.array([row["choice"] for row in native]), native_tie=np.array([row["tie"] for row in native]),
                     native_timeout=np.array([row["timeout"] for row in native]), image_indices=np.array([row["index"] for row in native]))
        arms = {}
        for arm in ARMS:
            matrix_input, offset, scale = design(features[unique], noise, arm)
            p, m, w, fit = fit_report(matrix_input, fractions[unique], codes[unique], sizes, fixed, target,
                                      spec["margins"], CONFIG)
            again, rebuilt, distribution = replay(arm, features, noise, unique, codes, target, native, w, offset, scale)
            require(np.allclose(p, again, atol=1e-13, rtol=0) and np.allclose(m, rebuilt, atol=1e-13, rtol=0)
                    and np.allclose(m[:, k:], physical.matrix[:, k:], atol=1e-13, rtol=0),
                    "Independent report probabilities or native omissions changed")
            choice = choice_only(target, m)
            independent = accuracy_distance(target.matrix, rebuilt, [cell[1] for cell in target.groups])
            require(all(np.isclose(value, choice[key], rtol=0, atol=1e-12) for key, value in independent.items()),
                    "Independent choice metric arithmetic differs")
            measured = dict(choice, **{key: original[key] for key in CONTINUOUS})
            comparison = protected["arms"][arm]["metrics"]
            baseline = protected["arms"][arm]["joint"]
            margins = {key: measured[key] <= spec["margins"][name] for key, name in NORM_KEYS.items()}
            arms[arm] = dict(status="converged", fit=fit, metrics=measured, original_margins=margins,
                passes_all_margins=all(margins.values()), response_matrix=m.tolist(),
                joint=joint(measured, spec["margins"]), protected_same_reporter=comparison,
                protected_same_reporter_joint=baseline,
                candidate_minus_protected={key: measured[key] - comparison[key] for key in measured})
            saved.update({arm+"_weights": w, arm+"_offset": offset, arm+"_scale": scale,
                          arm+"_probabilities_given_unique": p, arm+"_full_response_distribution": distribution})

        rows = []
        preferred = ARMS[1]
        for j, cell in enumerate(current["curves"]):
            label = target.groups[j][1]
            rows.append(dict(task=task, noise_level=cell["noise_level"], label=label,
                human_accuracy=cell["human_accuracy"], actual_wang_accuracy=cell["model_accuracy"],
                candidate_report_accuracy=arms[preferred]["response_matrix"][j][label],
                protected_report_accuracy=protected["arms"][preferred]["response_matrix"][j][label],
                **{f"{side}_{key}": cell[side][key] for side in ("human", "model") for key in ("DT", "RT", "C")}))
        output = folder / (task + ".npz")
        np.savez_compressed(output, **saved)
        return dict(status="complete", task=task, original_observations=len(human), actual_paths=n,
                    actual_unique=int(unique.sum()), raw_native=original, raw_protected_R0=registered["protected_R0"]["metrics"],
                    arms=arms, curves=rows,
                    candidate_native_score=spec["candidate_score"], arrays=bind(output),
                    no_image=registered["noise_only"]["metrics"], process_seconds=time.thread_time()-clock)


def run(registration, folder):
    from tools.goal38_candidate_causal_features import feature_rows

    plan = read(checked(registration))
    require(plan["schema"] == SCHEMA and plan["source"] == bind(__file__) and plan["config"] == CONFIG
            and plan["adapter"] == bind(feature_rows.__code__.co_filename)
            and plan["reporting_arms"] == list(ARMS) and plan["reporting_features"] == list(FEATURES),
            "Exact prospective reporting configuration required")
    checked(plan["prior_fitter"])
    original = read_rows(checked(plan["trials"]))
    require(len(original) == 25200, "Complete original cohort required")
    folder = folder.resolve()
    require(folder.is_relative_to(GOAL_WORK.resolve()) and not folder.exists(), "Choose a fresh descriptive work directory")
    with state_lock(folder), threadpool_limits(limits=1):
        folder.mkdir()
        with ThreadPoolExecutor(max_workers=2) as workers:
            pending = {task: workers.submit(task_run, task, spec, [r for r in original if r["task"] == task], folder)
                       for task, spec in plan["tasks"].items()}
            results = {}
            for task, job in pending.items():
                try:
                    report = job.result()
                except Exception as exc:
                    report = dict(task=task, status="invalid_preserved", error=type(exc).__name__+": "+str(exc))
                path = folder / (task + ".json")
                write_json(path, report)
                results[task] = dict(status=report["status"], result=bind(path))
                print(json.dumps({task: results[task]}), flush=True)
        complete = all(value["status"] == "complete" for value in results.values())
        if complete:
            rows = [cell for value in results.values() for cell in read(checked(value["result"]))["curves"]]
            with (folder / "class_noise_curves.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        out = folder / "comparison.json"
        write_json(out, dict(schema=SCHEMA, status="complete" if complete else "invalid_preserved",
            registration=registration, results=results, observations=25200, native_repeats_per_stimulus=1,
            learned_class_shared_connector_in_native_model=True, choice_layer_separate_from_raw_wang=True,
            original_held_pipeline_changed=False, model_promoted=False, final_R10=False, goal_complete=False,
            recorded_at=now()))
    return bind(out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prepare = stages.add_parser("register")
    prepare.add_argument("--state", type=Path, required=True)
    execute = stages.add_parser("run")
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--sha256", required=True)
    for sub in (prepare, execute):
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "register":
        print(register(args.state.resolve(), args.output.resolve()))
    else:
        print(run(dict(path=str(args.registration.resolve()), sha256=args.sha256), args.output))
