"""Replay a sealed Goal38 descriptive score without fitting or model selection."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import json
from math import log2
from pathlib import Path

from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.score_goal38_descriptive_native import (
    BANK_SCHEMA, CHOICE_GUARDS, NORM_KEYS, SCOPE, TOL, checked, endpoints, fixed_score,
    make_native, make_target, new_path, read_rows, require, simple_rows,
)


def probabilities(rows, groups, k):
    counts = {group: [0]*(k+2) for group in groups}
    for row in rows:
        label = row["choice"]
        if label < 0:
            require(bool(row["tie"]) != bool(row["timeout"]), "Unclassified native nonresponse")
            label = k if row["tie"] else k+1
        require(0 <= label < k+2, "Invalid response class")
        counts[(row["noise_level"], row["label"])][label] += 1
    require(len({sum(values) for values in counts.values()}) == 1 and sum(next(iter(counts.values()))) > 0,
            "Full corpus must have balanced class/noise response support")
    return [[n/sum(counts[group]) for n in counts[group]] for group in groups]


def choice_error(human, simulated, groups, k):
    def pair(p, q):
        return (p*log2(2*p/(p+q)) if p else 0.) + (q*log2(2*q/(p+q)) if q else 0.)

    n = len(groups)
    values = dict(choice_jsd=sum(sum(pair(p,q) for p,q in zip(h,m))/2 for h,m in zip(human,simulated))/n,
        accuracy_mae=sum(abs(h[c]-m[c]) for h,m,(_,c) in zip(human,simulated,groups))/n,
        max_response_bias=max(abs(sum(h[i]-m[i] for h,m in zip(human,simulated))/n) for i in range(k)),
        tie_fraction=sum(m[k] for m in simulated)/n, timeout_fraction=sum(m[k+1] for m in simulated)/n)
    return {key:float(value) for key,value in values.items()}


def same(p, q):
    return (p is None and q is None) or (p is not None and q is not None and abs(p-q) < 1e-10)


def total(metrics, norms):
    normalized = [metrics.get(key) for key in NORM_KEYS]
    if any(value is None for value in normalized):
        return None
    choice, accuracy, dt, rt, confidence = [value/norms[metric] for value,metric in zip(normalized,NORM_KEYS.values())]
    return (choice+accuracy+dt+rt+2*confidence)/6


def run(score_path, score_sha256, output):
    require(sha(score_path) == score_sha256, "Use the exact score receipt")
    score = read(score_path)
    require(score["schema"] == "goal38_descriptive_native_score_v1" and score["scope"] == SCOPE
            and score["held_generalization_established"] is False, "Exact descriptive score required")
    bank, lock = (read(checked(score[key])) for key in ("bank", "registration"))
    task = score["task"]
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified" and bank["task"] == task,
            "Only the exact verified native bank may be reviewed")
    spec = lock["tasks"][task]
    count, k = spec["images"], int(task[0])
    metrics, review = {}, dict()
    if score["status"] == "native_control_infeasible":
        require(bank["readout_eligible"] is False and bank["native_data_paths"] == score["new_observer_fits"] == 0,
                "Nominal technical control failure cannot yield behavioral data")
        review.update(native_paths=0, descriptive_accepted=False, failure="native_control_infeasible")
    else:
        require(bank["readout_eligible"] and bank["native_data_paths"] == count == score["native_paths_per_arm"],
                "Require all paired native paths")
        candidate = endpoints(bank["candidate_endpoint"], task, set(range(count)))
        protected = endpoints(bank["protected_endpoint"], task, set(range(count)))
        require(protected == endpoints(spec["reference"], task, set(range(count))) and all(
            row["paired_baseline_native_path"] == protected[i]["physical_native_path"]
            and all(row[key] == protected[i][key] for key in ("index", "slot", "native_seed", "source_id", "label", "noise_level"))
            for i,row in candidate.items()), "Paired reference provenance differs")
        original = read_rows(checked(lock["trials"]))
        human = [row for row in original if row["task"] == task]
        target = make_target(human, k, norms=spec["norms"])
        subject_trial_counts = Counter(row["subject_id"] for row in human)
        require(len(original) == 25200 and len(human) == len(target.rows) == score["original_observations"]
                and len(subject_trial_counts) == 20 and set(subject_trial_counts.values()) == {count},
                "Require every original participant and stimulus")
        arms = dict(candidate=list(candidate.values()), protected_R0=list(protected.values()), simple=simple_rows(spec,candidate))
        for name, rows in arms.items():
            matrix = probabilities(rows, target.groups, k)
            values = choice_error(target.matrix, matrix, target.groups, k)
            saved = score["arms"][name]
            require(all(same(val,saved["choice_only"][key]) for key,val in values.items()), "Independent response counts differ")
            if saved["observation_fit"]["status"] == "converged":
                replay = fixed_score(target, make_native(rows,k), saved["observation_fit"])
                require(replay["curves"] == saved["curves"], "Frozen observer replay differs")
                values.update({key:replay[key] for key in ("DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")})
                require(all(same(val,saved["metrics"][key]) for key,val in values.items()), "Endpoint metrics differ")
            require(same(total(values,spec["norms"]),saved["joint_with_original_choice_accuracy_weights"]), "Joint score differs")
            metrics[name] = values
        matrix, means = [], {key:[] for key in ("DT", "RT", "C")}
        for noise,label in target.groups:
            same_noise = [i for i,(n,_) in enumerate(target.groups) if n == noise]
            matrix.append([sum(target.matrix[i][r] for i in same_noise)/k for r in range(k+2)])
            for key in means:
                means[key].append(sum(target.means[key][i] for i in same_noise)/k)
        values = choice_error(target.matrix,matrix,target.groups,k)
        for key, metric in zip(means, ("DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")):
            values[metric] = float(sum(abs(p-q) for p,q in zip(means[key],target.means[key]))/len(target.groups))
        control = score["arms"]["noise_only"]
        require(all(same(val,control["metrics"][key]) for key,val in values.items()) and
                same(total(values,spec["norms"]),control["joint_with_original_choice_accuracy_weights"]),
                "No-image control replay differs")
        metrics["noise_only"] = values
        new, old = metrics["candidate"], metrics["protected_R0"]
        guards = {key:new[key] <= old[key]+TOL for key in CHOICE_GUARDS}
        within = {key:(new[key] <= spec["norms"][norm] if key in new and new[key] is not None else None)
                  for key,norm in NORM_KEYS.items()}
        totals = {name:total(values,spec["norms"]) for name,values in metrics.items()}
        primary = totals["candidate"]
        gains = {name:primary is not None and val is not None and primary < val-TOL
                 for name,val in totals.items() if name != "candidate"}
        require(guards == score["protected_R0_nonworse_choice"] and within == score["candidate_within_original_margins"]
                and gains == score["joint_better_than"]
                and bool(all(guards.values()) and all(within.values()) and all(gains.values())) == score["descriptive_accepted"],
                "Acceptance guard replay differs")
        changed = sum((row["choice"],row["tie"],row["timeout"]) !=
                      (protected[i]["choice"],protected[i]["tie"],protected[i]["timeout"]) for i,row in candidate.items())
        require(changed == score["changed_choice_states"], "Changed native response count differs")
        review.update(native_paths=count, participants=20, human_observations=len(human), changed_choice_states=changed,
                      separate_margins=within, choice_guards=guards, joint_score=totals, joint_better_than=gains,
                      descriptive_accepted=score["descriptive_accepted"])
    output = new_path(output)
    with state_lock(output):
        require(not output.exists(), "Preserve the first review")
        write_json(output, dict(schema="goal38_descriptive_native_score_review_v1", status="verified", task=task, scope=SCOPE,
            source=bind(__file__), score=bind(score_path), bank=score["bank"], metrics=metrics, **review,
            created_at=datetime.now(timezone.utc).isoformat(), new_fits=0, new_native_paths=0, held_generalization_established=False))
    return bind(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--score-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.score,args.score_sha256,args.output)))


if __name__ == "__main__":
    main()
