"""Fit a conservative shared t6 cutoff with every fitting source group protected."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal44_k4_t6_first_bin_capacity as capacity
from tools.audit_goal44_k4_deadline import bound,read,reference,require
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PLAN = capacity.PLAN.with_name("K4_t6_group_protected_gate_registration_01.json")
OUT = capacity.OUT.with_name("K4_t6_group_protected_gate_01.json")
CAPACITY_SHA = "e658607d8850eac0e91ad1545b10a69d5df0341714233a635fa2023e5ea27922"


def plan():
    report = reference(capacity.OUT)
    require(report["sha256"]==CAPACITY_SHA,"Exact full threshold capacity assessment required")
    assessed = read(bound(report))
    require(assessed["capacity"]["normalized_gap"]["all_group_strict_guarded"]>0
            and not assessed["outer_held_outcomes_read"]
            and not assessed["absolute_grouped"]["qualified_for_paired_native_confirmation"],
            "This test requires available exact cutoff capacity and failed prior selection")
    return dict(schema="goal44_K4_t6_group_protected_gate_v1",status="locked_before_group_protected_selection",
                source=reference(Path(__file__)), prior=report, capacity_registration=assessed["registration"],
                helpers=[reference(Path(p.__file__)) for p in (capacity,capacity.old)],
                cue="Only the original normalized first-bin W0 gap. Silent first bins keep W0. Timing uses the "
                    "original precomputed bin availability at 50 ms. No new feature, no late input, no label at use.",
                fit="For each evaluation group, use only the other two source groups, as before. Search the "
                    "same fitting-group deciles in increasing order. Take the first cutoff with both pooled "
                    "fitting endpoints strictly better and with all original choice/easy guards passing separately "
                    "in each fitting group and pooled. If none, retain W0 in that evaluation group. "
                    "This chooses the least extensive admissible intervention, rather than optimizing aggregate loss.",
                advancement="Keep the same pooled and group evaluation protections; require both pooled endpoint "
                            "improvements. If qualified, refit this same rule on all ownTRAIN groups and lock its "
                            "single cutoff. This diagnostic still needs new independently measured native repeat(s), "
                            "matched observers and later outer validation.",
                limitation="One predeclared adaptive correction motivated by the frozen previous threshold failure. "
                           "t6 already used this ownTRAIN and archived outcomes supply one repeat. No held outcomes.")


def choose(cue,data,fit):
    source_groups = data["groups"]
    groups = [fit & (source_groups==g) for g in sorted(set(source_groups[fit]))]
    require(len(groups)>=2 and all(mask.any() for mask in groups),"Need separate fitting source groups")
    eligible = np.isfinite(cue)
    cuts = np.unique(np.quantile(cue[fit&eligible],capacity.old.QUANTILES))
    for cutoff in cuts:
        switch = cue<=cutoff
        y = np.where(switch,data["t6"],data["reference"])
        pooled = capacity.inspect(fit,y,data)
        if (pooled["all_choice_guards"] and capacity.both_improve(pooled)
                and all(capacity.inspect(mask,y,data)["all_choice_guards"] for mask in groups)):
            return float(cutoff),y,pooled
    y = data["reference"]
    return None,y,capacity.inspect(fit,y,data)


def run(digest):
    cpu,wall = process_time(),perf_counter()
    ref = reference(PLAN)
    lock = read(PLAN)
    require(ref["sha256"]==digest and not OUT.exists()
            and {k:v for k,v in lock.items() if k!="recorded_at"}==plan(),"Exact new test registration required")
    ancestry = read(bound(lock["capacity_registration"]))
    cues,data = capacity.load_aligned(ancestry)
    cue = cues["normalized_gap"]
    baseline = data["reference"]
    predicted = np.empty_like(baseline)
    reports = []
    for g in sorted(set(data["groups"])):
        eval_ = data["groups"]==g
        fit = ~eval_
        require(not set(data["sources"][eval_]) & set(data["sources"][fit]),"Source leakage")
        cutoff,y,training = choose(cue,data,fit)
        predicted[eval_] = y[eval_]
        reports.append(dict(group=int(g),fitted_cutoff=cutoff,training=training,
                            assessment=capacity.inspect(eval_,y,data),
                            changed_assessment_responses=int((y[eval_]!=baseline[eval_]).sum())))
    all_rows = np.ones(len(cue),dtype=bool)
    pooled = capacity.inspect(all_rows,predicted,data)
    qualified = (pooled["all_choice_guards"] and capacity.both_improve(pooled)
                 and all(g["assessment"]["all_choice_guards"] for g in reports))
    final_lock = None
    if qualified:
        cutoff,full,assessment = choose(cue,data,all_rows)
        require(cutoff is not None,"Grouped pass without a train-only final cutoff requires review")
        final_lock = dict(cutoff=cutoff, ownTRAIN=assessment,
                          changed_responses=int((full!=baseline).sum()),native_repeat_verification_required=True)
    result = dict(schema="goal44_K4_t6_group_protected_gate_result_v1",status="verified_adaptive_grouped_R1_replay",
                  registration=ref,images=len(cue),pooled=pooled,groups=reports,
                  qualified_for_new_native_confirmation=qualified,selected_final_ownTRAIN_cutoff=final_lock,
                  changed_responses=int((predicted!=baseline).sum()),outer_held_outcomes_read=False,
                  new_native_paths=0,human_fit_accepted=False,goal_complete=False,
                  actual_process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall)
    save_new(OUT,result)
    return dict(report=reference(OUT),qualified=qualified,pooled=pooled,final=final_lock,
                cutoffs=[g["fitted_cutoff"] for g in reports],changed=result["changed_responses"])


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    sub.add_parser("register")
    sub.add_parser("audit").add_argument("--sha256",required=True)
    args = cli.parse_args()
    print(save_new(PLAN,dict(**plan(),recorded_at=now())) if args.action=="register" else run(args.sha256))

