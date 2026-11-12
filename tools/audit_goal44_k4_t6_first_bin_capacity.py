"""Audit all outcome breakpoints of the K4 first-bin switch and test one absolute cue."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal44_k4_t6_first_bin_switch as old
from tools import audit_goal44_k4_t6_source_stability as stability
from tools.audit_goal44_k4_deadline import bound, load_endpoints, read, reference, require
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PLAN = old.PLAN.with_name("K4_t6_first_bin_capacity_registration_01.json")
OUT = old.OUT.with_name("K4_t6_first_bin_capacity_01.json")
OLD_SHA = "feb5aec9ea8d19b60c97164841fdc7cf155305f737ccbf2b56424ba403950c31"


def plan():
    previous = reference(old.OUT)
    require(previous["sha256"] == OLD_SHA, "Use the exact previous first-bin assessment")
    previous_result = read(bound(previous))
    require(not previous_result["fits_or_thresholds_used_outer_held_outcomes"]
            and not previous_result["qualified_for_paired_native_confirmation"],
            "Prior grouped rejection required")
    return dict(schema="goal44_K4_t6_first_bin_capacity_v1", status="locked_before_capacity_and_absolute_cue",
                source=reference(Path(__file__)), old_result=previous,
                prior_registration=previous_result["registration"],
                helpers=[reference(Path(p.__file__)) for p in (old,stability,old.sensory,old.prior)],
                capacity="All distinct low-cutoff R1 response patterns, evaluated at first-bin cues of the "
                         "images whose archived W0 and t6 outcomes differ. This simultaneous source-group "
                         "feasibility audit can read all inner group results and cannot select a deployable cutoff.",
                grouped_correction="One prospective replacement cue, the top-two W0 first-bin rate difference "
                                   "in Hz, tests whether dividing by total discarded useful evidence strength. "
                                   "The original normalized gap is independently replayed as the control. Same "
                                   "deciles, source splits, W0-only null, acceptance guards and objective as before.",
                protection="Both pooled choice JSD and accuracy MAE must improve, with no worse bias, ties, "
                           "omissions or lost originally correct easy choice pooled or in any evaluation group. "
                           "Silent first bins keep W0. Thresholds use only complementary source groups for fitting.",
                deployment_scope="Label-blind first precomputed schedule bin only. The original model scheduling "
                                 "convention makes it available at modeled onset. t6 was already selected on "
                                 "this outer ownTRAIN, so results are adaptive diagnostics. No held outcomes, "
                                 "new neural paths or time/confidence assessment.")


def load_aligned(lock):
    ancestor = read(bound(lock["prior_registration"]))
    inputs = ancestor["inputs"]
    protocol = read(bound(inputs["protocol"]))
    fold = protocol["tasks"]["4class"]["folds"]["source"][0]
    frozen,gain,samples,idx,ticks = old.sensory.frozen_inputs(read(bound(ancestor["inspection"])),protocol)
    require(len(idx)==560 and ticks[:2].tolist()==[500,833] and gain==283.06957658674565,
            "Wrong original first-bin schedule")
    train = set(fold["train_ids"])
    rows = {arm:load_endpoints(ref,train) for arm,ref in inputs["endpoints"].items()}
    center,t6 = rows["W0"],rows["t6"]
    require(set(idx)==center.keys()==t6.keys(), "Wrong matched image support")
    for i in idx:
        require(all(samples[i][k]==center[i][k] for k in ("source_id","label","noise_level"))
                and all(center[i][k]==t6[i][k] for k in old.prior.PHYSICAL_FIELDS),
                "Wrong visual row or paired physical stream")
    prior_review = read(bound(ancestor["prior"]))
    old_deadline = read(bound(read(bound(prior_review["registration"]))["deadline"]))
    fallback = {r["index"]:old.prior.CLASSES.index(r["fallback_choice"])
                for r in old_deadline["arms"]["t6"]["replay"] if r["fallback_choice"] is not None}
    reference_choice = np.array([stability.response(center[i]) for i in idx])
    candidate_choice = np.array([fallback.get(i,stability.response(t6[i])) for i in idx])
    labels = np.array([center[i]["label"] for i in idx])
    noise = np.array([center[i]["noise_level"] for i in idx])
    sources = np.array([center[i]["source_id"] for i in idx])
    assignment = stability.grouped.inner_assignment([dict(source_id=str(s),true_label_vision=int(c))
                                                     for s,c in zip(sources,labels,strict=True)],"source",4)
    groups = np.array([assignment[s] for s in sources])
    require(len(assignment)==112 and set(groups)=={0,1,2}, "Wrong original source grouping")
    with np.load(bound(ancestor["ownTRAIN_targets"]),allow_pickle=False) as arrays:
        full = arrays["full"]
    require(full.shape==(720,4), "Wrong target shape")
    np.testing.assert_array_equal(np.flatnonzero(full.sum(axis=1)),idx)
    target = np.pad(full[idx]*560,((0,0),(0,2)))
    np.testing.assert_allclose(target.sum(1),1.,rtol=0.,atol=1e-11)

    first = frozen[idx,0]
    ordered = np.sort(first,axis=1)
    total = first.sum(axis=1)
    difference = ordered[:,-1]-ordered[:,-2]
    active = total>0.
    relative = np.divide(difference,total,out=np.full(len(idx),np.inf),where=active)
    absolute = np.where(active,difference*gain,np.inf)
    require(np.isfinite(first).all() and np.all(first>=0.) and int(active.sum())==389,
            "Original evidence or first-bin activation differs")
    data = dict(labels=labels,noise=noise,target=target,reference=reference_choice,t6=candidate_choice,
                groups=groups,sources=sources,margins=fold["human_human_margins"])
    return {"normalized_gap":relative,"absolute_gap_hz":absolute},data


def inspect(indices, proposed, data):
    return old.check(indices,data["labels"],data["noise"],data["target"],data["reference"],proposed)


def both_improve(review):
    return all(review["candidate"][k] < review["reference"][k]-old.TOL for k in ("choice_jsd","accuracy_mae"))


def cutoff_capacity(cue,data):
    changed = (data["reference"]!=data["t6"]) & np.isfinite(cue)
    cuts = np.r_[-1.,np.unique(cue[changed])]
    all_rows = np.ones(len(cue),dtype=bool)
    groups = [data["groups"]==g for g in sorted(set(data["groups"]))]
    counts = dict(distinct_response_patterns=len(cuts), switchable_observed_outcomes=int(changed.sum()),
                  pooled_choice_improvements=0, pooled_strict_guarded=0, all_group_strict_guarded=0)
    best = None
    for cutoff in cuts:
        proposed = np.where(cue<=cutoff,data["t6"],data["reference"])
        pooled = inspect(all_rows,proposed,data)
        if not both_improve(pooled):
            continue
        counts["pooled_choice_improvements"] += 1
        if not pooled["all_choice_guards"]:
            continue
        counts["pooled_strict_guarded"] += 1
        group_checks = [inspect(mask,proposed,data) for mask in groups]
        if not all(report["all_choice_guards"] for report in group_checks):
            continue
        counts["all_group_strict_guarded"] += 1
        a = pooled["candidate"]
        objective = a["choice_jsd"]/data["margins"]["choice_jsd"]+a["accuracy_mae"]/data["margins"]["accuracy"]
        if best is None or objective < best["objective"]:
            best = dict(objective=objective, pooled=pooled,
                        switched_choices=int((proposed!=data["reference"]).sum()))
    return dict(**counts,optimistic_best_score=best)


def grouped_fit(cue,data):
    prediction = np.empty_like(data["reference"])
    reviews = []
    active = np.isfinite(cue)
    m = data["margins"]
    for g in sorted(set(data["groups"])):
        assess = data["groups"]==g
        train = ~assess
        require(not set(data["sources"][assess]) & set(data["sources"][train]), "Source leakage")
        candidates = []
        for cutoff in np.r_[-1.,np.unique(np.quantile(cue[train&active],old.QUANTILES))]:
            selected = cue<=cutoff
            responses = np.where(selected,data["t6"],data["reference"])
            fit = inspect(train,responses,data)
            if fit["all_choice_guards"]:
                a = fit["candidate"]
                loss = .5*(a["choice_jsd"]/m["choice_jsd"]+a["accuracy_mae"]/m["accuracy"])
                candidates.append((round(loss,12),int((selected&train).sum()),float(cutoff),responses))
        _,n,cutoff,selected_response = min(candidates,key=lambda row:row[:3])
        prediction[assess] = selected_response[assess]
        reviews.append(dict(group=int(g),cutoff=cutoff,train_selected=n,
                            assessment_selected=int(((cue<=cutoff)&assess).sum()),
                            evaluation=inspect(assess,selected_response,data)))
    pooled = inspect(np.ones(len(cue),dtype=bool),prediction,data)
    passed = (both_improve(pooled) and pooled["all_choice_guards"]
              and all(v["evaluation"]["all_choice_guards"] for v in reviews))
    return dict(pool=pooled,groups=reviews,qualified_for_paired_native_confirmation=passed,
                switched_native_choices=int((prediction!=data["reference"]).sum()))


def run(digest):
    cpu,wall = process_time(),perf_counter()
    registered = reference(PLAN)
    lock = read(PLAN)
    require(registered["sha256"]==digest and not OUT.exists()
            and {k:v for k,v in lock.items() if k!="recorded_at"}==plan(),"Exact prospective lock required")
    cues,data = load_aligned(lock)
    prior = read(bound(lock["old_result"]))
    control = grouped_fit(cues["normalized_gap"],data)
    require(all(control[k]==prior[k] for k in control),"Independently grouped old cutoff control did not replay")
    capacity = {name:cutoff_capacity(cue,data) for name,cue in cues.items()}
    new = grouped_fit(cues["absolute_gap_hz"],data)
    result = dict(schema="goal44_K4_t6_first_bin_capacity_result_v1",status="verified_ownTRAIN_threshold_audit",
                  registration=registered,images=len(data["labels"]),source_groups=len(set(data["groups"])),
                  normalized_gap_control_reproduced=True,capacity=capacity,absolute_grouped=new,
                  outer_held_outcomes_read=False,new_native_paths=0,new_remote_jobs=0,
                  time_confidence_fitted=False,human_fit_accepted=False,goal_complete=False,
                  actual_process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall)
    save_new(OUT,result)
    return dict(report=reference(OUT),capacity=capacity,absolute=new)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    sub.add_parser("register")
    sub.add_parser("audit").add_argument("--sha256",required=True)
    args = parser.parse_args()
    print(save_new(PLAN,dict(**plan(),recorded_at=now())) if args.action=="register" else run(args.sha256))

