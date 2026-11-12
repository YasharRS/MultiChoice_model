"""Screen one causal first-bin connector switch on paired archived K4 native outcomes."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal40_k4_reservoir_input_scope as sensory
from tools import audit_goal44_k4_deadline as prior
from tools import audit_goal44_k4_t6_source_stability as stability
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PLAN = prior.PLAN.with_name("K4_t6_first_bin_switch_registration_01.json")
OUT = prior.RESULT.with_name("K4_t6_first_bin_switch_01.json")
STABILITY_SHA = "88d0a29d556393d0e8db6fb505dc5a9e609fbbefab20414df2caa76b835ae701"
QUANTILES = np.arange(1, 10)/10.
TOL = 1e-12


def plan():
    source = prior.reference(stability.OUT)
    prior.require(source["sha256"] == STABILITY_SHA, "Use the exact preserved t6 source-stability review")
    result = prior.read(prior.bound(source))
    prior.require(result["held_outcomes_read"] is False and result["support"]["changed_previously_correct_easy"]>0
                  and result["support"]["such_options_observed_in_humans"]>0,
                  "Need both measured opportunity and easy tradeoff")
    predecessor = prior.read(prior.bound(result["registration"]))
    location, digest = sensory.FILES["visual_inspection"]
    inspection = prior.reference(location)
    prior.require(inspection["sha256"]==digest, "Exact W0 evidence required")
    return dict(schema="goal44_K4_t6_first_bin_switch_v1", status="locked_before_switch_scoring",
                source=prior.reference(Path(__file__)), prior=source, prior_registration=result["registration"],
                helper_sources=[prior.reference(Path(m.__file__)) for m in (stability,prior,sensory)],
                inspection=inspection, inputs=predecessor["inputs"], ownTRAIN_targets=predecessor["ownTRAIN_targets"],
                quantiles=QUANTILES.tolist(),
                rule="At initial sensory schedule availability, use only original W0 bin 1. Gate on "
                     "(largest minus runner-up) divided by the sum. A silent original bin always retains W0. "
                     "For an active bin at or below one global threshold, select t6 for the full trial. "
                     "Both arms were actually simulated using matched stimuli and streams and the same circuit. "
                     "No later bin, visual label, stimulus noise, human label or native response is used at application.",
                clock="Use only the first precomputed visual-feature bin already available when the original input "
                      "program begins at 50 ms. This assumes the same model sensory scheduling convention as W0; "
                      "it makes no claim about the experiment presentation duration or a streaming SNN.",
                fitting="Each of three original source groups held aside within source_0 ownTRAIN in turn. "
                        "Threshold candidates are fixed complementary-TRAIN ambiguity deciles plus W0. "
                        "Fit one cutoff by actual JSD and accuracy MAE scaled by original margins. "
                        "Require both choice endpoints, bias, ties and omissions nonworse, and no loss of "
                        "any originally correct easy choice in fit. Prefer fewer selected cases at objective ties. "
                        "Do not read original outer held outcomes or score time/confidence for this routing assay.",
                promotion="Require pooled JSD and accuracy improvement, all choice guards in every evaluation "
                          "group and no loss of an originally correct easy choice. This adaptive R1 screen "
                          "would at most qualify a paired native confirmation, not human-fit acceptance.",
                prior_feature_look="Only target-free support and diversity of the first-bin ambiguity were checked.")


def score(indices, labels, noise, target, responses):
    model = np.eye(6)[responses]
    conditions = [(indices & (labels == label) & (noise == n)) for n,label in prior.GROUPS]
    prior.require(all(mask.any() for mask in conditions), "Original balanced class/noise support required")
    return prior.metrics(np.stack([target[mask].mean(axis=0) for mask in conditions]),
                         np.stack([model[mask].mean(axis=0) for mask in conditions]))


def check(indices, labels, noise, target, reference, proposed):
    a,b = [score(indices,labels,noise,target,arm) for arm in (reference,proposed)]
    easy = indices & (noise<=.74) & (reference==labels)
    loss = int((easy & (proposed!=labels)).sum())
    return dict(reference=a,candidate=b,loss_of_easy_correct=loss,
                all_choice_guards=all(b[k]<=a[k]+TOL for k in a) and loss==0)


def run(digest):
    cpu, wall = process_time(), perf_counter()
    ref = prior.reference(PLAN)
    lock = prior.read(PLAN)
    prior.require(ref["sha256"]==digest and not OUT.exists() and
                  {k:v for k,v in lock.items() if k!="recorded_at"}==plan(),"Exact locked first-bin screen required")
    inputs = lock["inputs"]
    protocol = prior.read(prior.bound(inputs["protocol"]))
    fold = protocol["tasks"]["4class"]["folds"]["source"][0]
    train = set(fold["train_ids"])
    inspection = prior.read(prior.bound(lock["inspection"]))
    frozen,_,samples,idx,ticks = sensory.frozen_inputs(inspection,protocol)
    prior.require(ticks[:2].tolist()==[500,833] and len(idx)==560, "Original bin availability changed")
    head = frozen[idx,0]
    rank = np.sort(head,axis=1)
    total = head.sum(axis=1)
    gap = np.divide(rank[:,-1]-rank[:,-2],total,out=np.full(len(idx),np.inf),where=total>0)
    positive = np.isfinite(gap)
    prior.require(np.isfinite(head).all() and np.all(head>=0.) and positive.any(), "Invalid initial option evidence")
    # Verify cue independence from every later sensory feature without writing a copy of the full program.
    altered = frozen[idx[:3]].copy()
    altered[:,1:] = 0.
    np.testing.assert_array_equal(altered[:,0],head[:3])
    arms = {k:prior.load_endpoints(v,train) for k,v in inputs["endpoints"].items()}
    rows = arms["W0"]
    prior.require(set(idx)==rows.keys()==arms["t6"].keys() and
                  all(all(rows[i][field]==arms["t6"][i][field] for field in prior.PHYSICAL_FIELDS) for i in idx),
                  "Exact matched native streams required")
    for i in idx:
        prior.require(all(samples[i][k]==rows[i][k] for k in ("source_id","label","noise_level")),
                      "Visual and native image binding changed")
    ref = np.array([stability.response(rows[i]) for i in idx])
    replay = prior.read(prior.bound(prior.read(prior.bound(lock["prior"]))["registration"]))["deadline"]
    accepted = prior.read(prior.bound(replay))
    fallback = {r["index"]:prior.CLASSES.index(r["fallback_choice"])
                for r in accepted["arms"]["t6"]["replay"] if r["fallback_choice"] is not None}
    t6 = np.array([fallback.get(i,stability.response(arms["t6"][i])) for i in idx])
    labels = np.array([rows[i]["label"] for i in idx])
    noise = np.array([rows[i]["noise_level"] for i in idx])
    sources = [rows[i]["source_id"] for i in idx]
    assign = stability.grouped.inner_assignment([dict(source_id=s,true_label_vision=int(c)) for s,c in
                                                zip(sources,labels,strict=True)], "source",4)
    groups = np.array([assign[s] for s in sources])
    with np.load(prior.bound(lock["ownTRAIN_targets"]),allow_pickle=False) as arrays:
        full = arrays["full"]
    np.testing.assert_array_equal(np.flatnonzero(full.sum(1)),idx)
    target = np.pad(full[idx]*560,((0,0),(0,2)))
    np.testing.assert_allclose(target.sum(1),1.,rtol=0.,atol=1e-11)
    all_rows = np.ones(len(idx),dtype=bool)
    for arm,response in (("W0",ref),("t6",t6)):
        reproduced = score(all_rows,labels,noise,target,response)
        prior.require(all(abs(v-accepted["arms"][arm]["with_fallback"][k])<=TOL for k,v in reproduced.items()),
                      "Pooled archive score failed independent replay")
    out = np.empty_like(ref)
    reports = []
    margins = fold["human_human_margins"]
    for group in sorted(set(groups)):
        fit = groups!=group
        eval_ = ~fit
        prior.require(not set(np.array(sources)[fit]) & set(np.array(sources)[eval_]), "Source leakage")
        candidates = []
        thresholds = np.r_[-1., np.unique(np.quantile(gap[fit&positive],QUANTILES))]
        for cutoff in thresholds:
            choose = gap<=cutoff
            prediction = np.where(choose,t6,ref)
            review = check(fit,labels,noise,target,ref,prediction)
            if not review["all_choice_guards"]:
                continue
            a = review["candidate"]
            objective = .5*(a["choice_jsd"]/margins["choice_jsd"]+a["accuracy_mae"]/margins["accuracy"])
            candidates.append((round(objective,12),int((choose&fit).sum()),float(cutoff),prediction))
        _,selected,cutoff,prediction = min(candidates,key=lambda x:x[:3])
        out[eval_] = prediction[eval_]
        report = check(eval_,labels,noise,target,ref,prediction)
        reports.append(dict(group=int(group),cutoff=cutoff,train_selected=selected,
                            assessment_selected=int(((gap<=cutoff)&eval_).sum()),evaluation=report))
    pooled = check(all_rows,labels,noise,target,ref,out)
    qualified = (pooled["all_choice_guards"] and
                 all(pooled["candidate"][k]<pooled["reference"][k]-TOL for k in ("choice_jsd","accuracy_mae"))
                 and all(x["evaluation"]["all_choice_guards"] for x in reports))
    result = dict(schema="goal44_K4_t6_first_bin_switch_result_v1",status="verified_grouped_actual_R1_reuse",
                  registration=prior.reference(PLAN),pool=pooled,groups=reports,positive_first_bin=int(positive.sum()),
                  switched_native_choices=int((out!=ref).sum()),qualified_for_paired_native_confirmation=qualified,
                  fits_or_thresholds_used_outer_held_outcomes=False,new_native_paths=0,new_remote_jobs=0,
                  time_and_confidence_unscored=True,human_fit_accepted=False,
                  actual_process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall)
    save_new(OUT,result)
    return dict(report=prior.reference(OUT),qualified=qualified,pool=pooled,
                group_cutoffs=[r["cutoff"] for r in reports],switches=result["switched_native_choices"])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("register")
    sub.add_parser("audit").add_argument("--sha256",required=True)
    args=parser.parse_args()
    print(save_new(PLAN,dict(**plan(),recorded_at=now())) if args.action=="register" else run(args.sha256))

