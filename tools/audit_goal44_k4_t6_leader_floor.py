"""Screen one mass- and leader-contrast-preserving transfer around exact W0."""

from argparse import ArgumentParser
from itertools import permutations
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal40_k4_reservoir_input_scope as sensory
from tools import audit_goal44_k4_t6_paired_physical as paired
from tools import build_goal44_k4_t6_paired_repeat as build
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


WORK = build.WORK / "pooled_human_fit_20261112_v44"
RUN = build.WORK / "kaggle_parallel_vision/goal44-k4-t6-paired-20261112t095320z"
PLAN = WORK / "K4_t6_leader_floor_registration_01.json"
OUT = WORK / "K4_t6_leader_floor_01.json"
PHYSICAL_SHA = "43831dd33eee69f770a27b9286cf0d6b084535135d7d4c5995fd9ff331374f65"
FRACTION = .5
TOL = 1e-10
require, read, ref, bound = paired.require, paired.read, paired.ref, paired.bound


def plan():
    physical = ref(RUN/paired.OUTPUT)
    require(physical["sha256"]==PHYSICAL_SHA,"Exact paired physical diagnostic required")
    old = read(bound(physical))
    require(old["checked_selected_paths"]==156 and not old["held_outcomes_read"]
            and sum(v["became_timeout"] for v in old["changes"])==2
            and sum(v["lost_easy_correct"] for v in old["changes"])==2,
            "Need the exact observed failure phenotypes")
    prep = ref(RUN/"preparation.json")
    score = read(bound(old["paired_score"]))
    require(not score["qualified_paired_choice_confirmation"],"Must preserve the original scientific rejection")
    lock = read(bound(score["registration"]))
    return dict(schema="goal44_K4_t6_leader_floor_v1",status="locked_before_leader_floor_screen",
        source=ref(Path(__file__)),helper_sources=[ref(Path(m.__file__)) for m in (paired,build,sensory)],
        preparation=prep,physical=physical,paired_score=old["paired_score"],targets=lock["ownTRAIN_targets"],
        fraction=FRACTION,
        mechanism="For each selected image and each bin independently, give t6 the same total Hz as the actual W0 "
                  "bin, then use the largest fraction of that directional change that keeps the W0 leader at least "
                  "half its original runner-up gap ahead of every option. Leave W0 unchanged for ties, silent bins "
                  "or outside the original 78-image gate. No choice labels, human outcomes, noise metadata, "
                  "future bins or new learned weights enter the physical operator.",
        qualification="Technical: original per-bin total, all-zero inputs, permutation equivariance and first-bin "
                      "causality are exact to numerical tolerance. Mechanism: both observed omission cases must "
                      "recover at least half of the W0 native-chosen option's full-window gap and improve on actual "
                      "t6; both easy losses must recover at least half of the W0 native-chosen option's full-window "
                      "share that the matched-total t6 arm removed. Retain at least half of the positive "
                      "matched-total t6 dose-share gain for a human-preferred newly chosen option on at least two "
                      "distinct original source images. A physical pass may motivate one separate matched "
                      "full-Wang test; choices, timing and acceptance are unmeasured here.",
        human_scope="Use only the sealed per-image aggregate proportions of the original ownTRAIN source fold "
                    "after the rule is frozen, for physical validation of the already changed native options. "
                    "No response proportions enter schedules. No held or raw human rows.",
        prior_look="Known paired t6 failure and physical localization motivated this one adaptive screen; "
                   "the fixed half-gap rule was not evaluated before this registration.")


def mass_matched(base, candidate):
    total = base.sum(axis=-1,keepdims=True)
    new = candidate.sum(axis=-1,keepdims=True)
    scaled = np.divide(total,new,out=np.zeros_like(total),where=new>0.)*candidate
    return np.where(new>0.,scaled,base)


def transfer(base,candidate):
    """Interpolate as far as permitted by every leader-to-rival inequality."""
    base,candidate = (np.asarray(x,dtype=np.float64) for x in (base,candidate))
    require(base.shape==candidate.shape and base.shape[-1]==4 and
            all(np.isfinite(x).all() and (x>=0.).all() for x in (base,candidate)),
            "Aligned nonnegative four-option rates required")
    matched = mass_matched(base,candidate)
    lead = base.argmax(axis=-1)
    is_leader = np.eye(4,dtype=bool)[lead]
    gap = base.max(axis=-1,keepdims=True)-base
    min_gap = np.min(np.where(is_leader,np.inf,gap),axis=-1,keepdims=True)
    q_lead = np.take_along_axis(matched,lead[...,None],axis=-1)
    q_gap = q_lead-matched
    floor = FRACTION*min_gap
    threatened = (~is_leader) & (q_gap<floor)
    limit = np.divide(gap-floor,gap-q_gap,out=np.ones_like(gap),where=threatened)
    alpha = np.where(min_gap>0.,np.minimum(1.,limit.min(axis=-1,keepdims=True)),0.)
    require(np.isfinite(alpha).all() and np.all((alpha>=0.)&(alpha<=1.)),"Invalid transfer fraction")
    return base+alpha*(matched-base),alpha,matched


def verify(w0,t6,corrected,alpha):
    np.testing.assert_allclose(corrected.sum(axis=-1),w0.sum(axis=-1),rtol=1e-13,atol=TOL)
    require((corrected>=0.).all() and np.max(corrected)<10000.,
            "Valid native Bernoulli drive is required")
    leaders = w0.argmax(axis=-1)
    former = np.take_along_axis(w0,leaders[...,None],axis=-1)-w0
    latter = np.take_along_axis(corrected,leaders[...,None],axis=-1)-corrected
    others = ~np.eye(4,dtype=bool)[leaders]
    gap = np.min(np.where(others,former,np.inf),axis=-1)
    active = gap>0.
    require(np.all(np.min(np.where(others,latter,np.inf),axis=-1)[active]
                   >= FRACTION*gap[active]-TOL),"Prescribed floor violated")
    np.testing.assert_array_equal(corrected[~active],w0[~active])
    for indices in permutations(range(4)):
        perm = list(indices)
        np.testing.assert_allclose(transfer(w0[...,perm],t6[...,perm])[0],corrected[...,perm],
                                   rtol=1e-13,atol=TOL)
    altered = t6.copy()
    altered[...,8:,:] = np.roll(altered[...,8:,:],1,axis=-1)
    np.testing.assert_array_equal(transfer(w0,altered)[0][...,:8,:],corrected[...,:8,:])
    zero = np.zeros((2,30,4))
    np.testing.assert_array_equal(transfer(zero,np.ones_like(zero))[0],zero)
    np.testing.assert_array_equal(transfer(np.ones_like(zero),np.roll(np.tile([1.,2.,3.,4.],(2,30,1)),
                                                                    1,axis=-1))[0],np.ones_like(zero))
    return dict(mass_and_zero=True,all_unique_leaders_and_half_gap=True,permutation_equivariant=True,
                causal_prefix=True,selected_altered_bins=int((alpha>0.).sum()),
                maximum_hz=float(corrected.max()))


def score(lock,w0,actual,matched,candidate,ids,physical,widths,baseline):
    targets = lock["targets"]
    with np.load(bound(targets),allow_pickle=False) as data:
        proportions=data["full"]
    require(proportions.shape==(720,4),"Expected original ownTRAIN aggregate data")
    require(set(ids)<=set(np.flatnonzero(proportions.sum(1))) and len(np.flatnonzero(proportions.sum(1)))==560,
            "Sealed TRAIN scope does not contain the exact selected inputs")
    counts = np.rint(proportions*(560*20)).astype(int)
    np.testing.assert_allclose(proportions*(560*20),counts,rtol=0.,atol=1e-9)
    lookup = {i:n for n,i in enumerate(ids)}
    means = {name:np.einsum("t,ntk->nk",widths,x)/widths.sum()
             for name,x in (("W0",w0),("actual_t6",actual),("matched_total_t6",matched),("capped_t6",candidate))}
    def values(pos,chosen):
        out = {}
        for key,v in means.items():
            row=v[pos]
            out[key]=dict(gap_hz=float(row[chosen]-max(np.delete(row,chosen))),
                          share=float(row[chosen]/row.sum()) if row.sum()>0. else 0.)
        return out
    omissions,easy,useful=[],[],[]
    for p in physical["changes"]:
        i,r=p["index"],p["repeat"]
        pos=lookup[i]
        old,new=p["original_state"],p["candidate_state"]
        require(old in range(4),"Exact W0 ordinary choice required")
        rec=dict(index=i,repeat=r,old_option=int(old),new_state=int(new))
        if p["became_timeout"]:
            v=values(pos,old)
            floor=v["W0"]["gap_hz"]*FRACTION
            passes=v["capped_t6"]["gap_hz"]>=floor-TOL and v["capped_t6"]["gap_hz"]>v["actual_t6"]["gap_hz"]+TOL
            omissions.append(dict(**rec,original_choice_direction=v,passes=passes))
        if p["lost_easy_correct"]:
            v=values(pos,old)
            drop=v["W0"]["share"]-v["matched_total_t6"]["share"]
            passes=drop>0. and v["capped_t6"]["share"]>=v["W0"]["share"]-FRACTION*drop-TOL
            easy.append(dict(**rec,original_choice_direction=v,passes=passes))
        if new not in range(4) or counts[i,new]<=counts[i,old]:
            continue
        v=values(pos,new)
        raw_gain=v["matched_total_t6"]["share"]-v["W0"]["share"]
        gain=v["capped_t6"]["share"]-v["W0"]["share"]
        useful.append(dict(**rec,native_new_option_direction=v,original_shape_gain=float(raw_gain),
                           capped_shape_gain=float(gain),human_prefers_candidate=True,
                           passes=raw_gain>0. and gain>=FRACTION*raw_gain-TOL))
    sources={baseline[x["index"],0]["source_id"] for x in useful if x["passes"]}
    require(len(omissions)==len(easy)==2,"Original verified failure scope changed")
    guards=dict(omission_margin_restored=all(x["passes"] for x in omissions),
                easy_option_share_restored=all(x["passes"] for x in easy),
                useful_direction_retained_on_two_sources=len(sources)>=2)
    return dict(omissions=omissions,easy_losses=easy,useful_native_alternatives=useful,
                useful_retained_source_count=len(sources),guards=guards)


def run(digest):
    cpu,wall = process_time(),perf_counter()
    receipt=ref(PLAN)
    lock=read(PLAN)
    require(receipt["sha256"]==digest and not OUT.exists() and
            {k:v for k,v in lock.items() if k!="recorded_at"}==plan(),"Exact fresh registration required")
    _,_,protocol_refs,_,_,selected,old_t6,baseline,*_ = build.inputs()
    protocol=read(bound(protocol_refs["protocol"]))
    p,d=sensory.FILES["visual_inspection"]
    original,gain,_,all_ids,ticks=sensory.frozen_inputs(read(bound(dict(path=str(p),sha256=d))),protocol)
    ids=sorted(selected)
    require(len(ids)==78 and len(all_ids)==560 and gain==build.GAIN,"Exact frozen gate and physical rates required")
    w0=original[ids]*gain
    actual=old_t6[ids]*gain
    adapted,alpha,matched=transfer(w0,actual)
    invariants=verify(w0,actual,adapted,alpha)
    denom=np.abs(matched-w0).sum(axis=(-2,-1))
    retained=np.divide(np.abs(adapted-w0).sum(axis=(-2,-1)),denom,
                       out=np.zeros(len(ids)),where=denom>0.)
    require(np.all((retained>=0.)&(retained<=1.+1e-12)),"Invalid retained t6 dose")
    assessment=score(lock,w0,actual,matched,adapted,ids,read(bound(lock["physical"])),np.diff(ticks),baseline)
    qualified=all(assessment["guards"].values())
    result=dict(schema="goal44_K4_t6_leader_floor_result_v1",status="verified_ownTRAIN_physical_screen",
                registration=receipt,selected_images=len(ids),unchanged_other_images=len(all_ids)-len(ids),
                invariants=invariants,retained_t6_L1_quantiles=np.quantile(retained,[0.,.25,.5,.75,1.]).tolist(),
                physical_assessment=assessment,qualifies_for_separate_native_proposal=qualified,
                held_outcomes_read=False,raw_human_rows_opened=False,new_native_paths=0,
                human_fit_accepted=False,goal_complete=False,actual_process_seconds=process_time()-cpu,
                wall_seconds=perf_counter()-wall)
    save_new(OUT,result)
    return dict(report=ref(OUT),guards=assessment["guards"],retained=result["retained_t6_L1_quantiles"],
                useful_sources=assessment["useful_retained_source_count"],qualified=qualified)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    sub.add_parser("register")
    sub.add_parser("audit").add_argument("--sha256",required=True)
    args=cli.parse_args()
    print(save_new(PLAN,dict(**plan(),recorded_at=now())) if args.action=="register" else run(args.sha256))

