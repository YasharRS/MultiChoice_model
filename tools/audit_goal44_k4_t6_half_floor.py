"""Screen one causal upper bound on every option's loss of W0 input."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal44_k4_t6_leader_floor as prior
from tools import audit_goal44_k4_t5_fixed_gate as weaker
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PLAN = prior.PLAN.with_name("K4_t6_half_floor_registration_01.json")
OUT = prior.OUT.with_name("K4_t6_half_floor_01.json")
PREVIOUS_SHA = "10635dde5c7596d6da82d1916e910059b4b480d5b32868424ea275e27436b590"
WEAKER_SHA = "bfa1fe1c6ff55d6856c21dd3469c28fe361fb9a8c744042b07af7c02acae0b3b"
FAILURE_SHA = "73ab63f220a7abcbf05dd02a9a63b288abbcff11eb4b511c7288eed92a74ebe9"
CAP = .5
require, read, ref, bound = prior.require,prior.read,prior.ref,prior.bound


def plan():
    previous, weak = ref(prior.OUT), ref(weaker.OUT)
    shared = ref(weaker.OUT.with_name("K4_t5_t6_shared_easy_loss_01.json"))
    require(previous["sha256"]==PREVIOUS_SHA and weak["sha256"]==WEAKER_SHA and shared["sha256"]==FAILURE_SHA,
            "Exact directional failure evidence required")
    p,w = read(bound(previous)),read(bound(weak))
    require(not p["qualifies_for_separate_native_proposal"] and not w["matched_choice_guard_pass"]
            and not p["held_outcomes_read"] and not w["held_outcomes_read"],
            "Previous scientific safeguards remain unchanged")
    return dict(schema="goal44_K4_t6_half_option_floor_v1",status="locked_before_half_option_floor",
                source=ref(Path(__file__)),helper=ref(Path(prior.__file__)),previous=previous,weaker=weak,
                original_registration=p["registration"],shared_easy_failure=shared,cap=CAP,
                change="Keep the original same-total per-bin leader protection. Additionally cap its allowed interpolation "
                       "fraction at .5 in every bin. This bounds how much scheduled support for any option can be "
                       "removed even when it is not the current W0 sensory leader. Same locked 78-image gate, "
                       "W0 scale, no labels/outcomes or future bins in the correction. No cutoff search.",
                qualification="Exact input invariants plus at least half of original W0 rate retained pointwise for "
                              "every option; reuse both previously locked omission and easy dose protections and "
                              "retention of useful transfer on at least two distinct sources. A pass would "
                              "authorize only a separate paired nominal check, not native image choice claims.",
                rationale="In the exact same easy loss under both t5 and t6, the native W0 winner was not the "
                          "largest full-window sensory option. The earlier leader-only limit could therefore "
                          "retain the wrong physical quantity. This one additional option-wide cap was not "
                          "evaluated before registration.")


def half_transfer(base, candidate):
    _, alpha, matched = prior.transfer(base,candidate)
    bounded = np.minimum(alpha,CAP)
    return base+bounded*(matched-base),bounded,matched


def verify(base,candidate,adapted,alpha):
    require(np.all(adapted>=CAP*base-prior.TOL),"A protected option lost more than half its W0 rate")
    np.testing.assert_allclose(adapted.sum(axis=-1),base.sum(axis=-1),rtol=1e-13,atol=prior.TOL)
    old = base.argmax(axis=-1)
    competitor = ~np.eye(4,dtype=bool)[old]
    m = [np.min(np.where(competitor,np.take_along_axis(x,old[...,None],axis=-1)-x,np.inf),axis=-1)
         for x in (base,adapted)]
    active=m[0]>0.
    require(np.all(m[1][active]>=prior.FRACTION*m[0][active]-prior.TOL) and
            np.all((alpha>=0.)&(alpha<=CAP)) and np.all((adapted>=0.)&(adapted<10000.)),
            "Original leader or physical rate invariants failed")
    np.testing.assert_array_equal(adapted[~active],base[~active])
    altered = candidate.copy()
    altered[...,8:,:]=np.roll(altered[...,8:,:],1,axis=-1)
    np.testing.assert_array_equal(half_transfer(base,altered)[0][...,:8,:],adapted[...,:8,:])
    for perm in prior.permutations(range(4)):
        p=list(perm)
        np.testing.assert_allclose(half_transfer(base[...,p],candidate[...,p])[0],adapted[...,p],
                                   rtol=1e-13,atol=prior.TOL)
    return dict(mass_and_zero=True,half_W0_support_for_all_options=True,old_leader_floor=True,
                causal_prefix=True,permutation_equivariant=True,maximum_hz=float(adapted.max()))


def run(digest):
    cpu,wall=process_time(),perf_counter()
    receipt=ref(PLAN)
    lock=read(PLAN)
    require(receipt["sha256"]==digest and not OUT.exists()
            and {k:v for k,v in lock.items() if k!="recorded_at"}==plan(),"Exact locked single point required")
    original_lock=read(bound(lock["original_registration"]))
    _,_,protocol_ref,_,_,selected,old_t6,baseline,*_=prior.build.inputs()
    protocol=read(bound(protocol_ref["protocol"]))
    source,expected=prior.sensory.FILES["visual_inspection"]
    frozen,gain,_,ids,ticks=prior.sensory.frozen_inputs(read(bound(dict(path=str(source),sha256=expected))),protocol)
    selected=sorted(selected)
    require(len(ids)==560 and len(selected)==78 and gain==prior.build.GAIN,"Original gate and rate scale required")
    base,candidate=frozen[selected]*gain,old_t6[selected]*gain
    adapted,alpha,matched=half_transfer(base,candidate)
    invariants=verify(base,candidate,adapted,alpha)
    assessment=prior.score(original_lock,base,candidate,matched,adapted,selected,
                           read(bound(original_lock["physical"])),np.diff(ticks),baseline)
    qualified=all(assessment["guards"].values())
    norm=np.abs(matched-base).sum(axis=(1,2))
    retained=np.divide(np.abs(adapted-base).sum(axis=(1,2)),norm,out=np.zeros(len(norm)),where=norm>0.)
    result=dict(schema="goal44_K4_t6_half_option_floor_result_v1",status="verified_ownTRAIN_physical_screen",
                registration=receipt,invariants=invariants,selected_images=len(selected),untouched_images=len(ids)-len(selected),
                assessment=assessment,median_retained_directional_L1=float(np.median(retained)),
                qualifies_for_separate_nominal_check=qualified,held_outcomes_read=False,
                raw_human_rows_opened=False,new_native_paths=0,human_fit_accepted=False,goal_complete=False,
                actual_process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall)
    save_new(OUT,result)
    return dict(report=ref(OUT),guards=assessment["guards"],qualified=qualified,
                useful_sources=assessment["useful_retained_source_count"],retained=result["median_retained_directional_L1"])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    sub.add_parser("register")
    sub.add_parser("audit").add_argument("--sha256",required=True)
    args=cli.parse_args()
    print(save_new(PLAN,dict(**plan(),recorded_at=now())) if args.action=="register" else run(args.sha256))

