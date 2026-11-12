"""Bound smaller strengths of one sealed K3 nuisance direction with exact cached inputs."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter,process_time

from tools import audit_goal44_k3_nuisance_projection as prior

import numpy as np

from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind,read
from tools.validate_goal38_reporting_folds import checked,require


SCHEMA = "goal44_K3_sealed_nuisance_strength_envelope_v1"
SOURCE = prior.OUT/"k3_nuisance_projection_02.json"
SOURCE_SHA = "3132749e85ba7eac85d163b8217a41543e7fbfe02f75d22e481f5a9c8af4811a"
MAX = .5
RELAX = 1e-8
PHYSICAL = 40.*16./1.0730018794008156*.25
CLOCKS = (250,1000)
DESIGN = dict(
    question="Could a smaller strength of the single sealed nuisance direction add a Cow92→Dog sensory rank before any "
             "previously correct easy sensory rank is lost?",
    scope="Only the 420 exact ownTRAIN visual stimulus schedules, same two physical clocks and exact t11 rates; no response "
          "targets, new visual fitting or native simulation.",
    envelope="Eta in [0,.5]. Rank margins are piecewise affine because the head correction is affine, followed by pointwise "
             "rectification. Common input contrast offset cancels pairwise. Enumerate all ReLU breakpoints and analytic "
             "dose-margin crossings. Bound the first loss of any easy reference-correct rank, then search only the initial "
             "connected easy-preserving interval. Also bound each clock at its own first-loss cap.",
    relaxation="Use -1e-8 Hz for both easy/focal margins to obtain a generous upper bound. For witnesses, independently replay "
               "actual physical rates and strict original easy/focal ranks with the original 1e-10 Hz uniqueness margin.",
    inference="This is a mathematical eligibility test of this one direction and initial safe interval. Neither later re-entry, "
              "stimulus-specific gating, stochastic choices, new inference of v nor human fit is assessed.",
)


def plan():
    proof = prior.original.fixed(SOURCE,SOURCE_SHA)
    review = read(checked(proof))
    require(review["status"] == "verified_target_free_nuisance_projection"
            and not review["qualifies_separate_ownTRAIN_behavior_screen"]
            and not review["human_outcomes_opened"] and not review["held_outcomes_opened"],
            "Require the exact prior projection and negative eligibility")
    return dict(schema=SCHEMA,status="locked_before_strength_breakpoints",design=DESIGN,prior=proof,
                input_refs=prior.inputs(),source_files=[bind(__file__),bind(prior.__file__)],
                strength_range=[0.,MAX],relaxation_Hz=RELAX,clocks_ms=list(CLOCKS),
                human_outcomes_opened=False,held_outcomes_opened=False,new_visual_fits=0,new_native_paths=0)


def register(path):
    return save_new(prior.fresh(path),dict(**plan(),recorded_at=now()))


def margin_pieces(raw,delta,desired,clock):
    widths = prior.width(clock)
    use = widths > 0
    raw,delta,widths = raw[use],delta[use],widths[use]
    roots = np.divide(-raw,delta,out=np.full_like(raw,np.inf),where=delta != 0.)
    knots = np.unique(np.r_[0.,roots[(roots > 0.)&(roots < MAX)],MAX])
    positive = np.maximum(raw[None]+knots[:,None,None]*delta[None],0.)
    dose = np.einsum("itk,t->ik",positive,widths)*(PHYSICAL/widths.sum())
    rival = np.arange(3) != desired
    return knots,dose[:,desired,None]-dose[:,rival]


def margin_crossings(knots,values,level):
    left,right = values[:-1],values[1:]
    reaches = (np.minimum(left,right)<level)&(np.maximum(left,right)>level)
    i,j = np.nonzero(reaches)
    return knots[i]+(knots[i+1]-knots[i])*(level-left[i,j])/(right[i,j]-left[i,j])


def first_loss(knots,values,level):
    require(np.all(values[0] > level),"Original protected easy rank not strict")
    first = np.flatnonzero((values[1:] < level).any(axis=1))
    if not len(first):
        return MAX
    i = int(first[0])
    bad = values[i+1]<level
    fractions = (level-values[i,bad])/(values[i+1,bad]-values[i,bad])
    return float(knots[i]+(knots[i+1]-knots[i])*fractions.min())


def focal_cap(pieces,limit,level):
    knots = [np.array([0.,limit])]
    for times,values in pieces:
        knots.extend((times[times<limit],margin_crossings(times,values,level)))
    edges = np.unique(np.concatenate(knots))
    edges = edges[(edges>=0.)&(edges<=limit)]
    samples = np.sort(np.r_[edges,(edges[:-1]+edges[1:])*.5])
    counts = np.zeros(len(samples),dtype=int)
    for times,values in pieces:
        margins = np.stack([np.interp(samples,times,values[:,j]) for j in range(2)],axis=1)
        counts += (margins >= level-1e-11).all(axis=1)
    maximum = int(counts.max())
    return dict(maximum=maximum,witness=float(samples[counts.argmax()]),cells_checked=len(samples)),samples


def result(proof,refs):
    old = read(checked(proof))
    v = np.asarray(old["direction"],dtype=np.float64)
    head = np.load(checked(refs["head"]),allow_pickle=False)
    require(prior.original.seal_array(v) == old["direction_sha256"]
            and prior.original.seal_array(prior.corrected_head(head,v)) == old["head_sha256"],
            "Original sealed direction/head pair differs")
    ids,labels,noise,features,physical = prior.presented_inputs(refs)
    require(prior.original.seal_array(ids) == old["source_0_ID_sha256"],"Original exact ownTRAIN source scope differs")
    np.testing.assert_array_equal(prior.rates(features,head),physical)
    raw = features@head
    delta = -(features@v)[:,:,None]*(v@head)[None,None,:]
    focal = (labels==0)&(noise==.92)
    easy = noise<=.74
    indices = np.arange(len(ids))
    require(focal.sum() == 28,"Exact focal visual rows required")
    base, easy_rows, pieces, caps = {},{},{},{}
    for clock in CLOCKS:
        base[clock] = prior.rank(physical,clock)
        easy_rows[clock] = indices[easy&(base[clock]==labels)]
        easy_pieces = [(int(i),margin_pieces(raw[i],delta[i],int(base[clock][i]),clock)) for i in easy_rows[clock]]
        first = min((first_loss(*curve,-RELAX),i) for i,curve in easy_pieces)
        strict = min((first_loss(*curve,prior.TOL),i) for i,curve in easy_pieces)
        caps[clock] = dict(relaxed_cap=first[0],strict_cap_estimate=strict[0],relaxed_bound_image=int(ids[first[1]]),
                           strict_bound_image=int(ids[strict[1]]),easy_protected=int(len(easy_rows[clock])))
        pieces[clock] = [margin_pieces(raw[i],delta[i],1,clock) for i in indices[focal]]
    joint = min(c["relaxed_cap"] for c in caps.values())
    witness_points = {0.,joint,.5}
    for clock in CLOCKS:
        summary,_ = focal_cap(pieces[clock],caps[clock]["relaxed_cap"],-RELAX)
        together,_ = focal_cap(pieces[clock],joint,-RELAX)
        caps[clock].update(baseline=int(((base[clock]==1)&focal).sum()),
                           optimistic_before_own_first_loss=summary,optimistic_before_either_first_loss=together)
        witness_points.update((summary["witness"],together["witness"]))
    replay = {}
    for eta in sorted(witness_points):
        direct = prior.rates(features,head-eta*np.outer(v,v@head))
        at = {}
        for clock in CLOCKS:
            predicted = prior.rank(direct,clock)
            # The actual delivered-rate ranking uses independent full-rate recomputation.
            at[str(clock)] = dict(Dog=int(((predicted==1)&focal).sum()),
                protected_easy_changed=int((predicted[easy_rows[clock]]!=base[clock][easy_rows[clock]]).sum()),
                new_rejects=int(((base[clock]>=0)&(predicted<0)).sum()))
        replay[str(eta)] = at
    for clock in CLOCKS:
        old_result = old["sensory_result"]["clock_results"][str(clock)]
        require(caps[clock]["baseline"] == old_result["baseline_Cow92_Dog"]
                and replay["0.5"][str(clock)]["Dog"] == old_result["corrected_Cow92_Dog"]
                and replay["0.5"][str(clock)]["protected_easy_changed"] == old_result["easy_rank_changed"],
                "Independent actual-rate endpoint replay differs from the sealed projection")
    possible = all(c["optimistic_before_either_first_loss"]["maximum"]>c["baseline"] for c in caps.values())
    return dict(optimistic_joint_safe_strength_cap=joint,clocks={str(k):v for k,v in caps.items()},
                actual_rate_replays=replay,at_least_one_extra_Dog_at_each_clock_not_ruled_out=possible,
                actual_endpoint_replays_exact=True,all_images=len(ids),focal_images=int(focal.sum()))


def run(registration,digest,output):
    cpu,wall = process_time(),perf_counter()
    output = prior.fresh(output)
    locked = prior.original.fixed(registration,digest)
    lock = read(checked(locked))
    require({k:v for k,v in lock.items() if k!="recorded_at"} == plan(),"Locked envelope source or design differs")
    with prior.original.reserve(prior.original.WORK/"cpu_fit_slots",timeout=60),prior.original.threadpool_limits(limits=1):
        computed = result(lock["prior"],lock["input_refs"])
    return save_new(output,dict(schema=SCHEMA,status="verified_target_free_piecewise_envelope",
        registration=locked,results=computed,human_outcomes_opened=False,held_outcomes_opened=False,
        new_visual_fits=0,new_native_paths=0,model_promoted=False,
        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    register_parser,run_parser = sub.add_parser("register"),sub.add_parser("run")
    for action in (register_parser,run_parser):
        action.add_argument("--output",type=Path,required=True)
    run_parser.add_argument("--registration",type=Path,required=True)
    run_parser.add_argument("--digest",required=True)
    args = vars(parser.parse_args())
    if args.pop("action") == "register":
        print(register(args["output"]))
    else:
        print(run(**args))
