"""Prospective grouped ownTRAIN probe of the exact W0 pre-threshold cue."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal43_k4_legacy_conv3_potentials as design_base
from tools import build_goal43_k4_potential_feasibility as preparation


p = design_base.prior
layer = p.layer
OUT = design_base.OUT
RUN = "goal43-k4-potential-source0-20261112t072308z"
PREP = p.archive.WORK/"kaggle_parallel_vision"/RUN/"cold_source_preflight.json"
PREP_SHA = "4dbd63fe7fbf5928fe65f0efe5bf0634428c34577d64cc58c9638e8b006f6181"
SCHEMA = "goal43_K4_exact_W0_early_cue_grouped_probe_v1"
POLICY = dict(
    scope="Exact protected W0 visual forward, 560 original source_0 ownTRAIN images and 11,200 aggregate choices.",
    fixed_arms="Protected W0 regional three-epoch spike representation; the same features plus 400 early first-event "
               "fractions; the same features plus 400 threshold-relative early voltage summaries. Equal augmentation widths, "
               "same spatial denominator and [50,300)ms modeled interval. Never convert voltage to Poisson input.",
    ownership="Three original grouped source splits. Center/scale only within each fitting complement. "
              "Reuse fixed ridge alpha 1 and 499 original whole-source profile shuffles. No class/noise inputs to the cue, "
              "except the pre-existing class/noise residual baseline used equally for every diagnostic arm.",
    guards="Conditional wrong-alternative Brier improvement pooled and in every group against all comparators. "
           "Both Cup92→Pear and Pear92→Cup conditional Brier improve, and no deterioration in pooled or easy "
           "difficulty against any comparator. No retargeting or separate width search.",
    limitations="An early diagnostic pass warrants a separately scoped spike-compatible connector test. "
                "No held behavior, time/confidence, native simulation or promotion.",
)


def plan():
    prep = design_base.record(PREP,PREP_SHA)
    meta = p.read(p.checked(prep))
    p.require(meta["mode"] == "source0" and meta["run_id"] == RUN and meta["design"] == preparation.DESIGN,
              "Exact prospective W0 extraction definition required")
    prior_ref = design_base.record(p.OUT/"k4_original_conv3_rival_signal_01.json",design_base.ORIGINAL_REPORT_SHA)
    prior = p.read(p.checked(prior_ref))
    prior_lock = p.read(p.checked(prior["registration"]))
    p.require(prior["exact_W0_comparator_reproduced"] and not prior["held_outcomes_read"],
              "Exact protected W0 comparator required")
    return dict(schema=SCHEMA,status="locked_before_extracted_cues_and_ownTRAIN_scoring",
                design=POLICY,preparation=prep,job=meta["jobs"],prior=prior_ref,
                layer_registration=prior_lock["inputs"]["layer_registration"],
                trained=prior_lock["models"]["trained"],scope=prior_lock["expected_scope"],
                sources=[p.bind(file) for file in (__file__,design_base.__file__,preparation.__file__,
                    p.__file__,layer.__file__,p.probe.__file__,design_base.static.__file__,design_base.early.__file__)],
                held_outcomes_allowed=False, targets_opened=False)


def run(registration,digest,bank,bank_digest,output):
    cpu,wall=process_time(),perf_counter()
    output = design_base.fresh(output)
    pretarget = design_base.fresh(output.with_name(output.stem+"_pretarget.json"))
    ref = design_base.record(registration,digest)
    lock = p.read(p.checked(ref))
    p.require({k:v for k,v in lock.items() if k!="recorded_at"} == plan(),"Prospective K4 probe differs")
    bank_ref = design_base.record(bank,bank_digest)
    verified = p.read(p.checked(bank_ref))
    job, = p.read(p.checked(lock["job"]))["jobs"]
    p.require(verified["schema"] == "goal43_K4_W0_early_cue_verified_bank_v1"
              and verified["status"] == "verified_target_free_bank" and verified["preregistration"] == lock["preparation"]
              and verified["ref"] == job["kernel_slug"] and verified["version"] == 1
              and verified["rows"] == 560 and verified["canaries"] == 5 and verified["target_free_variation_gate"]
              and verified["qualified_cue_bank"] is not None
              and not verified["human_outcomes_opened"] and not verified["held_outcomes_opened"],
              "Independent frozen-feature and both-direction availability proof required")
    with p.reserve(p.archive.WORK/"cpu_fit_slots",timeout=60),p.threadpool_limits(limits=1):
        layer_lock = p.read(p.checked(lock["layer_registration"]))
        cache,rows,metadata,samples,ids,lengths,protocol,known,refs = layer.source_plan(layer_lock,lock["trained"])
        p.require(refs==lock["scope"],"Original K4 group identity differs")
        labels,noise,cells,inner,sources,shuffle = layer.partition(samples,ids,protocol)
        with np.load(p.checked(verified["qualified_cue_bank"]),allow_pickle=False) as bank:
            np.testing.assert_array_equal(bank["ids"],ids)
            cues=bank["early_cues"]
        p.require(cues.dtype==np.float64 and cues.shape==(560,2,400)
                  and np.isfinite(cues).all() and np.min(cues)>=0 and np.max(cues)<=1.,
                  "Invalid exact paired early diagnostic features")
        for label in (2,3):
            focal=cues[(labels==label)&(noise==.92),0]
            p.require(len(focal)==28 and np.any(np.ptp(focal,axis=0)>0.),"No exact W0 high-noise cue variation")
        base=layer.frozen_conv3(cache,rows,ids,lengths)
        matrices={"W0":base,"potential":np.concatenate((base,cues[:,0]),axis=1),
                  "spike":np.concatenate((base,cues[:,1]),axis=1)}
        freeze=p.save_new(pretarget,dict(registration=ref,verified_bank=bank_ref,
            data={k:sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in matrices.items()},
            shuffles_sha256=sha256(shuffle.tobytes()).hexdigest(),targets_opened=False))
        target,n=design_base.early.own_train_targets(metadata["targets"],ids)
        scores, focal={},{}
        for name,matrix in matrices.items():
            scores[name]=p.probe.evaluate_stage(matrix,target[shuffle],labels,cells,inner)
            focal[name]=design_base.static.focal(matrix,target,labels,cells,inner,noise)
        layer.reproduce_reference(scores["W0"],known)
        layer.reproduce_reference(scores["W0"],p.read(p.checked(lock["prior"]))["scores"]["trained"])
        outcome=design_base.gates(scores,focal)
        outcome["comparisons"]["vs_W0_plus_matched_early_spike"] = outcome["comparisons"].pop("vs_legacy_spike")
        outcome["acceptance"]["vs_W0_plus_matched_early_spike"] = outcome["acceptance"].pop("vs_legacy_spike")
    return p.save_new(output,dict(schema=SCHEMA,status="verified_grouped_ownTRAIN_diagnostic",
        registration=ref,pretarget=freeze,observations=n,images=len(ids),scores=scores,highest_noise_reciprocal=focal,**outcome,
        native_qualified=False,held_outcomes_opened=False,human_fit_accepted=False,new_native_paths=0,
        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=p.now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for action in ("register","run"):
        command=sub.add_parser(action)
        command.add_argument("--output",type=Path,required=True)
        if action=="run":
            for name in ("registration","bank"):
                command.add_argument("--"+name,type=Path,required=True)
            command.add_argument("--digest",required=True)
            command.add_argument("--bank-digest",required=True)
    args=vars(parser.parse_args())
    if args.pop("action")=="register":
        print(p.save_new(design_base.fresh(args["output"]),dict(**plan(),recorded_at=p.now())))
    else:
        print(run(**args))
