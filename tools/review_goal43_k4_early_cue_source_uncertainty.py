"""Quantify the source uncertainty in the already fitted K4 early-cue probe."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal43_k4_exact_w0_early_cue as exact


p = exact.p
OUT = exact.OUT
RESULT = OUT/"k4_exact_w0_early_cue_01.json"
RESULT_SHA = "e51b01ecd9179b55a287f6cf9bc3cad91a299068dc354fe7cd27ccb1d4dabbb3"
SCHEMA = "goal43_K4_exact_early_cue_paired_source_uncertainty_v1"
DRAWS = 5000
DESIGN = dict(
    scope="The prior K4 exact W0 source_0 ownTRAIN image-aligned probe, 560 images and 11,200 aggregate choices.",
    analysis="Reconstruct the original three complementary-source predictions exactly from its pretarget feature hashes. "
             "Do not retune the ridge, choose new cues, change outcomes, or reinterpret a negative overall gate.",
    endpoints="Potential augmented minus comparison model loss for .92 Cup→Pear and Pear→Cup conditional binary Brier, "
              "pooled wrong-option Brier, wrong-option Brier outside those two focal cells, and pooled difficulty Brier. "
              "Comparisons are W0 and W0 plus matched early first events. Preserve the pre-existing class/noise diagnostic.",
    uncertainty="5,000 paired whole-source resamples within true class and inner group, seed 0. Retain all five noise levels "
                "and fixed cross-fitted predictions together. Percentile intervals are descriptive uncertainty conditional "
                "on the fitted diagnostics and observed participants. The focal hypothesis follows the known ownTRAIN result.",
    limits="No human trial access, held outcomes, native simulation, new hyperparameter fit, or model promotion.",
)


def frozen_plan():
    result = exact.design_base.record(RESULT,RESULT_SHA)
    old = p.read(p.checked(result))
    lock = p.read(p.checked(old["registration"]))
    seal = p.read(p.checked(old["pretarget"]))
    p.require(old["status"]=="verified_grouped_ownTRAIN_diagnostic" and not old["held_outcomes_opened"]
              and not old["qualifies_separate_spike_compatible_probe"] and not seal["targets_opened"]
              and seal["registration"]==old["registration"], "Exact prior negative promotion gate required")
    return dict(schema=SCHEMA,status="locked_before_prediction_uncertainty",design=DESIGN,prior_result=result,
                prior_registration=old["registration"],prior_pretarget=old["pretarget"],
                verified_bank=seal["verified_bank"],
                sources=[p.bind(q) for q in (__file__,exact.__file__,p.probe.__file__)],
                held_outcomes_allowed=False,raw_human_rows_allowed=False)


def predictions(features, y, labels, cells, inner):
    predicted=np.empty_like(y)
    for train,valid,base,operator in p.probe.prediction_operators(features,labels,cells,inner):
        control=base@y[train]
        predicted[valid]=p.probe.probabilities((operator@y[train])[None],control[None])[0]
    return predicted


def focal_losses(predicted, y, label, rival):
    wrong=1.-y[:,label]
    model_wrong=1.-predicted[:,label]
    observed=np.divide(y[:,rival],wrong,out=np.zeros(len(y)),where=wrong>1e-12)
    model=np.divide(predicted[:,rival],model_wrong,out=np.full(len(y),1./3.),where=model_wrong>1e-12)
    return (model-observed)**2*wrong,wrong


def bootstrap_indices(labels,inner,sources,noise):
    rng=np.random.default_rng(0)
    groups=[]
    for label in range(4):
        for fold in range(3):
            allowed=(labels==label)&(inner==fold)
            profiles=np.stack([np.flatnonzero(sources==source) for source in np.unique(sources[allowed])])
            p.require(profiles.shape[1]==5 and np.all(allowed[profiles])
                      and all(len(set(noise[rows]))==5 for rows in profiles),"Invalid source-group resampling geometry")
            groups.append(profiles[rng.integers(len(profiles),size=(DRAWS,len(profiles)))].reshape(DRAWS,-1))
    ids=np.concatenate(groups,axis=1)
    p.require(ids.shape==(DRAWS,560),"All resamples must preserve full original image coverage")
    return ids


def weighted_diff(num,weight,mask,ids):
    num=np.where(mask,num,0.)
    weight=np.where(mask,weight,0.)
    den=weight[ids].sum(axis=1)
    p.require(weight.sum()>0. and np.all(den>0.),"Source resample has no eligible response mass")
    estimates=num[ids].sum(axis=1)/den
    return dict(difference=float(num.sum()/weight.sum()),
                interval_95=np.quantile(estimates,[.025,.975]).tolist(),
                fraction_below_zero=float(np.mean(estimates<0.)))


def run(registration,digest,output):
    cpu,wall=process_time(),perf_counter()
    lockref=exact.design_base.record(registration,digest)
    lock=p.read(p.checked(lockref))
    p.require({k:v for k,v in lock.items() if k!="recorded_at"}==frozen_plan(),"Uncertainty registration changed")
    old=p.read(p.checked(lock["prior_result"]))
    old_lock=p.read(p.checked(lock["prior_registration"]))
    seal=p.read(p.checked(lock["prior_pretarget"]))
    verified=p.read(p.checked(lock["verified_bank"]))
    with p.reserve(p.archive.WORK/"cpu_fit_slots",timeout=60),p.threadpool_limits(limits=1):
        layer_lock=p.read(p.checked(old_lock["layer_registration"]))
        cache,rows,metadata,samples,ids,lengths,protocol,known,refs=exact.layer.source_plan(layer_lock,old_lock["trained"])
        p.require(refs==old_lock["scope"],"K4 original source ownership differs")
        labels,noise,cells,inner,sources,_=exact.layer.partition(samples,ids,protocol)
        with np.load(p.checked(verified["qualified_cue_bank"]),allow_pickle=False) as bank:
            np.testing.assert_array_equal(bank["ids"],ids)
            cues=bank["early_cues"]
        base=exact.layer.frozen_conv3(cache,rows,ids,lengths)
        matrices={"W0":base,"potential":np.c_[base,cues[:,0]],"spike":np.c_[base,cues[:,1]]}
        p.require({k:sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in matrices.items()}==seal["data"],
                  "Prior frozen diagnostic matrices must exactly match")
        resample=bootstrap_indices(labels,inner,np.array([samples[i]["source_id"] for i in ids]),noise)
        y,n=exact.design_base.early.own_train_targets(metadata["targets"],ids)
        p.require(y.shape==(560,4) and n==11200,"Exact ownTRAIN K4 aggregates changed")
        values,losses={},{}
        for arm,features in matrices.items():
            predicted=predictions(features,y,labels,cells,inner)
            values[arm]=predicted
            difficulty,rival,wrong=[x[0] for x in p.probe.losses(predicted[None],y[None],labels)]
            np.testing.assert_allclose([difficulty.mean(),rival.sum()/wrong.sum()],
                [old["scores"][arm][name]["probe_loss"] for name in ("difficulty","wrong_alternative")],rtol=0.,atol=1e-12)
            losses[arm]=(difficulty,rival,wrong)
        compared={}
        focus=(noise==.92)&np.isin(labels,[2,3])
        all_rows=np.ones(len(labels),dtype=bool)
        for arm in ("W0","spike"):
            ad,ar,weight=losses["potential"]
            bd,br,_=losses[arm]
            d=dict(pooled_wrong_alternative=weighted_diff(ar-br,weight,all_rows,resample),
                   outside_focal_wrong_alternative=weighted_diff(ar-br,weight,~focus,resample),
                   difficulty=weighted_diff(ad-bd,np.ones(len(labels)),all_rows,resample))
            for label,rival,name in ((2,3,"cup_to_pear"),(3,2,"pear_to_cup")):
                a,w=focal_losses(values["potential"],y,label,rival)
                b,_=focal_losses(values[arm],y,label,rival)
                mask=(labels==label)&(noise==.92)
                np.testing.assert_allclose([a[mask].sum()/w[mask].sum(),b[mask].sum()/w[mask].sum()],
                    [old["highest_noise_reciprocal"][z][name]["probe"] for z in ("potential",arm)],rtol=0.,atol=1e-12)
                d[name]=weighted_diff(a-b,w,mask,resample)
            compared[arm]=d
    return p.save_new(exact.design_base.fresh(output),dict(schema=SCHEMA,status="verified_paired_source_uncertainty",
        registration=lockref,prior_result=lock["prior_result"],draws=DRAWS,observations=n,images=len(ids),
        contrast="potential minus comparison Brier; negative is improvement",comparisons=compared,
        prior_promotion_gate_remains_closed=True,held_outcomes_opened=False,model_promoted=False,
        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=p.now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for action in ("register","run"):
        cmd=sub.add_parser(action)
        cmd.add_argument("--output",type=Path,required=True)
        if action=="run":
            cmd.add_argument("--registration",type=Path,required=True)
            cmd.add_argument("--digest",required=True)
    args=vars(parser.parse_args())
    if args.pop("action")=="register":
        print(p.save_new(exact.design_base.fresh(args["output"]),dict(**frozen_plan(),recorded_at=p.now())))
    else:
        print(run(**args))
