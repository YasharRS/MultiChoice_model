"""Check K3 wrong-choice identity with disjoint TRAIN participants and image sources."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

from tools import audit_goal39_k3_regional_increment as inc
from tools import audit_goal39_human_image_signal as human
import numpy as np
from scipy.linalg import solve

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


probe = inc.probe
SCHEMA = "goal39_k3_conditional_wrong_choice_split_v1"
SPLITS = 20
PSEUDO = .5
ARMS = ("class_noise", "RFF", "RFF_plus_regional")


def register(output):
    prior = probe.OUT/"k3_regional_increment_01.json"
    raw = read(prior)
    require(raw["status"]=="ownTRAIN_incremental_probe_complete" and not raw["held_outcomes_read"],
            "Exact preceding diagnostic required")
    human_reg = probe.OUT/"human_image_signal_registration_01.json"
    return save_new(output,dict(schema=SCHEMA,status="locked_before_conditional_scoring",source=bind(__file__),
        prior=bind(prior),human_registration=bind(human_reg),helpers=[bind(inc.__file__),bind(human.__file__)],
        policy="Keep human wrong counts fixed. Train conditional Brier on one 10-person half in complementary "
               "inner source folds, and score the other half on unseen inner image sources. Repeat 20 fixed "
               "participant partitions in both directions. No outer held data, no permutation p-value.",
        endpoints="Conditional wrong-option Brier only. The original difficulty prediction is not used or modified.",
        arms=list(ARMS), ridge=probe.RIDGE, per_alternative_pseudocount=PSEUDO,split_seed=0,
        routing="Positive pooled gain over both reference probes and nonnegative gain over RFF in each source fold "
                "supports evaluating a separate class-blind connector qualification.", recorded_at=now()))


def operators(rff, raw, labels, cell, inner):
    for train, valid, baseline, _ in probe.prediction_operators(rff, labels, cell, inner):
        tr_cell=(cell[train,None]==cell[None,train]).astype(float)
        tr_cell/=tr_cell.sum(1,keepdims=True)
        ref=inc.normalized_kernels(rff,train,valid,baseline,tr_cell)
        region=inc.normalized_kernels(raw,train,valid,baseline,tr_cell)
        mixed=tuple(.5*(a+b) for a,b in zip(ref,region,strict=True))
        label=int(labels[train[0]])
        options=np.flatnonzero(np.arange(3)!=label)
        yield train,valid,baseline,tr_cell,ref,mixed,options


def alternative_predictions(data, counts):
    train,valid,base,train_cell,reference,mixed,options=data
    wrong=counts[train][:,options]
    mass=wrong.sum(1)
    mean_counts=train_cell @ wrong
    prior=(mean_counts[:,0]+PSEUDO)/(mean_counts.sum(1)+2*PSEUDO)
    valid_counts=base @ wrong
    p0=(valid_counts[:,0]+PSEUDO)/(valid_counts.sum(1)+2*PSEUDO)
    used=mass>0.
    target=np.divide(wrong[:,0],mass,out=prior.copy(),where=used)
    require(used.any(),"No wrong-choice observations for a training class")
    penalty=probe.RIDGE*mass[used].mean()/mass[used]
    predictions={"class_noise":p0}
    for name,(gram,cross) in zip(ARMS[1:],(reference,mixed),strict=True):
        matrix=gram[np.ix_(used,used)].copy()
        matrix.flat[::len(matrix)+1]+=penalty
        residual=solve(matrix,(target-prior)[used],assume_a="pos")
        predictions[name]=np.clip(p0+cross[:,used] @ residual,0.,1.)
    return valid,options,predictions


def compare(features,raw,choices,labels,cell,inner):
    cached=list(operators(features,raw,labels,cell,inner))
    rng=np.random.default_rng(0)
    scores={arm:np.zeros((2*SPLITS,3)) for arm in ARMS}
    weights=np.zeros((2*SPLITS,3))
    for split in range(SPLITS):
        people=rng.permutation(len(choices))
        a=choices[people[:10]].sum(0)
        b=choices[people[10:]].sum(0)
        for direction,(learn,test) in enumerate(((a,b),(b,a))):
            i=2*split+direction
            for data in cached:
                ids, options, predictions=alternative_predictions(data,learn)
                counts=test[ids][:,options]
                mass=counts.sum(1)
                target=np.divide(counts[:,0],mass,out=np.zeros_like(mass),where=mass>0)
                fold=int(inner[ids[0]])
                weights[i,fold]+=mass.sum()
                for arm,pred in predictions.items():
                    scores[arm][i,fold]+=np.sum(2.*mass*(target-pred)**2)
    require((weights>0).all(),"Wrong-choice mass missing")
    summary={name:float(value.sum()/weights.sum()) for name,value in scores.items()}
    gain=scores["RFF"]-scores["RFF_plus_regional"]
    return dict(brier=summary,pooled_gain_over_RFF=summary["RFF"]-summary["RFF_plus_regional"],
                fold_gains_over_RFF=(gain.sum(0)/weights.sum(0)).tolist(),
                positive_split_directions=int(np.count_nonzero(gain.sum(1)>0)),split_directions=2*SPLITS)


def run(registration,digest,output):
    lock=read(registration)
    require(bind(registration)["sha256"]==digest and lock["source"]==bind(__file__)
            and lock["schema"]==SCHEMA and lock["status"]=="locked_before_conditional_scoring"
            and lock["helpers"]==[bind(inc.__file__),bind(human.__file__)], "Exact prospectively locked code required")
    previous=read(checked(lock["prior"]))
    inc_lock=read(checked(previous["registration"]))
    trial_ref=read(checked(lock["human_registration"]))
    fold=read(checked(trial_ref["protocol"]))["tasks"][inc.TASK]["folds"]["source"][0]
    start=process_time()
    with reserve(probe.WORK/"cpu_fit_slots",timeout=30):
        data=inc.archive.load()
        stages,target,labels,cell,inner,_=probe.prepare(data,3,420)
        choices=human.responses(checked(trial_ref["trials"]),inc.TASK,data["ids"],data["sources"],
                                data["noise"],labels,set(fold["train_ids"]))
        np.testing.assert_allclose(choices.mean(0),target,atol=1e-12,rtol=0.)
        regional=inc.load_case(checked(inc_lock["manifest"]),"trained","test_noisy","regional_sum")
        for idx,src,label,noise in zip(data["ids"],data["sources"],labels,data["noise"],strict=True):
            row=regional["rows"][idx]
            require((row["row_index"],row["source_id"],row["label"],row["noise_level"])==(idx,src,label,noise),
                    "Original spike and target image differ")
        raw=inc.regional.raw_epochs(regional["matrices"]["times"],data["ids"],data["lengths"])
        result=compare(stages["Conv3_RFF"],raw,choices,labels,cell,inner)
    scores=result["brier"]
    support=(scores["RFF_plus_regional"]<min(scores["RFF"],scores["class_noise"])
             and all(x>=0. for x in result["fold_gains_over_RFF"]))
    return save_new(output,dict(schema=SCHEMA,status="ownTRAIN_conditional_wrong_choice_complete",
        registration=bind(registration),images=420,human_rows=8400,task=inc.TASK,
        metrics=result,supports_connector_qualification=support,
        fixed_wrong_counts=True,held_outcomes_read=False,new_native_paths=0,
        interpretation="Both source and participant are disjoint inside each diagnostic fit. The overlapping "
                       "split directions are descriptive stability checks.",
        process_seconds=process_time()-start,recorded_at=now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="action",required=True)
    reg=actions.add_parser("register")
    scoring=actions.add_parser("run")
    scoring.add_argument("--registration",type=Path,required=True)
    scoring.add_argument("--sha256",required=True)
    for action in (reg,scoring):
        action.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(register(args.output) if args.action=="register" else run(args.registration,args.sha256,args.output))
