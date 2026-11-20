"""Compare the released noise-specific Conv3 inputs with choice, DT and RT.

Primary sensory results use the already object-held, reselected neuron pools.
Time predictions are a separate, cross-fitted ridge probe, not Wang outputs.
"""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import csv
from hashlib import file_digest,sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import solve
from scipy.special import rel_entr
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
POOLS=ROOT/"output/conv3_noise_specific_test_20261120_01"
SOURCE=ROOT/"work/joint_conv3_wang_20261114_v3"
OUT=ROOT/"output/conv3_pool_behavior_20261120_01"
LEVELS=np.array([.68,.74,.80,.86,.92])
DT_MS=.1
TAU_MS=2.
JUMP=2.1/25.
EDGES=np.rint(np.linspace(50.,550.,31)/DT_MS).astype(int)
WIDTHS=np.diff(EDGES)
BOUNDARIES=(EDGES-EDGES[0])*DT_MS
MIDPOINTS=(BOUNDARIES[:-1]+BOUNDARIES[1:])/2
RIDGE=1.
BOOTSTRAPS=1000
PINS=[]


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(path,expected=None):
    path=Path(path)
    actual=digest(path)
    assert expected is None or actual==expected,f"Changed source: {path}"
    PINS.append(dict(path=str(path.resolve()),sha256=actual,bytes=path.stat().st_size))
    return path


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def csv_write(path,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fields)
        writer.writeheader()
        writer.writerows(rows)


def corr(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    use=np.isfinite(a)&np.isfinite(b)
    a,b=a[use],b[use]
    if len(a)<3 or np.std(a)<1e-15 or np.std(b)<1e-15:
        return None
    return float(np.corrcoef(a,b)[0,1])


def demean(values,cells):
    values=np.asarray(values,float)
    counts=np.bincount(cells)
    means=np.bincount(cells,weights=values)/np.maximum(counts,1)
    return values-means[cells]


def jsd(p,q):
    mid=(p+q)/2
    return float((rel_entr(p,mid).sum()+rel_entr(q,mid).sum())/(2*np.log(2)))


def fractions(first,noise,groups,classes):
    result=np.zeros((len(first),30,len(classes)),dtype=np.float64)
    for noise_level in LEVELS:
        ids=np.flatnonzero(np.isclose(noise,noise_level,atol=1e-12,rtol=0))
        for c,name in enumerate(classes):
            neurons=np.asarray(groups[name,float(noise_level)],int)
            assert len(neurons)>0
            values=first[np.ix_(ids,neurons)].astype(np.int32)
            offsets=31*np.arange(len(ids),dtype=np.int32)[:,None]
            counts=np.bincount((values+offsets).ravel(),minlength=len(ids)*31).reshape(len(ids),31)[:,1:]
            result[ids,:,c]=counts/len(neurons)
    assert np.isfinite(result).all() and (result>=0).all() and (result.sum(1)<=1.+1e-12).all()
    return result


def ampa(rates,horizon_ms=500.):
    """Exact expected Euler AMPA endpoint and integral under piecewise-constant rates."""
    assert rates.shape[1]==30 and np.isfinite(rates).all() and (rates>=0).all()
    probability=rates*DT_MS/1000.
    assert probability.max()<=1.
    carry=np.zeros((len(rates),rates.shape[2]))
    endpoint=np.zeros_like(rates)
    area=np.zeros_like(rates)
    decay=1.-DT_MS/TAU_MS
    for b,width in enumerate(WIDTHS):
        ticks=int(np.clip(round((horizon_ms-BOUNDARIES[b])/DT_MS),0,width))
        steady=JUMP*probability[:,b]/(1.-decay)
        factor=decay**ticks
        geometric=decay*(1.-factor)/(1.-decay)
        area[:,b]=(steady*ticks+(carry-steady)*geometric)*DT_MS/1000.
        carry=steady+(carry-steady)*factor
        endpoint[:,b]=carry
    assert (area>=-1e-18).all() and (endpoint>=-1e-18).all()
    return endpoint,np.maximum(area,0.)


def check_ampa_formula():
    rng=np.random.default_rng(11020)
    rates=rng.uniform(0,100,(2,30,3))
    fast_end,fast_area=ampa(rates)
    carry=np.zeros((2,3)); brute_end=[]; brute_area=[]
    for b,width in enumerate(WIDTHS):
        values=[]
        for _ in range(width):
            carry=carry*(1-DT_MS/TAU_MS)+JUMP*rates[:,b]*DT_MS/1000.
            values.append(carry.copy())
        brute_end.append(carry.copy());brute_area.append(np.sum(values,axis=0)*DT_MS/1000.)
    np.testing.assert_allclose(fast_end,np.stack(brute_end,axis=1),atol=2e-15,rtol=0)
    np.testing.assert_allclose(fast_area,np.stack(brute_area,axis=1),atol=2e-15,rtol=0)


def feature_set(event_fractions):
    rates=event_fractions*1000./(WIDTHS[None,:,None]*DT_MS)
    np.testing.assert_allclose((rates*(WIDTHS*DT_MS/1000.)[None,:,None]).sum(1),event_fractions.sum(1),atol=1e-12,rtol=0)
    endpoint,area=ampa(rates)
    dose=area.sum(1);total=dose.sum(1)
    k=dose.shape[1]
    shares=np.divide(dose,total[:,None],out=np.full_like(dose,1/k),where=total[:,None]>0)
    order=np.sort(shares,axis=1)
    strength=order[:,-1]-order[:,-2]
    maximum=dose.max(1)
    ties=np.isclose(dose,maximum[:,None],atol=1e-18,rtol=1e-12).sum(1)!=1
    leader=dose.argmax(1).astype(int);leader[ties]=-1
    per_bin=area.sum(2)
    centroid=np.divide(per_bin@MIDPOINTS,total,out=np.full(len(total),500.),where=total>0)
    cumulative=per_bin.cumsum(1)
    quantiles=[]
    for q in (.25,.5,.75):
        at=(cumulative>=q*total[:,None]).argmax(1)
        previous=np.where(at>0,cumulative[np.arange(len(total)),np.maximum(at-1,0)],0.)
        phase=np.divide(q*total-previous,per_bin[np.arange(len(total)),at],out=np.zeros(len(total)),where=per_bin[np.arange(len(total)),at]>0)
        moment=BOUNDARIES[at]+np.clip(phase,0,1)*(WIDTHS[at]*DT_MS)
        moment[total==0]=500.
        quantiles.append(moment)
    entropy=-np.sum(shares*np.log(np.maximum(shares,1e-15)),axis=1)/np.log(k)
    first_nonzero=np.where(total>0,BOUNDARIES[(per_bin>0).argmax(1)],500.)
    features=np.column_stack((np.log1p(dose*1e5),shares[:,:-1],np.log1p(total*1e5),strength,entropy,
                             centroid/500.,*(value/500. for value in quantiles),first_nonzero/500.))
    names=([f"log_dose_{c}" for c in range(k)]+[f"share_{c}" for c in range(k-1)]+
           ["log_total_dose","winner_margin_fraction","share_entropy","temporal_centroid",
            "charge_t25","charge_t50","charge_t75","first_input_time"])
    return dict(rates=rates,endpoint=endpoint,area=area,dose=dose,total=total,shares=shares,
                strength=strength,leader=leader,centroid_ms=centroid,t50_ms=quantiles[1],
                features=features,feature_names=names)


def load(task,manifest):
    folder=POOLS/task
    provenance=read(pin(folder/"input_provenance.json"))
    source=pin(SOURCE/f"conv3_first_bin_{task}.npz",provenance["first_bin_cache_sha256"])
    with np.load(source,allow_pickle=False) as z:
        first=z["first_bin"]
        assert z["checkpoint_sha256"].item()==provenance["checkpoint"]["checkpoint_sha256"]
        assert z["activation_sha256"].item()==provenance["checkpoint"]["activation_sha256"]
    with np.load(pin(folder/"pool_activity_all_test.npz"),allow_pickle=False) as z:
        classes=z["classes"].tolist();labels=z["labels"];noise=z["noise"];objects=z["object_id"];fold=z["fold"];sources=z["source_id"]
        saved_counts=z["specific_pool_first_event_counts"]
        saved_held=z["held_object_score_fraction"]
    pools=read(pin(folder/"per_noise_pools.json"));unions=read(pin(folder/"class_unions.json"))
    specific={(p["class_name"],p["noise"]):p["neuron_ids_0"] for p in pools}
    uniform={(u["class_name"],float(level)):u["neuron_ids_0"] for u in unions for level in LEVELS}
    fixed=fractions(first,noise,specific,classes)
    for p in pools:
        keep=noise==p["noise"];c=classes.index(p["class_name"])
        np.testing.assert_allclose(fixed[keep,:,c]*p["neuron_count"],saved_counts[keep,:,c],atol=1e-12,rtol=0)
    arm=dict(delivered_specific=feature_set(fixed),delivered_union=feature_set(fractions(first,noise,uniform,classes)))
    models=read(pin(folder/"held_object_models.json"))
    held_fractions=np.zeros_like(fixed);fold_features={}
    for f in range(5):
        groups={(m["class_name"],m["noise"]):m["neuron_ids_0"] for m in models if m["fold"]==f}
        assert len(groups)==5*len(classes)
        for m in (m for m in models if m["fold"]==f):
            expected=np.flatnonzero((fold==f)&(noise==m["noise"]))
            assert np.array_equal(expected,m["held_row_indices"])
        response=fractions(first,noise,groups,classes)
        held_fractions[fold==f]=response[fold==f]
        fold_features[f]=feature_set(response)["features"]
    np.testing.assert_allclose(held_fractions.sum(1),saved_held,atol=3e-8,rtol=0)
    arm["object_held_specific"]=feature_set(held_fractions)
    spec=manifest["datasets"][task]
    path=pin(spec["path"],spec["sha256"])
    people=set()
    with path.open(encoding="utf-8-sig",newline="") as stream:
        records=list(csv.DictReader(stream))
    for row in records: people.add(row["subject_id"])
    people=sorted(people)
    assert len(people)==20
    who={name:i for i,name in enumerate(people)}
    panel=np.full((len(first),20,len(classes)+2),np.nan)
    seen=np.zeros((len(first),20),bool)
    for row in records:
        i=int(row["vision_sample_index"]);person=who[row["subject_id"]]
        assert row["task"]==task and row["source_id"]==sources[i]
        assert int(row["true_label_vision"])==labels[i] and abs(float(row["noise_level"])-noise[i])<1e-12
        assert all(row[key].lower()=="true" for key in ("valid_choice","valid_DT","valid_RT"))
        assert not seen[i,person]
        choice=int(row["choice_vision"]);dt=float(row["decision_time_s"]);rt=float(row["reaction_time_s"])
        assert 0<=choice<len(classes) and 0<dt<rt and np.isfinite([dt,rt]).all()
        panel[i,person,:len(classes)]=np.eye(len(classes))[choice]
        panel[i,person,-2:]=dt,rt
        seen[i,person]=True
    assert len(records)==manifest["tasks"][task]["retained_rows"] and seen.any(1).all()
    # The input-image metadata match is exact; random-noise pixel identity in the human experiment is not established.
    return dict(task=task,classes=classes,labels=labels,noise=noise,objects=objects,fold=fold,
        sources=sources,arms=arm,fold_features=fold_features,panel=panel,people=people,observations=len(records),
        n_per_image=seen.sum(1),human=np.nanmean(panel,axis=1))


def direct(task,arm_name,arm,human=None):
    labels,noise,classes=task["labels"],task["noise"],task["classes"]
    human=task["human"] if human is None else human
    k=len(classes);n=len(labels)
    p=human[:,:k];accuracy=p[np.arange(n),labels]
    leader=arm["leader"];agreement=np.zeros(n);resolved=leader>=0
    agreement[resolved]=p[np.flatnonzero(resolved),leader[resolved]]
    other=arm["shares"].copy();other[np.arange(n),labels]=-np.inf
    true_margin=arm["shares"][np.arange(n),labels]-other.max(1)
    group=labels+len(classes)*np.searchsorted(LEVELS,noise)
    adjusted=group+5*len(classes)*task["fold"]
    majority=p.argmax(1)
    human_tie=np.isclose(p,p.max(1)[:,None],atol=1e-12,rtol=0).sum(1)>1
    cells=[]
    for level in LEVELS:
        for c,name in enumerate(classes):
            ids=(noise==level)&(labels==c)
            expected=p[ids].mean(0)
            predicted=np.array([np.mean(leader[ids]==j) for j in range(k)]+[np.mean(leader[ids]<0)])
            means=human[ids,-2:].mean(0)
            cells.append(dict(task=task["task"],arm=arm_name,class_name=name,noise_percent=round(level*100),images=int(ids.sum()),
                human_accuracy=float(expected[c]),input_leader_accuracy=float(np.mean(leader[ids]==c)),
                agreement_with_human_choices=float(agreement[ids].mean()),
                confusion_jsd_bits=jsd(predicted,np.r_[expected,0.]),
                human_DT_s=float(means[0]),human_RT_s=float(means[1]),
                input_winner_margin_fraction=float(arm["strength"][ids].mean()),
                input_true_class_margin_fraction=float(true_margin[ids].mean()),
                input_total_AMPA_charge_s=float(arm["total"][ids].mean()),
                input_centroid_ms=float(arm["centroid_ms"][ids].mean()),
                input_t50_ms=float(arm["t50_ms"][ids].mean()),
                winner_margin_vs_DT_r=corr(arm["strength"][ids],human[ids,-2]),
                winner_margin_vs_RT_r=corr(arm["strength"][ids],human[ids,-1]),
                true_margin_vs_human_accuracy_r=corr(true_margin[ids],accuracy[ids]),
                input_centroid_vs_DT_r=corr(arm["centroid_ms"][ids],human[ids,-2]),
                input_centroid_vs_RT_r=corr(arm["centroid_ms"][ids],human[ids,-1]),
                **{f"human_choice_{name}":float(expected[j]) for j,name in enumerate(classes)},
                **{f"input_leader_{name}":float(predicted[j]) for j,name in enumerate(classes)}))
    metrics=dict(task=task["task"],arm=arm_name,images=n,
        input_leader_accuracy=float(np.mean(leader==labels)),human_accuracy=float(accuracy.mean()),
        agreement_with_human_choices=float(agreement.mean()),
        agreement_with_unique_human_majority=float(np.mean(leader[~human_tie]==majority[~human_tie])),
        human_majority_ties=int(human_tie.sum()),input_leader_ties=int((leader<0).sum()),
        chance_agreement=1/k,accuracy_pattern_MAE_pp=float(100*np.mean([abs(row["human_accuracy"]-row["input_leader_accuracy"]) for row in cells])),
        confusion_jsd_bits=float(np.mean([row["confusion_jsd_bits"] for row in cells])),
        input_share_vs_human_fraction_Brier=float(np.square(arm["shares"]-p).sum(1).mean()),
        input_margin_vs_human_accuracy_Pearson_r=corr(true_margin,accuracy),
        input_margin_vs_human_accuracy_within_class_noise_r=corr(demean(true_margin,group),demean(accuracy,group)),
        input_margin_vs_human_accuracy_within_fold_class_noise_r=corr(demean(true_margin,adjusted),demean(accuracy,adjusted)),
        winner_margin_vs_DT_Pearson_r=corr(arm["strength"],human[:,-2]),
        winner_margin_vs_RT_Pearson_r=corr(arm["strength"],human[:,-1]),
        winner_margin_vs_DT_within_class_noise_r=corr(demean(arm["strength"],group),demean(human[:,-2],group)),
        winner_margin_vs_RT_within_class_noise_r=corr(demean(arm["strength"],group),demean(human[:,-1],group)))
    correlations=[]
    signals=dict(winner_margin_fraction=arm["strength"],total_AMPA_charge=arm["total"],input_centroid_ms=arm["centroid_ms"],input_t50_ms=arm["t50_ms"],true_class_margin_fraction=true_margin)
    endpoints=dict(choice_accuracy=accuracy,DT=human[:,-2],RT=human[:,-1])
    for signal_name,x in signals.items():
        for endpoint,y in endpoints.items():
            cell_x=np.array([x[(noise==lv)&(labels==c)].mean() for lv in LEVELS for c in range(k)])
            cell_y=np.array([y[(noise==lv)&(labels==c)].mean() for lv in LEVELS for c in range(k)])
            correlations.append(dict(task=task["task"],arm=arm_name,input_feature=signal_name,human_endpoint=endpoint,
                image_Pearson_r=corr(x,y),image_Spearman_r=corr(rankdata(x),rankdata(y)),
                within_class_noise_Pearson_r=corr(demean(x,group),demean(y,group)),
                within_fold_class_noise_Pearson_r=corr(demean(x,adjusted),demean(y,adjusted)),
                class_noise_cell_Pearson_r=corr(cell_x,cell_y)))
    return metrics,cells,correlations


def ridge_fit(x,y,predict):
    center=x.mean(0);scale=np.maximum(x.std(0),1e-5)
    z=(x-center)/scale;zp=(predict-center)/scale
    offset=y.mean(0)
    gram=z.T@z/len(z);gram.flat[::len(gram)+1]+=RIDGE
    beta=solve(gram,z.T@(y-offset)/len(z),assume_a="pos")
    return zp@beta+offset,dict(center=center.tolist(),scale=scale.tolist(),beta=beta.tolist(),offset=offset.tolist(),ridge=RIDGE)


def simplex(x):
    ordered=np.sort(x,axis=1)[:,::-1]
    offsets=(ordered.cumsum(1)-1.)/np.arange(1,x.shape[1]+1)
    last=(ordered>offsets).sum(1)-1
    return np.maximum(x-offsets[np.arange(len(x)),last,None],0.)


def score_probe(pred,human,labels,noise,k):
    cells=[]
    for lv in LEVELS:
        for c in range(k):
            use=(noise==lv)&(labels==c)
            pp,hh=pred[use].mean(0),human[use].mean(0)
            cells.append(dict(jsd_bits=jsd(pp[:k],hh[:k]),accuracy_abs_error_pp=100*abs(pp[c]-hh[c]),
                DT_abs_error_s=abs(pp[-2]-hh[-2]),RT_abs_error_s=abs(pp[-1]-hh[-1])))
    result=dict(choice_image_Brier=float(np.square(pred[:,:k]-human[:,:k]).sum(1).mean()),
        choice_cell_JSD_bits=float(np.mean([row["jsd_bits"] for row in cells])),
        choice_cell_accuracy_MAE_pp=float(np.mean([row["accuracy_abs_error_pp"] for row in cells])))
    for at,name in ((-2,"DT"),(-1,"RT")):
        actual=human[:,at];estimated=pred[:,at]
        result[name]=dict(image_MAE_s=float(np.abs(estimated-actual).mean()),
            image_RMSE_s=float(np.sqrt(np.square(estimated-actual).mean())),
            image_Pearson_r=corr(estimated,actual),image_Spearman_r=corr(rankdata(estimated),rankdata(actual)),
            image_R2=float(1.-np.square(estimated-actual).sum()/np.square(actual-actual.mean()).sum()),
            cell_MAE_s=float(np.mean([row[name+"_abs_error_s"] for row in cells])))
    return result


def crossfit_probe(task):
    n,k=len(task["labels"]),len(task["classes"])
    p_order=sorted(range(20),key=lambda p:sha256(("conv3-pool-behavior-v1|"+task["people"][p]).encode()).digest())
    p_fold=np.empty(20,int)
    for f,people in enumerate(np.array_split(p_order,5)): p_fold[people]=f
    outputs={name:np.full((n,5,k+2),np.nan) for name in ("input_probe","input_plus_noise_probe","global_mean","known_noise_mean")}
    observed=np.full((n,5,k+2),np.nan)
    models=[]
    for f in range(5):
        train=task["fold"]!=f;held=~train
        assert set(task["objects"][train]).isdisjoint(set(task["objects"][held]))
        x=task["fold_features"][f]
        for pf in range(5):
            participants=p_fold!=pf
            train_h=np.nanmean(task["panel"][:,participants],axis=1)
            test_h=np.nanmean(task["panel"][:,~participants],axis=1)
            assert np.isfinite(train_h).all() and np.isfinite(test_h).all()
            y=np.column_stack((train_h[:,:k],np.log(train_h[:,-2]),np.log(train_h[:,-1]-train_h[:,-2])))
            fitted,parameters=ridge_fit(x[train],y[train],x)
            # TRAIN residual smearing keeps positive arithmetic time predictions.
            smear=np.exp(y[train,-2:]-fitted[train,-2:]).mean(0)
            mapped=np.exp(np.clip(fitted[held,-2:],-12,12))*smear
            estimate=np.column_stack((simplex(fitted[held,:k]),mapped[:,0],mapped.sum(1)))
            outputs["input_probe"][held,pf]=estimate
            outputs["global_mean"][held,pf]=train_h[train].mean(0)
            local=np.stack([train_h[train&(task["noise"]==lv)].mean(0) for lv in LEVELS])
            outputs["known_noise_mean"][held,pf]=local[np.searchsorted(LEVELS,task["noise"][held])]
            # A separate probe controls for noise through unpenalized TRAIN
            # noise-specific offsets. Its only added predictors are currents.
            noise_index=np.searchsorted(LEVELS,task["noise"])
            noise_x=np.stack([x[train&(noise_index==lv)].mean(0) for lv in range(5)])
            noise_y=np.stack([y[train&(noise_index==lv)].mean(0) for lv in range(5)])
            centered_x=x-noise_x[noise_index]
            centered_y=y-noise_y[noise_index]
            residual,noise_parameters=ridge_fit(centered_x[train],centered_y[train],centered_x)
            with_noise=residual+noise_y[noise_index]
            local_smear=np.stack([np.exp(y[train&(noise_index==lv),-2:]-with_noise[train&(noise_index==lv),-2:]).mean(0) for lv in range(5)])
            times=np.exp(np.clip(with_noise[held,-2:],-12,12))*local_smear[noise_index[held]]
            outputs["input_plus_noise_probe"][held,pf]=np.column_stack((simplex(with_noise[held,:k]),times[:,0],times.sum(1)))
            observed[held,pf]=test_h[held]
            models.append(dict(object_fold=f,participant_fold=pf,training_images=int(train.sum()),held_images=int(held.sum()),
                training_participants=int(participants.sum()),held_participants=int((~participants).sum()),
                time_smearing=smear.tolist(),parameters=parameters,
                noise_controlled=dict(noise_feature_offsets=noise_x.tolist(),noise_target_offsets=noise_y.tolist(),
                    time_smearing_by_noise=local_smear.tolist(),parameters=noise_parameters)))
    assert all(np.isfinite(values).all() for values in (*outputs.values(),observed))
    # Average five independent held-participant group predictions per held image.
    actual=observed.mean(1)
    scores={name:score_probe(pred.mean(1),actual,task["labels"],task["noise"],k) for name,pred in outputs.items()}
    reference=outputs["known_noise_mean"].mean(1)
    for probe_name in ("input_probe","input_plus_noise_probe"):
        predicted=outputs[probe_name].mean(1)
        for at,name in ((-2,"DT"),(-1,"RT")):
            scores[probe_name][name]["R2_relative_to_noise_only"]=float(1.-np.square(predicted[:,at]-actual[:,at]).sum()/np.square(reference[:,at]-actual[:,at]).sum())
        scores[probe_name]["choice_Brier_improvement_over_noise_only"]=float(scores["known_noise_mean"]["choice_image_Brier"]-scores[probe_name]["choice_image_Brier"])
    return scores,outputs,observed,models


def uncertainty(task):
    rng=np.random.default_rng(20261120+len(task["classes"]))
    arms=task["arms"]
    store={arm:dict(agreement=[],choice_r=[],DT_r=[],RT_r=[]) for arm in arms}
    groups={name:np.flatnonzero(task["objects"]==name) for name in np.unique(task["objects"])}
    by_class=[[name for name in groups if name.split("/")[0]==c] for c in task["classes"]]
    labels=task["labels"];n=len(labels);k=len(task["classes"])
    true_margins={}
    for name,arm in arms.items():
        other=arm["shares"].copy();other[np.arange(n),labels]=-np.inf
        true_margins[name]=arm["shares"][np.arange(n),labels]-other.max(1)
    for _ in range(BOOTSTRAPS):
        ids=np.concatenate([groups[str(obj)] for names in by_class for obj in rng.choice(names,len(names),replace=True)])
        people=rng.integers(0,20,20)
        human=np.nanmean(task["panel"][:,people],axis=1)
        accuracy=human[np.arange(n),labels]
        for name,arm in arms.items():
            chosen=arm["leader"][ids];valid=chosen>=0
            agreement=np.zeros(len(ids));agreement[valid]=human[ids[valid],chosen[valid]]
            store[name]["agreement"].append(float(agreement.mean()))
            store[name]["choice_r"].append(corr(true_margins[name][ids],accuracy[ids]))
            store[name]["DT_r"].append(corr(arm["strength"][ids],human[ids,-2]))
            store[name]["RT_r"].append(corr(arm["strength"][ids],human[ids,-1]))
    intervals={arm:{name:np.nanpercentile([v if v is not None else np.nan for v in values],[2.5,97.5]).tolist() for name,values in measures.items()} for arm,measures in store.items()}
    consistency={name:[] for name in ("choice_accuracy","DT","RT")}
    for _ in range(200):
        ordered=rng.permutation(20)
        a,b=[np.nanmean(task["panel"][:,p],axis=1) for p in (ordered[:10],ordered[10:])]
        consistency["choice_accuracy"].append(corr(a[np.arange(n),labels],b[np.arange(n),labels]))
        for at,name in ((-2,"DT"),(-1,"RT")): consistency[name].append(corr(a[:,at],b[:,at]))
    consistency={key:dict(median_r=float(np.nanmedian(values)),split_percentiles_2_5_97_5=np.nanpercentile(values,[2.5,97.5]).tolist()) for key,values in consistency.items()}
    return dict(conditional_fixed_predictions_object_and_participant_bootstrap_95_percent=intervals,
        bootstrap_draws=BOOTSTRAPS,conditioning="Neuron pools fixed to each saved arm; these intervals do not refit the pools or readout.",
        human_half_to_half_consistency=consistency,human_consistency_splits=200)


def paired_probe_intervals(task,predictions,observed):
    rng=np.random.default_rng(6132026+len(task["classes"]))
    units={obj:np.flatnonzero(task["objects"]==obj) for obj in np.unique(task["objects"])}
    strata=[[obj for obj in units if obj.split("/")[0]==name] for name in task["classes"]]
    draws={name:dict(MAE_improvement_s=[],relative_R2=[]) for name in ("DT","RT")}
    for _ in range(BOOTSTRAPS):
        ids=np.concatenate([units[str(obj)] for group in strata for obj in rng.choice(group,len(group),replace=True)])
        groups=rng.integers(0,5,5)
        actual=observed[ids][:,groups].mean(1)
        base=predictions["known_noise_mean"][ids][:,groups].mean(1)
        proposed=predictions["input_plus_noise_probe"][ids][:,groups].mean(1)
        for at,name in ((-2,"DT"),(-1,"RT")):
            draws[name]["MAE_improvement_s"].append(float(np.abs(base[:,at]-actual[:,at]).mean()-np.abs(proposed[:,at]-actual[:,at]).mean()))
            draws[name]["relative_R2"].append(float(1.-np.square(proposed[:,at]-actual[:,at]).sum()/np.square(base[:,at]-actual[:,at]).sum()))
    return dict(draws=BOOTSTRAPS,method="Paired object-within-class and held-participant-group bootstrap, conditional on the 25 saved fitted models and five participant groups; no retraining.",
        intervals_95_percent={endpoint:{key:np.percentile(values,[2.5,97.5]).tolist() for key,values in entries.items()} for endpoint,entries in draws.items()})


def analyze(task):
    cells=[];metrics=[];correlations=[];horizons=[]
    folder=OUT/task["task"];folder.mkdir(exist_ok=True)
    for name,arm in task["arms"].items():
        score,these_cells,these_correlations=direct(task,name,arm)
        metrics.append(score);cells.extend(these_cells);correlations.extend(these_correlations)
        np.savez_compressed(folder/f"{name}_inputs.npz",index=np.arange(len(task["labels"])),classes=np.array(task["classes"]),
            labels=task["labels"],noise=task["noise"],source_id=task["sources"],object_fold=task["fold"],tick_edges=EDGES,
            equivalent_input_hz=arm["rates"],bin_end_expected_AMPA_state=arm["endpoint"],bin_integral_expected_AMPA_state_s=arm["area"],
            total_charge_by_channel=arm["dose"],relative_charge_share=arm["shares"],input_feature_values=arm["features"],
            feature_names=np.array(arm["feature_names"]),units="Equivalent pool-average rates and normalized isolated AMPA drive; no membrane voltage/current in pA.")
        for horizon in range(50,501,50):
            _,area=ampa(arm["rates"],horizon)
            prefix=arm.copy();prefix["dose"]=area.sum(1);prefix["total"]=prefix["dose"].sum(1)
            prefix["shares"]=np.divide(prefix["dose"],prefix["total"][:,None],out=np.full_like(prefix["dose"],1/len(task["classes"])),where=prefix["total"][:,None]>0)
            leader=prefix["dose"].argmax(1)
            ties=np.isclose(prefix["dose"],prefix["dose"].max(1)[:,None],atol=1e-18,rtol=1e-12).sum(1)>1
            leader[ties]=-1;prefix["leader"]=leader
            ordered=np.sort(prefix["shares"],axis=1);prefix["strength"]=ordered[:,-1]-ordered[:,-2]
            result,_,_=direct(task,name,prefix)
            horizons.append(dict(task=task["task"],arm=name,horizon_ms=horizon,
                **{key:result[key] for key in ("input_leader_accuracy","agreement_with_human_choices","accuracy_pattern_MAE_pp","confusion_jsd_bits","input_margin_vs_human_accuracy_Pearson_r","winner_margin_vs_DT_Pearson_r","winner_margin_vs_RT_Pearson_r")}))
    probe,raw_predictions,observed,models=crossfit_probe(task)
    np.savez_compressed(HERE/f"{task['task']}_private_probe_predictions.npz",observed=observed,**raw_predictions)
    write(folder/"probe_models.json",dict(feature_names=task["arms"]["object_held_specific"]["feature_names"],models=models))
    write(folder/"direct_metrics.json",metrics)
    csv_write(folder/"class_noise_summary.csv",cells)
    csv_write(folder/"raw_input_correlations.csv",correlations)
    csv_write(folder/"prefix_diagnostics.csv",horizons)
    intervals=uncertainty(task)
    intervals["probe_increment_over_known_noise"]=paired_probe_intervals(task,raw_predictions,observed)
    write(folder/"uncertainty.json",intervals)
    write(folder/"probe_metrics.json",probe)
    probe_cells=[]
    actual=observed.mean(1)
    k=len(task["classes"])
    for name,values in raw_predictions.items():
        predicted=values.mean(1)
        for level in LEVELS:
            for c,class_name in enumerate(task["classes"]):
                keep=(task["labels"]==c)&(task["noise"]==level)
                p,h=predicted[keep].mean(0),actual[keep].mean(0)
                probe_cells.append(dict(task=task["task"],arm=name,class_name=class_name,noise_percent=round(level*100),images=int(keep.sum()),
                    human_accuracy=float(h[c]),predicted_accuracy=float(p[c]),choice_JSD_bits=jsd(p[:k],h[:k]),
                    human_DT_s=float(h[-2]),predicted_DT_s=float(p[-2]),DT_image_MAE_s=float(np.abs(predicted[keep,-2]-actual[keep,-2]).mean()),
                    human_RT_s=float(h[-1]),predicted_RT_s=float(p[-1]),RT_image_MAE_s=float(np.abs(predicted[keep,-1]-actual[keep,-1]).mean())))
        own=[row for row in probe_cells if row["arm"]==name]
        for endpoint in ("DT","RT"):
            np.testing.assert_allclose(np.mean([row[endpoint+"_image_MAE_s"] for row in own]),probe[name][endpoint]["image_MAE_s"],rtol=0,atol=1e-12)
    csv_write(folder/"probe_class_noise_metrics.csv",probe_cells)
    image_rows=[]
    for i in range(len(task["labels"])):
        image_rows.append(dict(index=i,source_id=task["sources"][i],noise=float(task["noise"][i]),class_name=task["classes"][task["labels"][i]],
            human_observations=int(task["n_per_image"][i]),human_accuracy=float(task["human"][i,task["labels"][i]]),
            human_DT_s=float(task["human"][i,-2]),human_RT_s=float(task["human"][i,-1]),
            object_held_input_leader=int(task["arms"]["object_held_specific"]["leader"][i]),
            object_held_probe_DT_s=float(raw_predictions["input_probe"][i,:,-2].mean()),
            object_held_probe_RT_s=float(raw_predictions["input_probe"][i,:,-1].mean())))
    csv_write(folder/"image_aggregate_comparison.csv",image_rows)
    counts=task["human"][:,:len(task["classes"])]*task["n_per_image"][:,None]
    pair_agreement=np.sum(counts*(counts-1.),axis=1)/(task["n_per_image"]*(task["n_per_image"]-1))
    return dict(classes=task["classes"],images=len(task["labels"]),participants=20,observations=task["observations"],
        minimum_observations_per_image=int(task["n_per_image"].min()),maximum_observations_per_image=int(task["n_per_image"].max()),
        direct=metrics,probe=probe,uncertainty=intervals,
        current_range=dict(equivalent_rate_max_hz=max(float(a["rates"].max()) for a in task["arms"].values()),
            normalized_AMPA_state_max=max(float(a["endpoint"].max()) for a in task["arms"].values())),
        human_means=dict(accuracy=float(task["human"][np.arange(len(task["labels"])),task["labels"]].mean()),
            DT_s=float(task["human"][:,-2].mean()),RT_s=float(task["human"][:,-1].mean()),
            different_person_same_image_choice_agreement=float(pair_agreement.mean())))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(schema="selected_conv3_pool_input_behavior_diagnostic_v1",date="2026-11-20",
        source_pools=str(POOLS),arms=["delivered_specific","delivered_union","object_held_specific"],primary_arm="object_held_specific",
        human_dataset="Current user-selected DT3+C1, endpoint-valid choice/DT/RT, no new exclusion or transformation of measured values.",
        current_mapping="Each pool's first events divided by pool size, then by physical bin duration: nu_Hz=1000*(count/pool_size)/width_ms. No learned class gain, per-image normalization, or behavior-dependent gain.",
        physical_clock="Original 30 ordered latency bins mapped to the project's 50..550ms input window with rounded 0.1ms ticks. This is an explicit time-mapping assumption, not a measured Conv3 millisecond clock.",
        synapse=dict(tau_AMPA_ms=TAU_MS,jump=JUMP,dt_ms=DT_MS,units="Normalized isolated expected AMPA state; no membrane voltage or current in pA.",integration="Exact Euler expectation and exact within-bin geometric sum, checked against tick-by-tick recurrence."),
        direct_choice="Strict largest integrated AMPA input, ties unresolved; compare leader with human choice frequencies and confusion patterns. Relative input shares are diagnostic shares, not calibrated behavioral probabilities.",
        raw_timing="Correlate prespecified input winner-margin, total charge, temporal centroid and half-charge time with mean human DT/RT; report all features, both Pearson/Spearman, and within class/noise associations.",
        time_probe="Separate fixed-ridge exploratory decoder on input features only. Choice fractions projected to simplex; positive log-DT/log(RT-DT), TRAIN smearing, RT=DT+post. Not native Wang timing.",
        ridge_penalty=RIDGE,outer_validation="5 original pool-selection object folds crossed with 5 held participant groups, 25 fits per task. Pool selection uses outer TRAIN objects only; the same fold-selected pools generate TRAIN and held inputs. No human labels enter neuron selection.",
        probe_controls=["TRAIN global mean","TRAIN known-noise mean"],
        noise_controlled_probe="Separate input-plus-noise probe: subtract TRAIN noise-specific feature and transformed-target means, ridge-fit current residuals, restore noise target offsets, and apply TRAIN per-noise time smearing. Noise offsets are unpenalized; no held targets enter them.",
        weighting="Direct metrics: equal images with available-person means. Probe metrics: equal images, each image averaged over its five held-participant groups. All probe arms and controls use identical observed groups.",
        frozen_snn_history="The frozen SNN saw other views of these physical objects; object holdout concerns pool selection and diagnostic readout only.",
        delivered_arms_scope="Delivered specific and union pools were selected from all requested TEST labels and are descriptive only.",
        pairing_limitation="All task/source/class/noise/image-index metadata verified; exact random-noise pixel identity of the human presentation versus current image bytes is not independently established.",
        uncertainty="1000 object-within-class and participant bootstrap draws, conditional on fixed fitted predictions; 200 random half-participant splits describe human consistency, not a corrected ceiling.",
        privacy="Raw human rows and participant identifiers stay local and are not exported in the report. Image-level outputs contain aggregates only.",
        no_new_SNN_training=True,new_Wang_simulations=0,active_fits_or_currents_changed=False)
    write(OUT/"protocol.json",protocol)
    check_ampa_formula()
    manifest=read(pin(ROOT/"output/behavioral_DT3_C1_20261118_01/dataset_manifest.json"))
    previous=read(pin(POOLS/"delivery_manifest.json"))
    for item in previous["files"]: pin(POOLS/item["path"],item["sha256"])
    report={}
    for name in ("3class","4class"):
        started=time.monotonic()
        task=load(name,manifest)
        report[name]=analyze(task)
        write(OUT/"report.partial.json",report)
        print(json.dumps(dict(task=name,status="complete",elapsed_s=round(time.monotonic()-started,2),primary=report[name]["direct"][-1],probe=report[name]["probe"]["input_probe"])),flush=True)
    write(OUT/"report.json",dict(schema=protocol["schema"],status="complete_verified",protocol=protocol,tasks=report,sources=PINS,
        numerical_validation=dict(AMPA_integral_vs_tick_recurrence="passed",released_full_pool_reconstruction="passed",held_pool_response_reconstruction="passed",original_input_manifest_hashes="passed",human_metadata_and_endpoint_coverage="passed"),
        code_sha256=digest(__file__)))


if __name__=="__main__":
    main()
