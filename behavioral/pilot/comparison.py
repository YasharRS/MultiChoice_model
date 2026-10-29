"""Locked-model evaluation and crossed subject/source uncertainty.

The null predictor knows corruption level, but receives no image, true class,
neural output, or held-out response when constructing its response distribution.
True classes are used only to score all predictors in the same strata.
"""
from __future__ import annotations
from collections import Counter
import numpy as np
from .observation import (balanced_weights,weighted_quantile,make_target,make_native,
                          native_quantiles,summary_distance,loss)

METRICS=("total","choice_jsd","DT_quantile","RT_quantile","confidence_quantile")

def fit_null(development_rows):
    weights=balanced_weights(development_rows,True)
    fields=("noise_level","choice_vision","decision_time_s","reaction_time_s","confidence_0_100")
    return dict(schema="human_pilot_noise_only_null_v1",conditioning=["noise_level"],
                image_information=False,heldout_responses_used=False,
                rows=[dict(**{n:r[n] for n in fields},weight=float(w)) for r,w in zip(development_rows,weights)])

def null_summaries(model,groups,k):
    rows=model["rows"];matrices=[];continuous={}
    for noise,label in groups:
        selected=[r for r in rows if r["noise_level"]==noise]
        weights=np.asarray([r["weight"] for r in selected]);weights/=weights.sum()
        matrices.append(np.bincount([r["choice_vision"] for r in selected],weights=weights,minlength=k+2))
    for noise in sorted({g[0] for g in groups}):
        selected=[r for r in rows if r["noise_level"]==noise]
        weights=np.asarray([r["weight"] for r in selected]);weights/=weights.sum()
        labels=[label for level,label in groups if level==noise]
        choices=np.asarray([r["choice_vision"] for r in selected])
        for correct in (False,True):
            # Integrate over equally weighted true-class scoring strata. The
            # predictor itself has the same distribution in every true class.
            w=weights*sum((choices==label if correct else choices!=label) for label in labels)/len(labels)
            if w.sum()>0:
                continuous[noise,correct]={"DT":weighted_quantile(np.log([r["decision_time_s"] for r in selected]),w),
                    "RT":weighted_quantile(np.log([r["reaction_time_s"] for r in selected]),w),
                    "C":weighted_quantile([r["confidence_0_100"] for r in selected],w)}
    return np.asarray(matrices),continuous

def null_loss(target,model):
    matrix,continuous=null_summaries(model,target.groups,target.k)
    return summary_distance(target,target.groups,matrix,continuous)

def evaluate(human,neural,theta,norms,k,null=None):
    target=make_target(human,k,norms);native=make_native(neural,k)
    score=loss(target,native,theta,True)
    summary=dict(score=score,continuous=[])
    predicted=native_quantiles(native,theta)
    for group,truth in target.continuous.items():
        summary["continuous"].append(dict(noise_level=group[0],correct=group[1],
            human={name:value.tolist() for name,value in truth.items()},
            model={name:value.tolist() for name,value in predicted.get(group,{}).items()}))
    if null is not None:summary["null_score"]=null_loss(target,null)
    return summary

def crossed_bootstrap(human,models,norms,k,null,repetitions=200,seed=0,progress=None,deadline=None):
    """Resample subjects and within-class source images; never refit parameters.

    Source multiplicities are shared by humans and each neural comparator.
    Native random streams and the fixed Sobol points are not treated as new data.
    """
    import time
    rng=np.random.default_rng(seed);subjects=sorted({r["subject_id"] for r in human})
    sources={c:sorted({r["source_id"] for r in human if r["true_label_vision"]==c}) for c in range(k)}
    values={name:{m:[] for m in METRICS} for name in (*models,"noise_only_null")};errors=[]
    for iteration in range(repetitions):
        if deadline is not None and time.monotonic()>=deadline:break
        sub=Counter(rng.choice(subjects,len(subjects),replace=True).tolist());src=Counter()
        for ids in sources.values():src.update(rng.choice(ids,len(ids),replace=True).tolist())
        target=make_target([dict(r,_resample_weight=sub[r["subject_id"]]*src[r["source_id"]]) for r in human],k,norms)
        try:
            scores={"noise_only_null":null_loss(target,null)}
            for name,(neural,theta) in models.items():
                native=make_native([dict(r,_resample_weight=src[r["source_id"]]) for r in neural],k)
                scores[name]=loss(target,native,theta,True)
            for name,score in scores.items():
                for metric in METRICS:values[name][metric].append(score[metric])
        except ValueError as exc:errors.append(dict(iteration=iteration,error=str(exc)))
        if progress and (iteration+1)%10==0:progress(dict(bootstrap_done=iteration+1,bootstrap_planned=repetitions))
    completed=len(values["noise_only_null"]["total"])
    intervals={name:{metric:dict(median=float(np.median(v)),low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975)))
                     for metric,v in records.items() if v} for name,records in values.items()}
    paired={}
    if "selected" in values:
        for other in ("reference","noise_only_null"):
            if other in values and completed:
                delta=np.asarray(values["selected"]["total"])-values[other]["total"]
                paired[other]=dict(low=float(np.quantile(delta,.025)),median=float(np.median(delta)),high=float(np.quantile(delta,.975)),
                                  negative_favors="selected")
    return dict(method="crossed subjects and class-stratified source images; fixed calibration; percentile 95% intervals",
                requested=repetitions,completed=completed,status="complete" if completed==repetitions else "partial",
                intervals=intervals,paired_total_difference=paired,errors=errors,draws=values)

def neural_summary(rows,k):
    result=[]
    for noise in sorted({r["noise_level"] for r in rows}):
        group=[r for r in rows if r["noise_level"]==noise];matrix=np.zeros((k,k+2),dtype=int)
        for r in group:
            column=r["choice"] if r["choice"]>=0 else k if r["tie"] else k+1
            matrix[r["label"],column]+=1
        recall=np.diag(matrix[:,:k])/matrix.sum(axis=1)
        valid=[r for r in group if r["choice"]>=0]
        result.append(dict(noise_level=noise,n=len(group),confusion=matrix.tolist(),recall=recall.tolist(),
            accuracy=float(np.trace(matrix[:,:k])/len(group)),balanced_accuracy=float(recall.mean()),
            response_frequencies=(matrix.sum(axis=0)/len(group)).tolist(),
            unique_decisions=len(valid),ties=sum(r["tie"] for r in group),timeouts=sum(r["timeout"] for r in group),
            neural_latency_s_quantiles=np.quantile([r["L_s"] for r in valid],[.1,.25,.5,.75,.9]).tolist() if valid else None,
            winner_gap_hz_quantiles=np.quantile([r["gap_hz"] for r in valid],[.1,.25,.5,.75,.9]).tolist() if valid else None,
            mean_input_hz=np.mean([r["input_mean_hz"] for r in group],axis=0).tolist()))
    return result

def repeat_summary(rows,k):
    groups={}
    for r in rows:groups.setdefault((r["source_id"],r["noise_level"]),[]).append(r)
    results=[]
    for (source,noise),group in sorted(groups.items()):
        if len(group)!=5 or len({r["slot"] for r in group})!=5:raise ValueError("Repeat check lost a native trial or distinct slot")
        frequencies=Counter("tie" if r["tie"] else "timeout" if r["timeout"] else str(r["choice"]) for r in group)
        results.append(dict(source_id=source,noise_level=noise,label=group[0]["label"],n=5,slots=[r["slot"] for r in group],
                            response_frequencies={c:n/5 for c,n in frequencies.items()},
                            limitation="Five correlated-stream-policy native trials are a stability check, not precise image choice probabilities."))
    if len(results)!=k*4*2:raise ValueError("Repeat source coverage differs")
    return results
