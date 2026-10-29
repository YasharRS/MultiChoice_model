"""Bounded empirical report layer and balanced summary matching, not a trial likelihood."""
from __future__ import annotations
from collections import Counter,defaultdict
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import expit,logit,ndtri,rel_entr
from scipy.stats import qmc

QUANTILES=np.asarray([.1,.25,.5,.75,.9])
PARAMETERS=("log_sD","sigma_D","mu_completion","sigma_completion","confidence_intercept","confidence_slope","sigma_confidence")
BOUNDS=np.asarray([(np.log(.01),np.log(10)),(0,2),(np.log(.05),np.log(10)),(0,1.5),(-10,10),(0,5),(0,3)],dtype=float)

def weighted_quantile(values,weights,quantiles=QUANTILES):
    values=np.asarray(values,dtype=float).ravel();weights=np.asarray(weights,dtype=float).ravel()
    if values.shape!=weights.shape or not len(values) or not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights<0) or weights.sum()<=0:raise ValueError("Invalid weighted observations")
    order=np.argsort(values,kind="stable");v=values[order];w=weights[order];cdf=(np.cumsum(w)-.5*w)/w.sum()
    keep=w>0
    return np.interp(quantiles,cdf[keep],v[keep])

def balanced_weights(rows,human):
    """Equal condition, subject, source and within-source repetition weights."""
    groups=defaultdict(lambda:defaultdict(Counter))
    for r in rows:
        group=(float(r["noise_level"]),int(r["true_label_vision"] if human else r["label"]))
        subject=r["subject_id"] if human else "native"
        groups[group][subject][r["source_id"]]+=1
    weights=[]
    for r in rows:
        group=(float(r["noise_level"]),int(r["true_label_vision"] if human else r["label"]))
        subject=r["subject_id"] if human else "native";sources=groups[group][subject]
        weights.append(1/(len(groups)*len(groups[group])*len(sources)*sources[r["source_id"]]))
    weights=np.asarray(weights,dtype=float)
    if any("_resample_weight" in r for r in rows):
        weights*=np.asarray([r.get("_resample_weight",1.) for r in rows])
        for group in groups:
            ids=np.asarray([(float(r["noise_level"]),int(r["true_label_vision"] if human else r["label"]))==group for r in rows])
            if weights[ids].sum()<=0:raise ValueError("Bootstrap removed an entire condition")
            weights[ids]/=len(groups)*weights[ids].sum()
    return weights

def choice_matrix(rows,k,human,weights):
    groups=sorted({(float(r["noise_level"]),int(r["true_label_vision"] if human else r["label"])) for r in rows})
    index={g:i for i,g in enumerate(groups)};matrix=np.zeros((len(groups),k+2))
    for r,w in zip(rows,weights):
        group=(float(r["noise_level"]),int(r["true_label_vision"] if human else r["label"]))
        c=int(r["choice_vision"] if human else r["choice"])
        column=c if c>=0 else k if r["tie"] else k+1
        if not 0<=column<k+2:raise ValueError("Invalid response category")
        matrix[index[group],column]+=w
    matrix/=matrix.sum(axis=1,keepdims=True)
    return groups,matrix

@dataclass
class Target:
    rows:list
    k:int
    weights:np.ndarray
    groups:list
    matrix:np.ndarray
    continuous:dict
    norms:dict

def make_target(rows,k,norms=None):
    if not rows:raise ValueError("No human observations in this permitted split")
    if any(float(r["noise_level"])==0 for r in rows):raise ValueError("Human clean trials are not present in this study")
    weights=balanced_weights(rows,True);groups,matrix=choice_matrix(rows,k,True,weights)
    d=np.asarray([r["decision_time_s"] for r in rows]);rt=np.asarray([r["reaction_time_s"] for r in rows]);c=np.asarray([r["confidence_0_100"] for r in rows])
    if not np.isfinite(np.stack((d,rt,c))).all() or np.any(d<=0) or np.any(rt<d) or np.any((c<0)|(c>100)):raise ValueError("Invalid human time/confidence values")
    if norms is None:
        norms={name:max(.1,float(np.diff(weighted_quantile(np.log(value),weights,[.25,.75]))[0])) for name,value in (("DT",d),("RT",rt))}
    continuous={}
    for noise in sorted({r["noise_level"] for r in rows}):
        for correct in (False,True):
            ids=np.asarray([i for i,r in enumerate(rows) if r["noise_level"]==noise and bool(r["correct"])==correct and weights[i]>0],dtype=int)
            if len(ids):continuous[float(noise),correct]={"DT":weighted_quantile(np.log(d[ids]),weights[ids]),"RT":weighted_quantile(np.log(rt[ids]),weights[ids]),"C":weighted_quantile(c[ids],weights[ids])}
    return Target(rows,k,weights,groups,matrix,continuous,dict(norms))

@dataclass
class Native:
    rows:list
    k:int
    weights:np.ndarray
    groups:list
    matrix:np.ndarray
    valid_indices:np.ndarray
    log_latency:np.ndarray
    log_gap:np.ndarray
    group_indices:dict

def make_native(rows,k):
    if not rows or any(float(r["noise_level"])==0 for r in rows):raise ValueError("Human fitting requires noisy native rows only")
    weights=balanced_weights(rows,False);groups,matrix=choice_matrix(rows,k,False,weights)
    valid=np.asarray([i for i,r in enumerate(rows) if int(r["choice"])>=0],dtype=int)
    l=np.asarray([rows[i]["L_s"] for i in valid],dtype=float);gap=np.asarray([rows[i]["gap_hz"] for i in valid],dtype=float)
    if not np.isfinite(l).all() or not np.isfinite(gap).all() or np.any(l<0) or np.any(gap<0):raise ValueError("Bad native neural time/rate gap")
    gi={}
    for noise in sorted({r["noise_level"] for r in rows}):
        for correct in (False,True):gi[float(noise),correct]=np.asarray([j for j,i in enumerate(valid) if rows[i]["noise_level"]==noise and (rows[i]["choice"]==rows[i]["label"])==correct and weights[i]>0],dtype=int)
    return Native(rows,k,weights,groups,matrix,valid,np.log(np.maximum(l,.0001)),np.log1p(gap),gi)

@lru_cache(maxsize=8)
def quadrature(seed=0):
    u=qmc.Sobol(d=3,scramble=True,seed=seed).random_base2(6)
    return ndtri(np.clip(u,1e-12,1-1e-12))

def predict(theta,native,seed=0):
    theta=np.asarray(theta,dtype=float)
    if theta.shape!=(7,) or not np.isfinite(theta).all() or np.any(theta<BOUNDS[:,0]-1e-12) or np.any(theta>BOUNDS[:,1]+1e-12):raise ValueError("Observation parameters outside registered bounds")
    z=quadrature(seed)
    logd=theta[0]+native.log_latency[:,None]+theta[1]*z[None,:,0]
    logr=np.logaddexp(logd,theta[2]+theta[3]*z[None,:,1])
    confidence=100*expit(theta[4]+theta[5]*native.log_gap[:,None]+theta[6]*z[None,:,2])
    return dict(DT=logd,RT=logr,C=confidence)

def moments(target,native):
    if not len(native.valid_indices):raise ValueError("No unique native responses to calibrate")
    w=target.weights;v=native.weights[native.valid_indices];v=v/v.sum()
    def stats(x,weights):
        mean=float(np.sum(x*weights)/weights.sum());return mean,float(np.sum(np.square(x-mean)*weights)/weights.sum())
    d=np.log([r["decision_time_s"] for r in target.rows]);movement=np.log(np.maximum([r["reaction_time_s"]-r["decision_time_s"] for r in target.rows],.0001))
    c=logit(np.clip(np.asarray([r["confidence_0_100"] for r in target.rows])/100,1e-6,1-1e-6))
    md,vd=stats(d,w);ml,vl=stats(native.log_latency,v);mm,vm=stats(movement,w);mc,vc=stats(c,w);mg,vg=stats(native.log_gap,v)
    raw=np.asarray([md-ml,np.sqrt(max(0,vd-vl)),mm,np.sqrt(vm),mc-mg,1.,np.sqrt(max(0,vc-vg))])
    return np.clip(raw,BOUNDS[:,0],BOUNDS[:,1])

def native_quantiles(native,theta):
    pred=predict(theta,native);summary={}
    for group,ids in native.group_indices.items():
        if len(ids):
            weights=np.repeat(native.weights[native.valid_indices[ids]]/64,64)
            summary[group]={name:weighted_quantile(value[ids].ravel(),weights) for name,value in pred.items()}
    return summary

def summary_distance(target,groups,matrix,continuous):
    if target.groups!=groups:raise ValueError("Human/model condition coverage differs")
    midpoint=(target.matrix+matrix)/2
    choice=float(np.mean(np.sum(.5*rel_entr(target.matrix,midpoint)+.5*rel_entr(matrix,midpoint),axis=1))/np.log(2))
    errors={"DT":[],"RT":[],"C":[]}
    for group,human in target.continuous.items():
        for name in errors:
            if group not in continuous:errors[name].append(1.);continue
            q=continuous[group][name]
            scale=100. if name=="C" else target.norms[name]
            errors[name].append(float(np.mean(np.abs(q-human[name]))/scale))
    components={name:float(np.mean(values)) if values else 1. for name,values in errors.items()}
    total=(choice+(components["DT"]+components["RT"])/2+components["C"])/3
    return dict(total=float(total),choice_jsd=choice,DT_quantile=components["DT"],RT_quantile=components["RT"],confidence_quantile=components["C"],
        human_trials=len(target.rows),native_response_matrix=matrix.tolist(),human_response_matrix=target.matrix.tolist(),condition_groups=[list(g) for g in target.groups])

def loss(target,native,theta,details=False):
    result=summary_distance(target,native.groups,native.matrix,native_quantiles(native,theta))
    if not details:return result["total"]
    return dict(**result,native_paths=len(native.rows),unique_native_responses=len(native.valid_indices),
        observation_integration_points=64,integration_points_are_not_native_repetitions=True,
        time_error_cap=None,missing_response_group_penalty=1.)

def parameter_report(theta):
    t=np.asarray(theta,dtype=float)
    return dict(vector=t.tolist(),order=list(PARAMETERS),sD=float(np.exp(t[0])),sigma_D=float(t[1]),completion_median_s=float(np.exp(t[2])),
        sigma_completion=float(t[3]),confidence_intercept=float(t[4]),confidence_slope=float(t[5]),sigma_confidence=float(t[6]),
        interpretation="empirical observation calibration; not physiological nondecision time or synaptic inference")
