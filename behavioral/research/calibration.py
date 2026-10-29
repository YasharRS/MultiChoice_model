"""TRAIN-fold confidence histogram matching and bounded parametric calibration."""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from behavioral.pilot.observation import (BOUNDS,weighted_quantile,predict,moments,
    summary_distance,parameter_report)

def fit_histogram(target,native):
    if not len(native.valid_indices):raise ValueError("No unique neural responses for confidence calibration")
    q=np.linspace(0,1,101)
    x=weighted_quantile(np.expm1(native.log_gap),native.weights[native.valid_indices],q)
    y=weighted_quantile([r["confidence_0_100"] for r in target.rows],target.weights,q)
    unique=np.unique(x)
    mapped=[float(np.interp(float(q[x==value].mean()),q,y)) for value in unique]
    return dict(kind="histogram",x=unique.tolist(),y=mapped,grid_points=101,
                conditioned_on=["neural_winner_runner_gap_hz"],labels_or_noise_in_mapping=False)

def predicted_quantiles(native,theta,confidence):
    prediction=predict(theta,native)
    if confidence["kind"]=="histogram":
        values=np.interp(np.expm1(native.log_gap),confidence["x"],confidence["y"])
        prediction["C"]=np.broadcast_to(values[:,None],(len(values),64))
    elif confidence["kind"]!="parametric":raise ValueError("Unknown confidence calibration")
    result={}
    for group,ids in native.group_indices.items():
        if len(ids):
            weights=np.repeat(native.weights[native.valid_indices[ids]]/64,64)
            result[group]={key:weighted_quantile(value[ids].ravel(),weights) for key,value in prediction.items()}
    return result

def score(target,native,calibration):
    value=summary_distance(target,native.groups,native.matrix,predicted_quantiles(native,calibration["theta"],calibration["confidence"]))
    value.update(native_paths=len(native.rows),unique_neural_responses=len(native.valid_indices),
                 time_quantile=(value["DT_quantile"]+value["RT_quantile"])/2)
    return value

def fit(target,native,kind,*,refine=False,deadline=None,progress=None):
    if kind not in ("histogram","parametric"):raise ValueError(kind)
    initial=moments(target,native)
    confidence=fit_histogram(target,native) if kind=="histogram" else dict(kind="parametric")
    template=dict(theta=initial.tolist(),confidence=confidence,parameters=parameter_report(initial))
    if not refine:
        template.update(status="moment_coarse_only",training=score(target,native,template));return template
    size=4 if kind=="histogram" else 7;bounds=BOUNDS[:size];jitter=qmc.Sobol(size,scramble=True,seed=0).random_base2(1)-.5
    starts=[initial[:size],*[np.clip(initial[:size]+j*.2*(bounds[:,1]-bounds[:,0]),bounds[:,0],bounds[:,1]) for j in jitter]]
    attempts=[]
    for index,start in enumerate(starts):
        end=min(time.monotonic()+120,deadline if deadline is not None else float("inf"));last=0;calls=0
        def objective(values):
            nonlocal calls,last
            now=time.monotonic()
            if now>=end:raise TimeoutError("Bounded calibration attempt")
            theta=initial.copy();theta[:size]=values;calls+=1
            value=score(target,native,dict(theta=theta,confidence=confidence))["total"]
            if progress and now-last>10:progress(dict(attempt=index,evaluations=calls,objective=value));last=now
            return value
        try:
            start_loss=objective(start)
            result=minimize(objective,start,method="Powell",bounds=bounds,options=dict(maxfev=2000,xtol=1e-3,ftol=1e-4))
            accepted=bool(result.success and np.isfinite(result.fun) and result.fun<=start_loss+1e-10)
            theta=initial.copy();theta[:size]=result.x
            attempts.append(dict(status="converged" if accepted else "rejected_regression" if result.success else "nonconverged",accepted=accepted,
                evaluations=int(result.nfev),start_objective=float(start_loss),diagnostic_objective=float(result.fun),theta=theta.tolist() if accepted else None))
        except TimeoutError:attempts.append(dict(status="timed_out",accepted=False,evaluations=calls))
    valid=[a for a in attempts if a["accepted"]]
    if not valid:return dict(status="no_converged_fit",attempts=attempts)
    best=min(valid,key=lambda a:a["diagnostic_objective"])
    template.update(status="converged",theta=best["theta"],parameters=parameter_report(best["theta"]),attempts=attempts)
    template["training"]=score(target,native,template);return template
