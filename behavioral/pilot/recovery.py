"""Limited observation/readout recovery, explicitly distinct from biological identifiability."""
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from .common import write,read,THRESHOLDS
from .observation import make_native,make_target,predict,moments,loss,BOUNDS,parameter_report
from .fitting import read_endpoints

def run(reference_root,output,seconds=120):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    result=dict(schema="human_pilot_limited_recovery_v1",scope="synthetic reports on retained neural paths; not recovery of synaptic or continuous input parameters",tasks={})
    for task in ("3class","4class"):
        records=read_endpoints(Path(reference_root)/(task+"_endpoints.jsonl"));k=int(task[0])
        known=[r for r in records if r["threshold_hz"]==25 and r["choice"]>=0]
        # At most 40 paths, balanced across noise/class where available.
        known=sorted(known,key=lambda r:(r["noise_level"],r["label"],r["source_id"]))[:40]
        ids={(r["source_id"],r["noise_level"]) for r in known}
        view=make_native(known,k);true=np.array([np.log(.7),.25,np.log(.8),.3,-1.,.7,.3])
        predicted=predict(true,view,seed=7);human=[]
        for i,r in enumerate(known):
            for j in range(64):human.append(dict(source_id=r["source_id"],subject_id=f"synthetic{j%16}",noise_level=r["noise_level"],true_label_vision=r["label"],
                choice_vision=r["choice"],correct=r["choice"]==r["label"],decision_time_s=float(np.exp(predicted["DT"][i,j])),
                reaction_time_s=float(np.exp(predicted["RT"][i,j])),confidence_0_100=float(predicted["C"][i,j])))
        target=make_target(human,k);initial=moments(target,view)
        summary=dict(true=parameter_report(true),initial_score=loss(target,view,initial),synthetic_generation_seed=7,fitting_quadrature_seed=0,native_paths=len(known))
        jitter=qmc.Sobol(7,scramble=True,seed=0).random_base2(1)-.5
        starts=[initial,*[np.clip(initial+j*.2*(BOUNDS[:,1]-BOUNDS[:,0]),BOUNDS[:,0],BOUNDS[:,1]) for j in jitter]]
        attempts=[]
        for start in starts:
            started=time.monotonic();start_score=loss(target,view,start)
            def objective(theta):
                if time.monotonic()-started>seconds:raise TimeoutError("Limited recovery time budget")
                return loss(target,view,theta)
            try:
                fit=minimize(objective,start,method="Powell",bounds=BOUNDS,options=dict(maxfev=2000,xtol=1e-3,ftol=1e-4))
                accepted=bool(fit.success and np.isfinite(fit.fun) and fit.fun<=start_score+1e-10)
                attempts.append(dict(status="converged" if accepted else "rejected_regression" if fit.success else "nonconverged",converged=accepted,
                    start_score=float(start_score),objective=float(fit.fun),theta=fit.x.tolist() if accepted else None,evaluations=int(fit.nfev)))
            except TimeoutError:attempts.append(dict(status="timed_out",converged=False))
        good=[a for a in attempts if a["converged"]]
        summary["attempts"]=attempts
        if good:
            best=min(good,key=lambda a:a["objective"]);theta=np.asarray(best["theta"])
            summary.update(status="converged",recovered=parameter_report(theta),score=best["objective"],function_recovery_passed=best["objective"]<.05,
                normalized_parameter_errors=(np.abs(theta-true)/(BOUNDS[:,1]-BOUNDS[:,0])).tolist())
        else:summary.update(status="no_accepted_converged_fit",function_recovery_passed=False)
        scores=[]
        for h in THRESHOLDS:
            native=[r for r in records if r["threshold_hz"]==h and (r["source_id"],r["noise_level"]) in ids]
            v=make_native(native,k)
            try:theta=moments(target,v);scores.append(dict(threshold_hz=h,coarse_score=loss(target,v,theta)))
            except ValueError:scores.append(dict(threshold_hz=h,status="no_decisions"))
        good=[s for s in scores if "coarse_score" in s]
        minimum=min(s["coarse_score"] for s in good)
        recovered=min((s for s in good if s["coarse_score"]<=minimum+.001),key=lambda s:abs(s["threshold_hz"]-25))
        summary.update(readout_coarse_scores=scores,readout_recovered_threshold=recovered["threshold_hz"],readout_recovery_passed=recovered["threshold_hz"]==25,
            limitation="Only response-positive reference paths and a finite fixed native bank were tested; empirical parameters may remain non-identifiable.")
        result["tasks"][task]=summary
    write(output,result);return result
