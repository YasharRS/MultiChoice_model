"""A fresh one-thread, bounded Powell attempt; no validation/holdout outcomes are loaded."""
from __future__ import annotations
import argparse,json,time,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .common import read,write,sha,fingerprint
from .cohort import permitted_rows
from .observation import make_target,make_native,loss,BOUNDS,parameter_report

def run(path):
    payload=read(path);out=Path(payload["output"]);started=time.monotonic();calls=0;last=0
    result=dict(schema="human_pilot_powell_attempt_v1",status="starting",request_sha256=sha(path),converged=False)
    try:
        root=Path(payload["cohort_root"])
        if sha(Path(__file__).with_name("observation.py"))!=payload["observation_sha256"] or sha(__file__)!=payload["worker_sha256"]:raise ValueError("Observation fitting implementation changed")
        if sha(root/"cohort.json")!=payload["cohort_sha256"] or sha(payload["endpoints"])!=payload["endpoints_sha256"]:raise ValueError("Fit inputs changed")
        if payload["training_role"] not in ("inner_fit","all_development"):raise ValueError("A fit cannot load validation or held-out outcomes")
        human=permitted_rows(root,payload["task"],payload["training_role"],payload["sources"])
        with Path(payload["endpoints"]).open(encoding="utf-8") as stream:native=[json.loads(line) for line in stream if line.strip()]
        sources=set(payload["sources"])
        native=[r for r in native if r["candidate"]==payload["candidate"] and r["threshold_hz"]==payload["threshold_hz"] and r["source_id"] in sources and r["phase"]!="repeat_check" and r["noise_level"]>0]
        target=make_target(human,payload["k"],payload["norms"]);view=make_native(native,payload["k"])
        if not len(view.valid_indices):raise ValueError("No native decisions to calibrate")
        def objective(theta):
            nonlocal calls,last
            now=time.monotonic()
            if now-started>payload["seconds"]:raise TimeoutError("Powell attempt time limit")
            value=loss(target,view,theta);calls+=1
            if now-last>=10:
                p=dict(status="running",evaluations=calls,objective=value,elapsed_seconds=now-started)
                write(out.with_suffix(".progress.json"),p);print("HUMAN_FIT_STEP "+json.dumps(p),flush=True);last=now
            return value
        initial_score=loss(target,view,np.asarray(payload["start"]))
        fitted=minimize(objective,np.asarray(payload["start"]),method="Powell",bounds=BOUNDS,
            options=dict(maxfev=2000,xtol=1e-3,ftol=1e-4))
        accepted=bool(fitted.success and np.isfinite(fitted.fun) and fitted.fun<=initial_score+1e-10)
        result.update(converged=accepted,optimizer_success=bool(fitted.success),initial_objective=float(initial_score),optimizer_message=str(fitted.message),evaluations=int(fitted.nfev))
        if accepted:
            result.update(status="converged",theta=fitted.x.tolist(),parameters=parameter_report(fitted.x),training_score=loss(target,view,fitted.x,True))
        else:result.update(status="rejected_regression" if fitted.success else "nonconverged",diagnostic_objective=float(fitted.fun))
    except Exception as exc:result.update(status="timed_out" if isinstance(exc,TimeoutError) else "failed",error=type(exc).__name__+": "+str(exc))
    result.update(wall_seconds=time.monotonic()-started,evaluations=calls);write(out,result)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--payload",type=Path,required=True);a=p.parse_args();r=run(a.payload)
    raise SystemExit(0 if r["converged"] else 2)
