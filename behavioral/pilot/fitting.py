"""Local staged human fitting; never submit, publish, or change a neural weight."""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from .common import read,write,sha,fingerprint,artifact,BASE_RUN,THRESHOLDS
from .cohort import permitted_rows
from .observation import make_target,make_native,moments,loss,BOUNDS,parameter_report

def read_endpoints(path):
    with Path(path).open(encoding="utf-8") as stream:return [json.loads(line) for line in stream if line.strip()]

def background_gate(base,task):
    from decision.readout import causal_rates,threshold_readout
    inv=Path(base)/"calibrate-frozen/artifact_inventory"/f"calibrate-frozen-{task[0]}choice.json"
    result=read(artifact(inv,"comparison_outputs/result.json"))
    b=next(r for r in result["batches"] if r["candidate"]=="control-background_only-500")
    p=artifact(inv,f"comparison_outputs/batches/batch_{b['index']:04d}/activity.npz")
    with np.load(p,allow_pickle=False) as a:rates=causal_rates(a["pool_counts"]);t=a["time_ms"]
    records={}
    for h in THRESHOLDS:
        r=threshold_readout(rates,t,threshold_hz=h);false=int(np.sum((~r["timeout"])|r["pre_stimulus_crossing"]))
        records[str(h)]=dict(false_crossings=false,n=20,eligible=false<=1,source_activity_sha256=sha(p))
    return records

def tie_key(row):
    s=row["setting"]
    return s["gain"],s["contrast"],s["window_ms"],abs(row["threshold_hz"]-25),-row["threshold_hz"],s["id"]

def choose(rows):
    if not rows:raise ValueError("No eligible, successfully evaluated candidate")
    minimum=min(r["validation"]["total"] for r in rows)
    return min((r for r in rows if r["validation"]["total"]<=minimum+.001),key=tie_key)

def bounded_attempts(cohort_root,task,path,candidate,h,sources,norms,initial,folder,deadline,progress,training_role="inner_fit"):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);attempts=[]
    jitter=qmc.Sobol(7,scramble=True,seed=0).random_base2(1)-.5
    starts=[initial,*[np.clip(initial+j*.2*(BOUNDS[:,1]-BOUNDS[:,0]),BOUNDS[:,0],BOUNDS[:,1]) for j in jitter]]
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[2]),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",BLIS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    for i,start in enumerate(starts):
        remaining=deadline-time.monotonic()
        if remaining<5:raise TimeoutError("Local fitting stage deadline")
        payload=dict(task=task,k=int(task[0]),cohort_root=str(Path(cohort_root).resolve()),cohort_sha256=sha(Path(cohort_root)/"cohort.json"),
            endpoints=str(Path(path).resolve()),endpoints_sha256=sha(path),candidate=candidate,threshold_hz=h,sources=sorted(sources),norms=norms,
            training_role=training_role,start=np.asarray(start).tolist(),seconds=min(120,max(1,remaining-2)),output=str((folder/f"attempt{i}.json").resolve()),
            observation_sha256=sha(Path(__file__).with_name("observation.py")),worker_sha256=sha(Path(__file__).with_name("fit_worker.py")))
        request=folder/f"request{i}.json";out=Path(payload["output"])
        expected=fingerprint(payload)
        if out.exists() and request.exists() and read(request)==payload:
            cached=read(out)
            if cached.get("request_sha256")==sha(request):attempts.append(cached);continue
        elif out.exists() or request.exists():raise ValueError("Immutable fitting attempt inputs differ")
        write(request,payload)
        with (folder/f"attempt{i}.log").open("w") as stream:
            process=subprocess.Popen([sys.executable,"-u","-m","behavioral.pilot.fit_worker","--payload",str(request.resolve())],stdout=stream,stderr=subprocess.STDOUT,env=env)
            started=time.monotonic();last=0
            try:
                while process.poll() is None:
                    now=time.monotonic()
                    if now>=deadline or now-started>payload["seconds"]+2:process.kill();process.wait();break
                    if now-last>=10:
                        info={}
                        try:info=read(out.with_suffix(".progress.json"))
                        except (OSError,ValueError):pass
                        progress(dict(attempt=i,message="Powell",**{k:v for k,v in info.items() if k!="status"}));last=now
                    time.sleep(.2)
            finally:
                if process.poll() is None:process.kill();process.wait()
        if not out.exists():write(out,dict(status="timed_out",converged=False,request_sha256=sha(request)))
        attempts.append(read(out))
    converged=[a for a in attempts if a.get("converged") and a.get("status")=="converged"]
    return (min(converged,key=lambda a:a["training_score"]["total"]) if converged else None),attempts

def fit_stage(run_root,stage_root,task,seconds=2700):
    root=Path(run_root);stage_root=Path(stage_root);cohort_root=root/"human";cohort=read(cohort_root/"cohort.json")
    proof=read(stage_root/"verified/comparison.json")
    if proof["status"]!="verified" or proof["cohort_sha256"]!=sha(cohort_root/"cohort.json"):raise ValueError("Fit requires a verified bank and unchanged cohort")
    entry=next(j for j in proof["jobs"] if j["task"]==task);path=Path(entry["endpoint_path"])
    if sha(path)!=entry["endpoint_sha256"]:raise ValueError("Verified neural endpoints changed")
    native=read_endpoints(path);stage=proof["stage"]
    if stage not in ("screen","confirm"):raise ValueError("Expected a selection bank")
    out=stage_root/"cpu"/task
    if (out/"selection.json").exists():raise FileExistsError("Never overwrite a completed human selection")
    out.mkdir(parents=True,exist_ok=True);started=time.monotonic();deadline=started+seconds
    base=root.parents[1]/"kaggle_bridge_comparison"/BASE_RUN;gate=background_gate(base,task)
    source_sets={role:sorted({r["source_id"] for r in native if r["role"]==role}) for role in ("inner_fit","inner_validation")}
    reference=make_target(permitted_rows(cohort_root,task,"inner_fit"),int(task[0]))
    fit_target=make_target(permitted_rows(cohort_root,task,"inner_fit",source_sets["inner_fit"]),int(task[0]),reference.norms)
    validation_target=make_target(permitted_rows(cohort_root,task,"inner_validation",source_sets["inner_validation"]),int(task[0]),reference.norms)
    settings={r["candidate"]:r["setting"] for r in native};cases=[]
    def progress(detail):
        p=dict(status="running",task=task,stage=stage,elapsed_seconds=time.monotonic()-started,remaining_seconds=max(0,deadline-time.monotonic()),**detail)
        write(out/"progress.json",p);print("HUMAN_LOCAL "+json.dumps(p,separators=(",",":")),flush=True)
    status="complete"
    try:
        for candidate,setting in settings.items():
            for h in THRESHOLDS:
                if time.monotonic()>=deadline:raise TimeoutError("Local stage time limit")
                record=dict(setting=setting,threshold_hz=h,status="starting")
                progress(dict(candidate=candidate,threshold_hz=h,cases_done=len(cases),message="coarse moments" if stage=="screen" else "bounded Powell"))
                if not gate[str(h)]["eligible"]:
                    record.update(status="ineligible_background",background_gate=gate[str(h)]);cases.append(record);continue
                rows=[r for r in native if r["candidate"]==candidate and r["threshold_hz"]==h]
                nf=make_native([r for r in rows if r["role"]=="inner_fit"],int(task[0]));nv=make_native([r for r in rows if r["role"]=="inner_validation"],int(task[0]))
                try:theta=moments(fit_target,nf)
                except ValueError as exc:record.update(status="no_unique_training_response",error=str(exc));cases.append(record);continue
                if stage=="confirm":
                    best,attempts=bounded_attempts(cohort_root,task,path,candidate,h,source_sets["inner_fit"],reference.norms,theta,out/"fits"/candidate/f"h{h:g}",deadline,
                        lambda detail:progress(dict(candidate=candidate,threshold_hz=h,**detail)))
                    record["attempt_statuses"]=[dict(status=a["status"],converged=a["converged"]) for a in attempts]
                    if best is None:record["status"]="no_converged_fit";cases.append(record);continue
                    theta=np.asarray(best["theta"]);record["status"]="converged"
                else:record["status"]="moment_coarse_only"
                record.update(theta=theta.tolist(),parameters=parameter_report(theta),training=loss(fit_target,nf,theta,True),validation=loss(validation_target,nv,theta,True))
                cases.append(record);write(out/"cases_partial.json",cases)
    except TimeoutError as exc:status="partial";write(out/"local_limit.json",dict(reason=str(exc)))
    valid=[r for r in cases if r["status"] in ("converged","moment_coarse_only")]
    result=dict(schema="human_pilot_selection_v1",status=status,task=task,stage=stage,cohort_sha256=sha(cohort_root/"cohort.json"),
        verified_bank_sha256=sha(stage_root/"verified/comparison.json"),endpoints_sha256=sha(path),norms=reference.norms,background_gate=gate,
        source_sets=source_sets,cases=cases,test_outcomes_used=False,neural_or_snn_weights_fitted=False,wall_seconds=time.monotonic()-started)
    if status=="complete":
        if stage=="screen":
            nominees=[]
            for candidate in settings:
                eligible=[r for r in valid if r["setting"]["id"]==candidate]
                if eligible:nominees.append(choose(eligible))
            if len(nominees)>=2:
                first=choose(nominees);second=choose([r for r in nominees if r["setting"]["id"]!=first["setting"]["id"]])
                result.update(nominees=[first["setting"],second["setting"]],coarse_nominations=[first,second])
            else:result.update(status="failed",reason="Fewer than two eligible inputs")
        elif valid:result["selected"]=choose(valid)
        else:result.update(status="failed",reason="No converged confirmation fit")
    write(out/"selection.json",result);write(out/"progress.json",dict(status=result["status"],task=task,stage=stage,cases_done=len(cases),wall_seconds=result["wall_seconds"]))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run-root",type=Path,required=True);p.add_argument("--stage-root",type=Path,required=True);p.add_argument("--task",choices=("3class","4class"),required=True);p.add_argument("--seconds",type=float,default=2700)
    a=p.parse_args();r=fit_stage(a.run_root,a.stage_root,a.task,a.seconds);print(json.dumps(dict(status=r["status"],task=a.task,stage=r["stage"])))
    raise SystemExit(0 if r["status"]=="complete" else 2)
