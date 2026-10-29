"""Bounded native-thread fits and clean-TRAIN-only connector screening."""
from __future__ import annotations
import json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from .data import fingerprint,sha256
from .comparison_data import load_regional
from .evidence import ALPHAS,REPRESENTATIONS,EvidenceModel,evidence_metrics,prepare_comparison_split,candidate_key


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8");tmp.replace(path)


def fit_bounded(data,spec,indices,root,*,wall_seconds=120,progress=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    rows=data["samples"]["train_clean"]
    payload=dict(array=str(data["resolve"](("regional_sum" if spec["representation"]=="regional_sum" else "global_sum")+"_train_clean.npy")),
        indices=list(map(int,indices)),labels=[rows[i]["label"] for i in indices],classes=data["classes"],
        source_ids=[rows[i]["source_id"] for i in indices],provenance=data["provenance"],
        evidence_source_sha256=sha256(Path(__file__).with_name("evidence.py")),
        **{key:spec.get(key) for key in ("family","representation","temporal","alpha")})
    key=fingerprint(payload)[:20];folder=root/key;folder.mkdir(exist_ok=True)
    model_path=folder/"model.npz";payload["output"]=str(model_path)
    request=folder/"request.json";status=model_path.with_suffix(".status.json")
    if request.exists() and json.loads(request.read_text())!=payload:raise ValueError("Fit cache binding changed")
    if not request.exists():write(request,payload)
    if status.exists():
        result=json.loads(status.read_text())
        if result["status"]!="complete":raise RuntimeError(result.get("error","Prior invalid fit"))
        return EvidenceModel.load(model_path),model_path
    env=dict(os.environ)
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):env[name]="1"
    code=Path(__file__).resolve().parents[1];env["PYTHONPATH"]=str(code)+os.pathsep+env.get("PYTHONPATH","")
    started=time.monotonic();last=0;process=None
    try:
        with (folder/"fit.log").open("w",encoding="utf-8") as stream:
            process=subprocess.Popen([sys.executable,"-u","-m","bridge.fit_evidence_worker",str(request)],stdout=stream,stderr=subprocess.STDOUT,env=env)
            while process.poll() is None:
                if time.monotonic()-started>=wall_seconds:
                    process.kill();process.wait();write(status,dict(status="invalid",error="fit_timeout"));raise TimeoutError("fit_timeout")
                if progress is not None and time.monotonic()-last>=5:
                    lines=(folder/"fit.log").read_text(encoding="utf-8",errors="replace").splitlines()
                    progress(dict(fit_key=key,fit_elapsed_seconds=time.monotonic()-started,class_progress=lines[-1] if lines else "starting"))
                    last=time.monotonic()
                time.sleep(.25)
        if process.returncode or not status.exists():raise RuntimeError("Evidence worker failed; inspect "+str(folder/"fit.log"))
        result=json.loads(status.read_text())
        if result["status"]!="complete":raise RuntimeError(result.get("error","Invalid evidence fit"))
        return EvidenceModel.load(model_path),model_path
    finally:
        if process is not None and process.poll() is None:process.kill();process.wait()


def screen(source,task,output):
    root=Path(output)
    if root.exists():raise FileExistsError("CPU screens are immutable; use a new output")
    root.mkdir(parents=True)
    data=load_regional(source,task);rows=data["samples"]["train_clean"];labels=np.asarray([r["label"] for r in rows]);k=len(data["classes"])
    split=prepare_comparison_split(rows,data["classes"]);write(root/"split.json",split)
    fit=split["indices"]["fit"];held=split["indices"]["screen"]
    report=dict(schema="bridge_cpu_screen_v1",task=task,classes=data["classes"],status="running",source=data["provenance"],
                split=split,candidates=[],nominees=[],test_used=False,snn_training=False,human_fitting=False)
    current={}
    def progress(extra):
        value=dict(status="running",phase="cpu_screening",task=task,**current,**extra)
        write(root/"progress.json",value)
        print("BRIDGE_CPU_PROGRESS "+json.dumps(value),flush=True)
    for representation in REPRESENTATIONS:
        array=data["arrays"]["regional_sum" if representation=="regional_sum" else "global_sum"]["train_clean"]
        for family in ("soft","linear"):
            for temporal in (False,True):
                name=f"{representation}-{family}-{'temporal' if temporal else 'shared'}"
                current.clear();current.update(candidate=name,fold=None,alpha=None)
                result=dict(id=name,family=family,representation=representation,temporal=temporal,status="invalid",alpha=None)
                try:
                    if family=="linear":
                        cv=[]
                        for alpha in ALPHAS:
                            item=dict(alpha=alpha,status="complete",folds=[])
                            for fold,validation in enumerate(split["folds"]):
                                train=sorted(set(fit)-set(validation));current.update(fold=fold+1,alpha=alpha);progress({})
                                spec=dict(family=family,representation=representation,temporal=temporal,alpha=alpha)
                                try:
                                    model,_=fit_bounded(data,spec,train,root/"fits",progress=progress)
                                    score=evidence_metrics(model.transform(array[validation]),labels[validation],k)
                                    item["folds"].append(score)
                                except (ValueError,RuntimeError,TimeoutError) as exc:
                                    item.update(status="invalid",error=str(exc));break
                            if item["status"]=="complete":item["balanced_accuracy"]=float(np.mean([m["balanced_accuracy"] for m in item["folds"]]))
                            cv.append(item);write(root/(name+"-cv.json"),cv)
                        eligible=[a for a in cv if a["status"]=="complete"]
                        if not eligible:raise RuntimeError("No alpha completed all grouped folds")
                        result["alpha"]=min(eligible,key=lambda a:(-a["balanced_accuracy"],-a["alpha"]))["alpha"]
                        result["cv"]=cv
                    current.update(fold="full_fit",alpha=result["alpha"]);progress({})
                    model,path=fit_bounded(data,result,fit,root/"fits",progress=progress)
                    ev=model.transform(array[held]);metric=evidence_metrics(ev,labels[held],k)
                    result.update(status="validated",model_path=str(path),model_sha256=sha256(path),parameters=model.parameters,metrics=metric,
                        prefix_metrics={str(n):evidence_metrics(ev,labels[held],k,n) for n in (5,10,15,20,25,30)})
                    result["gpu_eligible"]=metric["balanced_accuracy"]>1/k and min(metric["recall"])>0
                except (ValueError,RuntimeError,TimeoutError) as exc:result["error"]=str(exc)
                report["candidates"].append(result);write(root/"report.json",report)
                progress(dict(candidate_status=result["status"],screen_balanced_accuracy=result.get("metrics",{}).get("balanced_accuracy")))
    for family in ("soft","linear"):
        eligible=[r for r in report["candidates"] if r["family"]==family and r.get("gpu_eligible")]
        if eligible:
            nominee=min(eligible,key=candidate_key)
            model=EvidenceModel.load(nominee["model_path"])
            key="regional_sum" if nominee["representation"]=="regional_sum" else "global_sum"
            ids=split["gpu_calibration_indices"]
            folder=root/"cpu_reference";folder.mkdir(exist_ok=True)
            reference=folder/(nominee["id"]+".npz")
            np.savez_compressed(reference,indices=np.asarray(ids),evidence=model.transform(data["arrays"][key]["train_clean"][ids]),positive_scale95=model.positive_scale95)
            nominee=dict(nominee,cpu_reference_path=str(reference),cpu_reference_sha256=sha256(reference))
            report["nominees"].append(nominee)
    report["status"]="complete" if report["nominees"] else "blocked_no_eligible_connector"
    write(root/"report.json",report);write(root/"progress.json",dict(status=report["status"],phase="cpu_screen_complete",task=task))
    return report


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--task",choices=("3class","4class"),required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=screen(a.source,a.task,a.output);print(json.dumps(dict(status=r["status"],nominees=[m["id"] for m in r["nominees"]])))
