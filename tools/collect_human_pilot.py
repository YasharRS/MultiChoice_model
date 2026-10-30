"""Reconstruct every native bank from exact-version artifacts before any human fit."""
from __future__ import annotations
import argparse,json,sys,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.collect_kaggle_wang_results import Inventory,MissingArtifact,_same
from tools.collect_connected_wang_results import gpu_gate,verify_rasters
from behavioral.pilot.common import read,write,sha,fingerprint,THRESHOLDS,BASE_RUN
from behavioral.pilot.protocol import make_plan,contrast
from behavioral.pilot.diagnostics import frozen_inputs
from decision.config import WangConfig
from decision.readout import causal_rates,threshold_readout

class Alias:
    def __init__(self,inv):self.inv=inv
    def get(self,name):return self.inv.get(name.replace("connected_outputs/","human_outputs/"))
    def json(self,name):return read(self.get(name))

def require(ok,message):
    if not ok:raise ValueError(message)

def verify(job,state,root,cohort,base,output,plan_builder=make_plan):
    task=job["tasks"][0];k=job["n_choices"];prefix="human_outputs/"
    summary=dict(task=task,ref=job["kernel_slug"],version=1,status="invalid",errors=[],native_trials=0,verified_batches=0)
    endpoints=[]
    try:
        require(state["version_number"]==1 and state["status"]=="COMPLETE","Expected terminal exact version 1")
        inv=Inventory(root/"artifact_inventory"/(job["job"]+".json"),job,state,root)
        require(inv.value["backup_complete"],"Published files not completely preserved")
        remote=inv.json("remote_job_manifest.json");report=inv.json(prefix+"report.json")
        expected=dict(job);expected.pop("notebook_sha256",None)
        require(report["job"]==expected and remote["bundle_sha256"]==job["bundle_sha256"] and remote["kernel_slug"]==job["kernel_slug"],"Submitted code/job identity differs")
        require(all(report.get(s) is False for s in ["snn_training","recurrent_fitting","human_fitting","human_data_uploaded","cpu_fallback"]),"GPU scientific scope differs")
        cfg=WangConfig(k,batch_size=20,seed=1729,stim_on_ms=50,stim_off_ms=1050)
        require(report["config"]==cfg.to_dict(),"Full original Wang configuration changed")
        with zipfile.ZipFile(job["bundle_path"]) as a:
            require(sha(job["bundle_path"])==job["bundle_sha256"],"Prepared immutable source changed")
            source=json.loads(a.read("source_manifest.json"));code="wang_code/"+job["bundle_sha256"][:16]+"/"
            require(remote["source_manifest"]==source,"Remote source manifest differs")
            for name,digest in source["files"].items():require(sha(inv.get(code+name))==digest,"Published source differs: "+name)
        gate,parity=gpu_gate(Alias(inv),code,k)
        require(gate==report["gpu_validation"],"CUDA gate report differs")
        summary["independent_gpu_parity"]=parity
        data,model,frozen=frozen_inputs(base,task)
        require(frozen["model_source"]==job["model_source"] and frozen["regional_source"]==job["regional_source"],"Frozen input source differs")
        selected=None
        if job["pilot_stage"]=="confirm":
            selected=list({b["setting"]["id"]:b["setting"] for b in job["native_plan"]["batches"]}.values())
        elif job["pilot_stage"] in ("evaluate","frozen_full_noisy"):selected=[job["native_plan"]["batches"][0]["setting"]]
        plan=plan_builder(cohort,data,task,job["pilot_stage"],selected)
        require(plan==job["native_plan"]==inv.json(prefix+"native_plan.json"),"Identity/role/native-slot plan differs")
        result=inv.json(prefix+"result.json")
        require(result==report["result"] and result["native_plan_sha256"]==plan["plan_sha256"],"Worker result/plan differs")
        key="regional_sum" if model.representation=="regional_sum" else "global_sum"
        for b in plan["batches"]:
            index=b["index"];path=prefix+f"batches/batch_{index:04d}/";meta=inv.json(path+"batch.json")
            for name in ("index","items","setting","phase"):require(meta[name]==b[name],"Saved batch differs: "+name)
            valid=[i for i,item in enumerate(b["items"]) if item is not None]
            require(meta["valid_slots"]==valid and meta["padded_slots"]==[i for i in range(20) if i not in valid] and meta["native_seed"]==1729,"Native slot/padding/random policy differs")
            require(meta["model_sha256"]==job["model_source"]["sha256"],"Native batch model differs")
            require(set(meta["artifacts"])=={"activity.npz","readout.npz"},"Incomplete raw native batch")
            for name,entry in meta["artifacts"].items():inv.bound(path+name,entry)
            setting=b["setting"];e=np.zeros((20,30,k))
            for slot in valid:
                item=b["items"][slot];sample=data["samples"][item["split"]][item["index"]]
                require((sample["source_id"],sample["label"],sample["noise_level"])==(item["source_id"],item["label"],item["noise_level"]),"Source/image/label/noise differs")
                e[slot]=model.transform(data["arrays"][key][item["split"]][item["index"]:item["index"]+1])[0]
            e=contrast(e,setting["contrast"]);gain=model.gain_hz(setting["gain"])
            require(float(e.max())*gain*.0001<=1,"Native source bound exceeded")
            expected_boundaries=np.rint(np.linspace(50,50+setting["window_ms"],31)/.1)*.1
            _same(meta["input_window_ms"],[50,50+setting["window_ms"]],"Physical input window")
            _same(meta["bin_boundaries_ms"],expected_boundaries.tolist(),"Input bin boundaries")
            with np.load(inv.get(path+"activity.npz"),allow_pickle=False) as a:
                counts=a["pool_counts"];t=a["time_ms"]
                require(counts.shape==(20,k,30000) and counts.dtype.kind in "ui" and np.all(counts<=240),"Full neural population counts differ")
                require(t.shape==(30000,) and np.allclose(t,np.arange(30000)*.1,rtol=0,atol=1e-8),"Native clock differs")
                require(np.allclose(a["input_evidence"],e,rtol=1e-10,atol=1e-12) and np.isclose(float(a["gain_hz"]),gain,rtol=1e-12),"Contrast evidence/native slot differs")
                verify_rasters(a,counts,k);rates=causal_rates(counts)
            means=np.average(e,axis=1,weights=np.diff(expected_boundaries))*gain
            with np.load(inv.get(path+"readout.npz"),allow_pickle=False) as a:
                for h in THRESHOLDS:
                    r=threshold_readout(rates,t,threshold_hz=h,stimulus_on_ms=50)
                    for name,value in r.items():require(np.allclose(a[f"h{h:g}_{name}"],value,equal_nan=True,rtol=1e-10,atol=1e-8),"Saved readout differs from raw spikes")
                    for slot in valid:
                        item=b["items"][slot]
                        num=lambda name:float(r[name][slot]) if np.isfinite(r[name][slot]) else None
                        endpoints.append(dict(task=task,candidate=setting["id"],setting=setting,threshold_hz=h,phase=b["phase"],batch=index,slot=slot,
                            **item,choice=int(r["choice"][slot]),tie=bool(r["tie"][slot]),timeout=bool(r["timeout"][slot]),
                            L_s=None if num("neural_latency_ms") is None else num("neural_latency_ms")/1000,
                            gap_hz=num("confidence_rate_gap_hz"),input_mean_hz=means[slot].tolist()))
            summary["verified_batches"]+=1;summary["native_trials"]+=len(valid)
        require(summary["verified_batches"]==result["planned_batches"]==len(result["batches"])==len(plan["batches"]),"Native coverage incomplete")
        require(remote["status"]==report["status"]==result["status"]=="complete","Worker execution incomplete")
        require(summary["native_trials"]==result["trial_count"],"Native sample count differs")
        ep=output/(task+"_endpoints.jsonl")
        with ep.open("x",encoding="utf-8") as stream:
            for row in endpoints:stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        summary.update(status="verified",inventory_sha256=sha(inv.path),endpoint_path=str(ep.resolve()),endpoint_sha256=sha(ep),
            source_bundle_sha256=job["bundle_sha256"],model_sha256=job["model_source"]["sha256"],plan_sha256=plan["plan_sha256"])
    except (ValueError,KeyError,IndexError,TypeError,OSError,EOFError) as exc:summary.update(errors=[type(exc).__name__+": "+str(exc)])
    return summary

def collect(jobs,state,run_root,output):
    jobs,state,run_root,output=map(Path,(jobs,state,run_root,output))
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);manifest=read(jobs);deployment=read(state);cohort=read(run_root/"human/cohort.json")
    base=ROOT.parent/"work/kaggle_bridge_comparison"/BASE_RUN
    result=dict(schema="human_pilot_verified_bank_v1",run_id=manifest["run_id"],stage=manifest["jobs"][0]["pilot_stage"],jobs_manifest_sha256=sha(jobs),
        deployment_sha256=sha(state),cohort_sha256=sha(run_root/"human/cohort.json"),jobs=[])
    for job in manifest["jobs"]:
        require(job["cohort_sha256"]==result["cohort_sha256"],"Cohort changed after submission")
        result["jobs"].append(verify(job,deployment["jobs"][job["job"]],state.parent,cohort,base,output))
    result["status"]="verified" if all(j["status"]=="verified" for j in result["jobs"]) else "incomplete_or_invalid"
    write(output/"comparison.json",result);return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("jobs","state","run-root","output"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.run_root,a.output)
    print(json.dumps(dict(status=r["status"],jobs=[{k:j.get(k) for k in ("task","status","verified_batches","native_trials","errors")} for j in r["jobs"]])))
    raise SystemExit(0 if r["status"]=="verified" else 1)
