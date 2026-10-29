"""Independently reconstruct connector comparisons from saved exact-version outputs."""
from __future__ import annotations
import argparse,csv,json,math,sys,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
if __package__:
    from .collect_kaggle_wang_results import Inventory,MissingArtifact,_same
    from .collect_connected_wang_results import gpu_gate,verify_rasters,group_diagnostics
else:
    from collect_kaggle_wang_results import Inventory,MissingArtifact,_same
    from collect_connected_wang_results import gpu_gate,verify_rasters,group_diagnostics
from bridge.data import sha256
from bridge.comparison_data import load_regional
from bridge.evidence import EvidenceModel,prepare_comparison_split,candidate_key,evidence_metrics
from bridge.compare_runner import GAINS,WINDOWS,confirmation_batches,grid_key,technical_gate
from bridge.runner import metrics,make_repeat_items
from decision.config import WangConfig
from decision.readout import causal_rates,threshold_readout,pilot_conditions


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def require(ok,message):
    if not ok:raise ValueError(message)


def comparison_diagnostics(rows,classes):
    """Keep the physical input-window labels aligned with the selected duration."""
    summary=group_diagnostics(rows,classes)
    windows={float(row["window_ms"]) for row in rows}
    require(len(windows)==1,"Input diagnostics cannot combine different evidence durations")
    duration=windows.pop()
    require(duration in WINDOWS,"Unexpected selected evidence duration")
    summary.update(input_window_ms=[50.,50.+duration],
        input_strength_units=f"Hz per selective neuron during the {duration:g} ms active input window")
    return summary


class OutputAlias:
    """Reuse the independently tested timed-gate verifier without weakening it."""
    def __init__(self,inv):self.inv=inv
    def get(self,name):return self.inv.get(name.replace("connected_outputs/","comparison_outputs/"))
    def json(self,name):return read(self.get(name))


def verify_model(inv,path,data,indices,spec):
    meta=inv.json(path[:-4]+".json");physical=inv.get(path)
    require(sha256(physical)==meta["npz_sha256"],"Model NPZ digest differs")
    # Inventory filenames are shortened; load the paired metadata explicitly.
    with np.load(physical,allow_pickle=False) as a:w=a["weights"].copy();rms=a["rms"].copy()
    model=EvidenceModel(tuple(meta["classes"]),meta["family"],meta["representation"],meta["temporal"],w,rms,
                        meta["positive_scale95"],meta["fit_manifest"],meta["alpha"])
    require(list(model.classes)==data["classes"] and all(getattr(model,key)==spec[key] for key in ("family","representation","temporal","alpha")),"Model identity differs")
    rows=data["samples"]["train_clean"]
    require(model.fit_manifest["source_ids"]==[rows[i]["source_id"] for i in indices] and model.fit_manifest["labels"]==[rows[i]["label"] for i in indices],"TRAIN fit rows differ")
    require(model.fit_manifest["training_data"]=="clean_TRAIN_only" and model.fit_manifest["provenance"]["checkpoint_sha256"]==data["provenance"]["checkpoint_sha256"],"Model training provenance differs")
    key="regional_sum" if model.representation=="regional_sum" else "global_sum"
    evidence=model.transform(data["arrays"][key]["train_clean"][indices])
    require(np.count_nonzero(model.transform(np.zeros((1,30,400,3,3),dtype=np.uint8) if key=="regional_sum" else np.zeros((1,30,400),dtype=np.uint16)))==0,"Zero evidence became nonzero")
    require(np.isclose(model.positive_scale95,np.quantile(evidence[evidence>0],.95),rtol=1e-10,atol=1e-12),"TRAIN global95 scale differs")
    return model


def verify_cpu_screen(cpu,data):
    """Recompute actual rectified-evidence scores, not unconstrained Ridge logits."""
    split=cpu["split"];fit=split["indices"]["fit"];held=split["indices"]["screen"]
    rows=data["samples"]["train_clean"];labels=[rows[i]["label"] for i in held];k=len(data["classes"])
    for spec in cpu["candidates"]:
        if spec["status"]!="validated":
            require("metrics" not in spec,"Invalid CPU fit has a valid score");continue
        path=Path(spec["model_path"]);require(sha256(path)==spec["model_sha256"],"CPU model snapshot changed")
        model=EvidenceModel.load(path)
        require(model.fit_manifest["source_ids"]==[rows[i]["source_id"] for i in fit] and model.fit_manifest["labels"]==[rows[i]["label"] for i in fit],"CPU model fit indices differ")
        require(list(model.classes)==data["classes"] and all(getattr(model,key)==spec[key] for key in ("family","representation","temporal","alpha")),"CPU mapping specification differs")
        key="regional_sum" if model.representation=="regional_sum" else "global_sum"
        e=model.transform(data["arrays"][key]["train_clean"][held]);m=evidence_metrics(e,labels,k)
        _same(m,spec["metrics"],"Independent CPU screening score")
        for n in (5,10,15,20,25,30):_same(evidence_metrics(e,labels,k,n),spec["prefix_metrics"][str(n)],"CPU causal prefix score")
        require(spec["gpu_eligible"]==(m["balanced_accuracy"]>1/k and min(m["recall"])>0),"CPU acceptance changed")
        if spec["family"]=="linear":
            eligible=[a for a in spec["cv"] if a["status"]=="complete"]
            for item in eligible:
                require(len(item["folds"])==5,"Incomplete grouped fold search")
                require(np.isclose(item["balanced_accuracy"],np.mean([f["balanced_accuracy"] for f in item["folds"]]),atol=1e-12),"CV aggregation differs")
            require(spec["alpha"]==min(eligible,key=lambda a:(-a["balanced_accuracy"],-a["alpha"]))["alpha"],"Ridge regularization selection changed")


def verify_batch(inv,index,data,model,gain,window,stage,candidate,items,control=None,model_sha=None):
    prefix=f"comparison_outputs/batches/batch_{index:04d}"
    meta=inv.json(prefix+"/batch.json");rows=read(inv.get(prefix+"/trials.json"));k=len(data["classes"])
    valid=[(slot,item) for slot,item in enumerate(items) if item is not None]
    require(isinstance(rows,list),"Trials must be a list")
    require(meta["items"]==items and meta["stage"]==stage and meta["candidate"]==candidate and meta["index"]==index,"Batch plan changed")
    require(meta["valid_slots"]==[slot for slot,_ in valid] and meta["padded_slots"]==[i for i,item in enumerate(items) if item is None],"Padding/slots changed")
    require(meta["model_sha256"]==model_sha and meta["native_seed"]==1729 and meta["window_ms"]==window and meta["gain"]==gain,"Model/rates/random policy differs")
    _same([50,50+window],meta["input_window_ms"],"Input window")
    boundaries=np.rint(np.linspace(50,50+window,31)/.1)*.1
    _same(boundaries.tolist(),meta["bin_boundaries_ms"],"Temporal boundaries")
    require(set(meta["artifacts"])=={"activity.npz","readout.npz","trials.json"} and meta["raster_slot"]==0,"Incomplete batch manifest")
    for name,entry in meta["artifacts"].items():inv.bound(prefix+"/"+name,entry)
    evidence=np.zeros((20,30,k));physical_gain=1. if model is None else model.gain_hz(gain)
    if model is None:evidence[:]=np.asarray(control)[None,None,:]
    else:
        key="regional_sum" if model.representation=="regional_sum" else "global_sum"
        for slot,item in valid:evidence[slot]=model.transform(data["arrays"][key][item["split"]][item["index"]:item["index"]+1])[0]
    require(evidence.max()*physical_gain*.1/1000<=1,"Native sensory source exceeds valid bound")
    with np.load(inv.get(prefix+"/activity.npz"),allow_pickle=False) as a:
        counts=a["pool_counts"];t=a["time_ms"]
        require(counts.shape==(20,k,30000) and counts.dtype.kind in "iu" and np.all(counts<=240),"Bad full-circuit population counts")
        require(t.shape==(30000,) and np.allclose(t,np.arange(30000)*.1,rtol=0,atol=1e-8),"Incorrect time axis")
        require(a["input_evidence"].shape==evidence.shape and np.allclose(a["input_evidence"],evidence,rtol=1e-10,atol=1e-12),"Evidence/image/native-slot alignment differs")
        require(np.isclose(float(a["gain_hz"]),physical_gain,rtol=1e-12),"TRAIN physical gain differs")
        verify_rasters(a,counts,k)
        reconstructed=threshold_readout(causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50),t,threshold_hz=25,stimulus_on_ms=50)
    with np.load(inv.get(prefix+"/readout.npz"),allow_pickle=False) as a:
        require(set(a.files)==set(reconstructed),"Readout fields differ")
        for name,value in reconstructed.items():require(np.allclose(a[name],value,rtol=1e-10,atol=1e-8,equal_nan=True),"Readout differs from raw spikes: "+name)
    means=np.average(evidence,axis=1,weights=np.diff(boundaries))*physical_gain;peaks=evidence.max(axis=1)*physical_gain
    expected=[]
    for slot,item in valid:
        sample=data["samples"][item["split"]][item["index"]] if model else dict(source_id=candidate,relative_path="synthetic",label=item.get("label",0),class_name="synthetic",noise_level=None)
        choice=int(reconstructed["choice"][slot])
        def number(name):
            v=float(reconstructed[name][slot]);return v if math.isfinite(v) else None
        expected.append(dict(trial_uid=f"{stage}/{candidate}/{item['split']}/{item['index']}/r{item['repeat']}",stage=stage,candidate=candidate,
            batch=index,slot=slot,split=item["split"],source_index=item["index"],source_id=sample["source_id"],relative_path=sample["relative_path"],
            label=sample["label"],class_name=sample["class_name"],noise_level=sample["noise_level"],repeat=item["repeat"],choice=choice,
            choice_class=data["classes"][choice] if choice>=0 else None,tie=bool(reconstructed["tie"][slot]),timeout=bool(reconstructed["timeout"][slot]),
            crossing_time_ms=number("crossing_time_ms"),neural_latency_ms=number("neural_latency_ms"),rate_gap_hz=number("confidence_rate_gap_hz"),
            input_mean_hz=means[slot].tolist(),input_peak_hz=peaks[slot].tolist(),gain_multiplier=gain,gain_hz=physical_gain,window_ms=window))
    _same(expected,rows,"Independent trial reconstruction")
    return expected


def verify_job(job,manifest,state,stage_root,regional_inventory,cpu_root,calibration_root=None,calibration_jobs=None):
    k=job["n_choices"];task=f"{k}class";result=dict(task=task,stage=job["comparison_stage"],ref=job["kernel_slug"],version=state.get("version_number"),status="unavailable",trials=[],errors=[])
    try:
        data=load_regional(regional_inventory,task,job["regional_source"]["manifest_sha256"]);classes=data["classes"]
        require(state.get("version_number")==1 and state["ref"]==job["kernel_slug"],"Exact submission differs")
        inv=Inventory(Path(stage_root)/"artifact_inventory"/(job["job"]+".json"),job,state,stage_root)
        result.update(backup_complete=inv.value["backup_complete"],inventory_sha256=sha256(inv.path))
        remote=inv.json("remote_job_manifest.json");report=inv.json("comparison_outputs/report.json")
        require(remote["bundle_sha256"]==job["bundle_sha256"] and remote["kernel_slug"]==job["kernel_slug"] and remote["account"]==job["account"] and remote["version_number"]==1,"Remote identity differs")
        expected_job=dict(job);expected_job.pop("notebook_sha256",None)
        require(report["job"]==expected_job and report["schema"]=="bridge_comparison_gpu_v1" and all(report.get(name) is False for name in ("snn_training","human_fitting","cpu_fallback")),"Scientific scope/job changed")
        cfg=WangConfig(k,batch_size=20,seed=1729,stim_on_ms=50,stim_off_ms=1050)
        require(report["config"]==cfg.to_dict(),"Full Wang configuration changed")
        with zipfile.ZipFile(job["bundle_path"]) as archive:
            require(sha256(job["bundle_path"])==job["bundle_sha256"],"Local immutable source changed")
            source=json.loads(archive.read("source_manifest.json"))
            prefix="wang_code/"+job["bundle_sha256"][:16]+"/"
            require(remote["source_manifest"]==source,"Published source manifest differs")
            for name,digest in source["files"].items():require(sha256(inv.get(prefix+name))==digest,"Published source file differs: "+name)
        gpu,parity=gpu_gate(OutputAlias(inv),prefix,k)
        result["independent_gpu_parity"]=parity
        require(report["gpu_validation"]==gpu,"Controller CUDA gate differs")
        cpu_path=Path(cpu_root)/task/"report.json";cpu=read(cpu_path)
        require(sha256(cpu_path)==job["cpu_selection"]["cpu_report_sha256"],"CPU screening report changed")
        split=prepare_comparison_split(data["samples"]["train_clean"],classes)
        require(split==cpu["split"]==job["cpu_selection"]["split"]==inv.json("comparison_outputs/train_split.json"),"Grouped TRAIN split changed")
        verify_cpu_screen(cpu,data)
        nominees=[]
        for family in ("soft","linear"):
            eligible=[r for r in cpu["candidates"] if r["family"]==family and r.get("gpu_eligible")]
            if eligible:nominees.append(min(eligible,key=candidate_key)["id"])
        require(nominees==[r["id"] for r in job["cpu_selection"]["nominees"]],"Family shortlisting differs")
        worker=inv.json("comparison_outputs/result.json");require(report["result"]==worker,"Controller and worker differ")
        models={};hashes={};index=0;allrows=[]
        def run_batch(items,model,gain,window,phase,candidate,control=None,model_sha=None):
            nonlocal index
            rows=verify_batch(inv,index,data,model,gain,window,phase,candidate,items,control,model_sha)
            allrows.extend(rows);index+=1;result["verified_batches"]=index;result["trials"]=allrows
            return rows
        def run_items(items,model,gain,window,phase,candidate,model_sha):
            rows=[]
            for start in range(0,len(items),20):rows.extend(run_batch(items[start:start+20]+[None]*max(0,20-len(items[start:start+20])),model,gain,window,phase,candidate,model_sha=model_sha))
            return rows
        if job["comparison_stage"]=="calibrate":
            for spec in job["cpu_selection"]["nominees"]:
                path="comparison_outputs/models/calibration-"+spec["id"]+".npz"
                model=verify_model(inv,path,data,split["indices"]["fit"],spec)
                require(sha256(inv.get(path))==spec["cpu_model_sha256"],"Calibration did not use exact frozen CPU weights")
                models[spec["id"]]=model;hashes[spec["id"]]=sha256(inv.get(path))
            for duration in WINDOWS:
                for case in pilot_conditions(k,coherences=(.256,)):
                    if case["kind"]=="background_only" and duration!=500:continue
                    items=[dict(split="synthetic",index=i,repeat=i,label=case["favored_pool"] or 0) for i in range(20)]
                    run_batch(items,None,1.,duration,"controls",f"control-{case['id']}-{duration:g}",case["rates_hz"])
            items=[dict(split="train_clean",index=i,repeat=0) for i in split["gpu_calibration_indices"]]
            items=[items[i] for i in np.random.default_rng(0).permutation(len(items))]
            grid=[]
            for spec in job["cpu_selection"]["nominees"]:
                model=models[spec["id"]];key="regional_sum" if model.representation=="regional_sum" else "global_sum"
                maximum=float(model.transform(data["arrays"][key]["train_clean"]).max())
                for gain in GAINS:
                    for window in WINDOWS:
                        entry=dict(connector=spec["id"],gain=gain,window_ms=window,parameters=model.parameters)
                        cid=f"{spec['id']}|g{gain:g}|w{window:g}"
                        if maximum*model.gain_hz(gain)*.1/1000>1:entry.update(status="invalid",error="native_rate_bound_on_TRAIN")
                        else:
                            rows=run_items(items,model,gain,window,"calibrating",cid,hashes[spec["id"]])
                            entry.update(status="complete",metrics=metrics(rows,classes))
                        grid.append(entry)
            _same(grid,worker["grid"],"Full TRAIN gain/window grid")
            confirmed=[]
            for setting in sorted((r for r in grid if r["status"]=="complete"),key=grid_key)[:2]:
                cid=f"{setting['connector']}|g{setting['gain']:g}|w{setting['window_ms']:g}"
                rows=[]
                for pack in confirmation_batches(items):rows.extend(run_batch(pack,models[setting["connector"]],setting["gain"],setting["window_ms"],"confirming",cid,model_sha=hashes[setting["connector"]]))
                confirmed.append(dict(setting,metrics=metrics(rows,classes)))
            _same(confirmed,worker["confirmed"],"Independent confirmation scores")
            chosen=min(confirmed,key=grid_key);selection=inv.json("comparison_outputs/selection.json")
            _same(chosen,selection["selected"],"TRAIN-only selected connector/gain/window")
            passed=technical_gate(chosen["metrics"],k)
            require(selection["technical_gate_passed"]==passed and selection["test_labels_used"] is False,"Technical acceptance changed")
            if passed:
                spec=next(s for s in job["cpu_selection"]["nominees"] if s["id"]==chosen["connector"])
                path="comparison_outputs/"+selection["model_relative_path"]
                verify_model(inv,path,data,list(range(len(data["samples"]["train_clean"]))),spec)
                require(sha256(inv.get(path))==selection["model_sha256"] and selection["refit_on_all_clean_train"],"All-TRAIN refit model mismatch")
            result.update(grid=grid,confirmed=confirmed,selection=selection,technical_gate_passed=passed)
            controls=[r for r in allrows if r["stage"]=="controls"]
            result["controls"]={name:dict(n=len(group),response_counts=[sum(r["choice"]==c for r in group) for c in range(k)],
                ties=sum(r["tie"] for r in group),no_decisions=sum(r["timeout"] for r in group)) for name in sorted({r["candidate"] for r in controls})
                for group in [[r for r in controls if r["candidate"]==name]]}
        else:
            previous=read(calibration_jobs);cal=next(j for j in previous["jobs"] if j["n_choices"]==k)
            cal_state=read(Path(calibration_root)/"deployment.json")["jobs"][cal["job"]]
            ci=Inventory(Path(calibration_root)/"artifact_inventory"/(cal["job"]+".json"),cal,cal_state,calibration_root)
            sel=ci.json("comparison_outputs/selection.json");chosen=sel["selected"]
            require(sel["technical_gate_passed"] and sha256(ci.get("comparison_outputs/selection.json"))==job["selection_source"]["selection_sha256"],"Frozen TRAIN selection input differs")
            spec=next(s for s in job["cpu_selection"]["nominees"] if s["id"]==chosen["connector"])
            path="comparison_outputs/"+sel["model_relative_path"]
            model=verify_model(ci,path,data,list(range(len(data["samples"]["train_clean"]))),spec);digest=sha256(ci.get(path))
            items=[dict(split=s,index=i,repeat=0) for s in ("test_clean","test_noisy") for i in range(len(data["samples"][s]))]
            items=[items[i] for i in np.random.default_rng(0).permutation(len(items))]
            cid=f"{chosen['connector']}|g{chosen['gain']:g}|w{chosen['window_ms']:g}"
            rows=run_items(items,model,chosen["gain"],chosen["window_ms"],"evaluating",cid,digest)
            bysplit={s:metrics([r for r in rows if r["split"]==s],classes) for s in ("test_clean","test_noisy")}
            bynoise={str(n):metrics([r for r in rows if r["noise_level"]==n],classes) for n in sorted({r["noise_level"] for r in rows})}
            repeated=run_items(make_repeat_items(data),model,chosen["gain"],chosen["window_ms"],"repeating",cid,digest)
            _same(bysplit,worker["evaluation_by_split"],"TEST split scores");_same(bynoise,worker["evaluation_by_noise"],"TEST noise scores")
            _same(metrics(repeated,classes),worker["repeats"],"Fixed five-slot repeated checks")
            for group in bysplit.values():
                matching=[r for r in rows if r["split"]==next(s for s,v in bysplit.items() if v is group)]
                group.update(comparison_diagnostics(matching,classes))
            for level,group in bynoise.items():group.update(comparison_diagnostics([r for r in rows if str(r["noise_level"])==level],classes))
            result.update(selection=sel,evaluation_by_split=bysplit,evaluation_by_noise=bynoise,repeats=metrics(repeated,classes))
        require(index==len(worker["batches"])==worker["planned_batches"],"Saved batch coverage differs")
        require(report["status"]==worker["status"]==remote["status"]=="complete","Stage execution incomplete")
        _same(allrows,read(inv.get("comparison_outputs/trials_partial.json")),"All saved trial records")
        result.update(status="verified",trials=allrows)
    except MissingArtifact as exc:result.update(status="partial",errors=[str(exc)])
    except (ValueError,KeyError,TypeError,IndexError,OSError,EOFError,zipfile.BadZipFile) as exc:result.update(status="invalid",errors=[type(exc).__name__+": "+str(exc)])
    return result


def collect(jobs,state,regional,cpu,output,calibration_root=None,calibration_jobs=None):
    manifest=read(jobs);deployment=read(state);output=Path(output)
    if output.exists():raise FileExistsError(output)
    result=dict(schema="verified_bridge_comparison_v1",run_id=manifest["run_id"],stage=manifest["stage"],jobs_manifest_sha256=sha256(jobs),deployment_sha256=sha256(state),jobs=[])
    for job in manifest["jobs"]:
        k=job["n_choices"]
        result["jobs"].append(verify_job(job,manifest,deployment["jobs"][job["job"]],Path(state).parent,Path(regional)/f"regional-{k}choice.json",cpu,calibration_root,calibration_jobs))
    result["status"]="verified" if all(j["status"]=="verified" for j in result["jobs"]) else "incomplete_or_invalid"
    output.mkdir(parents=True);(output/"comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (output/"metrics.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=["task","phase","condition","status","connector","gain","window_ms","n","accuracy","balanced_accuracy","ties","no_decisions","recall","response_counts","input_mean_hz_by_pool","reason"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for job in result["jobs"]:
            entries=[("grid",str(i),r) for i,r in enumerate(job.get("grid",[]))]+[("confirmation",str(i),r) for i,r in enumerate(job.get("confirmed",[]))]
            entries += [("TEST_split",name,dict(status="verified",metrics=m)) for name,m in job.get("evaluation_by_split",{}).items()]
            entries += [("TEST_noise",name,dict(status="verified",metrics=m)) for name,m in job.get("evaluation_by_noise",{}).items()]
            for phase,name,item in entries:
                m=item.get("metrics",{});row=dict(task=job["task"],phase=phase,condition=name,status=item["status"],
                    connector=item.get("connector"),gain=item.get("gain"),window_ms=item.get("window_ms"),reason=item.get("error"))
                for key in ("n","accuracy","balanced_accuracy","ties","no_decisions"):row[key]=m.get(key)
                for key in ("recall","response_counts"):row[key]=json.dumps(m[key]) if key in m else None
                row["input_mean_hz_by_pool"]=json.dumps(m["active_window_input_mean_hz_by_pool"]) if "active_window_input_mean_hz_by_pool" in m else None
                writer.writerow(row)
    all_trials=[dict(task=job["task"],**r) for job in result["jobs"] for r in job["trials"]]
    if all_trials:
        with (output/"trials.csv").open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(all_trials[0]));writer.writeheader()
            writer.writerows({key:json.dumps(value) if isinstance(value,(dict,list)) else value for key,value in r.items()} for r in all_trials)
    lines=["Frozen connector comparison: "+result["status"],"TRAIN-only selection; no SNN retraining or human fitting. Missing decisions remain in accuracy denominators.",""]
    for job in result["jobs"]:
        lines.append(job["task"]+": "+job["status"]+"; batches="+str(job.get("verified_batches",0)))
        lines.extend(job["errors"])
        if "selection" in job:
            sel=job["selection"];s=sel["selected"];m=s["metrics"]
            lines.append(f"TRAIN selection: {s['connector']}; gain={s['gain']}; window={s['window_ms']}ms; confirmationBA={m['balanced_accuracy']:.4f}; unique={(m['n']-m['ties']-m['no_decisions'])}/{m['n']}; gate={sel['technical_gate_passed']}.")
        for split,summary in job.get("evaluation_by_split",{}).items():lines.append(f"{split}: accuracy={summary['accuracy']}; no decision={summary['no_decisions']}/{summary['n']}")
    (output/"report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("jobs","state","regional","cpu","output"):parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--calibration-root",type=Path);parser.add_argument("--calibration-jobs",type=Path)
    a=parser.parse_args();result=collect(a.jobs,a.state,a.regional,a.cpu,a.output,a.calibration_root,a.calibration_jobs)
    print(json.dumps(dict(status=result["status"],jobs=[dict(task=j["task"],status=j["status"],errors=j["errors"]) for j in result["jobs"]])))
    raise SystemExit(0 if result["status"]=="verified" else 1)
