"""Budgeted CUDA calibration/evaluation of frozen spike-evidence connectors."""
from __future__ import annotations
from dataclasses import asdict
from datetime import datetime,timezone
import json,math,os,subprocess,sys,time,traceback,shutil
from pathlib import Path
import numpy as np
from .comparison_data import load_regional
from .data import sha256,fingerprint
from .evidence import EvidenceModel,prepare_comparison_split
from .screen import fit_bounded,write
from .schedule import construct_schedule
from .runner import metrics,make_repeat_items,progress

GAINS=(2.,8.,16.,32.)
WINDOWS=(250.,500.,1000.)


def source_root(inputs,expected):
    found=[p for p in Path(inputs).rglob("regional_feature_manifest.json") if sha256(p)==expected["manifest_sha256"]]
    if len(found)!=1:raise ValueError("Expected exactly one pinned regional source")
    return found[0].parent


def confirmation_batches(items):
    """Three distinct native slots/image; never reuse its one-pass grid slot."""
    batches=[]
    for start in range(0,len(items),4):
        batch=[None]*20
        for j,item in enumerate(items[start:start+4]):
            block=list(range(j*5,j*5+5));initial=items.index(item)%20
            slots=[slot for slot in block if slot!=initial][:3]
            for repeat,slot in enumerate(slots):batch[slot]=dict(item,repeat=repeat+1)
        batches.append(batch)
    return batches


def grid_key(row):
    m=row["metrics"]
    return (-m["balanced_accuracy"],row["gain"],row["window_ms"],row["parameters"],row["connector"])


def technical_gate(summary,k):
    return (summary["balanced_accuracy"]>1/k and min(summary["recall"])>0 and
            (summary["n"]-summary["ties"]-summary["no_decisions"])/summary["n"]>=.8)


def _child(mode,payload,root,deadline):
    from decision.runner import _stop
    log=root/(mode+".log");env=dict(os.environ)
    env["PYTHONPATH"]=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get("PYTHONPATH","")
    started=time.monotonic();emitted=0;last_key=None;phase_start=started;termination=None
    with log.open("w") as stream:
        p=subprocess.Popen([sys.executable,"-u","-m","bridge.compare_runner","--worker",mode,"--payload",str(payload)],
            stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=os.name=="posix")
        try:
            while p.poll() is None:
                now=time.monotonic()
                try:detail=json.loads((root/"progress.json").read_text())
                except (OSError,ValueError):detail={}
                key=(detail.get("phase"),detail.get("condition"))
                if key!=last_key:last_key=key;phase_start=now
                if now>=deadline:termination="budget_exhausted"
                elif now-phase_start>900:termination="phase_timeout"
                if termination:_stop(p);break
                if now-emitted>=10:
                    record=dict(detail,mode=mode,elapsed_seconds=now-started,remaining_work_seconds=max(0,deadline-now),
                                measured_at=datetime.now(timezone.utc).isoformat())
                    write(root/"heartbeat.json",record);print("WANG_PROGRESS "+json.dumps(record,separators=(",",":")),flush=True);emitted=now
                time.sleep(.5)
        finally:
            if p.poll() is None:_stop(p)
    return dict(worker_exit_code=p.returncode,termination=termination,wall_seconds=time.monotonic()-started,log_sha256=sha256(log))


def run_stage(job,inputs,output,deadline,validation_dir):
    from decision.config import WangConfig
    from decision.runner import gpu_preflight
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError(root)
    cfg=WangConfig(job["n_choices"],batch_size=20,seed=1729,stim_on_ms=50,stim_off_ms=1050)
    report=dict(schema="bridge_comparison_gpu_v1",status="starting",stage=job["comparison_stage"],job=job,
                config=cfg.to_dict(),snn_training=False,human_fitting=False,cpu_fallback=False,
                started_at=datetime.now(timezone.utc).isoformat())
    started=time.monotonic()
    try:
        source=source_root(inputs,job["regional_source"])
        load_regional(source,f"{cfg.n_choices}class",job["regional_source"]["manifest_sha256"])
        report["gpu_preflight"]=gpu_preflight()
        payload=dict(job=job,config=asdict(cfg),root=str(root),source=str(source),inputs=str(inputs),
                     validation_dir=str(validation_dir),work_deadline=deadline-300)
        write(root/"payload.json",payload);write(root/"report.json",report)
        gate=_child("validate",root/"payload.json",root,deadline-300)
        report["validation_process"]=gate
        gpu=json.loads((root/"gpu_validation/report.json").read_text()) if (root/"gpu_validation/report.json").exists() else {}
        report["gpu_validation"]=gpu
        if gate["worker_exit_code"] or not gpu.get("passed"):raise RuntimeError("Timed CUDA gate failed")
        done=_child("evaluate",root/"payload.json",root,deadline-300)
        worker=json.loads((root/"result.json").read_text()) if (root/"result.json").exists() else {}
        report.update(worker_process=done,result=worker,status=worker.get("status","failed"))
        if done["termination"]:report.update(status="partial",reason=done["termination"])
        elif done["worker_exit_code"]:report.update(status="failed",reason=worker.get("error","Worker failed"))
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}");(root/"failure.txt").write_text(traceback.format_exc())
    finally:
        report.update(ended_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-started)
        report["artifacts"]={p.relative_to(root).as_posix():dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in root.rglob("*") if p.is_file() and p.name!="report.json"}
        write(root/"report.json",report)
        print("WANG_FINISHED "+json.dumps(dict(kind="connected",status=report["status"],n_choices=cfg.n_choices)),flush=True)
    return report


def evaluate(p):
    import brian2 as brian
    from decision.config import WangConfig
    from decision.inputs import RateSchedule
    from decision.model import build_network
    from decision.readout import causal_rates,threshold_readout,pilot_conditions
    from decision.runner import _array_payload
    root=Path(p["root"]);job=p["job"];cfg=WangConfig(**p["config"]);k=cfg.n_choices
    data=load_regional(p["source"],f"{k}class",job["regional_source"]["manifest_sha256"]);classes=data["classes"]
    split=prepare_comparison_split(data["samples"]["train_clean"],classes)
    if split!=job["cpu_selection"]["split"]:raise ValueError("TRAIN split differs from local screening")
    write(root/"train_split.json",split)
    result=dict(schema="bridge_comparison_result_v1",status="running",stage=job["comparison_stage"],batches=[],grid=[],confirmed=[],trials=[])
    rows_all=[];times=[];counter=0
    models={};model_paths={}
    def fit(spec,indices,role):
        def tick(extra):progress(root,"fitting_evidence",condition=role+"/"+spec["id"],**extra)
        if p["work_deadline"]-time.monotonic()<125:raise TimeoutError("No budget for bounded CPU fit")
        model,path=fit_bounded(data,spec,indices,root/"fits",progress=tick)
        # A compact, explicit model copy becomes a published immutable input to TEST.
        target=root/"models"/(role+"-"+spec["id"]+".npz");model.save(target)
        return model,target
    chosen_input=None
    try:
        if job["comparison_stage"]=="calibrate":
            for spec in job["cpu_selection"]["nominees"]:
                original=Path(p["validation_dir"]).parent/"cpu_models"/(spec["id"]+".npz")
                if sha256(original)!=spec["cpu_model_sha256"]:raise ValueError("Frozen CPU mapping changed")
                model=EvidenceModel.load(original)
                rows=data["samples"]["train_clean"];ids=split["indices"]["fit"]
                if model.fit_manifest["source_ids"]!=[rows[i]["source_id"] for i in ids] or model.fit_manifest["labels"]!=[rows[i]["label"] for i in ids]:
                    raise ValueError("Frozen mapping did not use the prescribed clean TRAIN rows")
                if list(model.classes)!=classes or any(getattr(model,key)!=spec[key] for key in ("family","representation","temporal","alpha")):
                    raise ValueError("Frozen mapping configuration differs")
                path=root/"models"/("calibration-"+spec["id"]+".npz");path.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(original,path);shutil.copyfile(original.with_suffix(".json"),path.with_suffix(".json"))
                models[spec["id"]]=model;model_paths[spec["id"]]=path
                ref=Path(p["validation_dir"]).parent/"cpu_reference"/(spec["id"]+".npz")
                if sha256(ref)!=spec["cpu_reference_sha256"]:raise ValueError("CPU reference bytes changed")
                with np.load(ref,allow_pickle=False) as expected:
                    if not np.array_equal(expected["indices"],split["gpu_calibration_indices"]):raise ValueError("CPU reference samples changed")
                    key="regional_sum" if model.representation=="regional_sum" else "global_sum"
                    actual=model.transform(data["arrays"][key]["train_clean"][split["gpu_calibration_indices"]])
                    if not np.allclose(actual,expected["evidence"],rtol=1e-10,atol=1e-12) or model.positive_scale95!=float(expected["positive_scale95"]):
                        raise ValueError("CPU/GPU-host evidence fitting differs beyond numeric tolerance")
        else:
            candidates=[path for path in Path(p["inputs"]).rglob("selection.json") if sha256(path)==job["selection_source"]["selection_sha256"]]
            if len(candidates)!=1:raise ValueError("Expected exact final TRAIN selection")
            selection=json.loads(candidates[0].read_text());chosen_input=selection["selected"]
            if not selection["technical_gate_passed"]:raise ValueError("TEST requires confirmed technical gate")
            path=candidates[0].parent/selection["model_relative_path"]
            if sha256(path)!=selection["model_sha256"]:raise ValueError("Selected all-TRAIN mapping changed")
            models[chosen_input["connector"]]=EvidenceModel.load(path);model_paths[chosen_input["connector"]]=path
        train_maxima={}
        if job["comparison_stage"]=="calibrate":
            for name,model in models.items():
                array=data["arrays"]["regional_sum" if model.representation=="regional_sum" else "global_sum"]["train_clean"]
                train_maxima[name]=float(model.transform(array).max())
            valid_count=sum(train_maxima[name]*model.gain_hz(g)*.1/1000<=1 for name,model in models.items() for g in GAINS)*len(WINDOWS)
            planned=1+len(WINDOWS)*(k+1)+valid_count*math.ceil(10*k/20)+min(2,valid_count)*math.ceil(10*k/4)
        else:planned=math.ceil((len(data["samples"]["test_clean"])+len(data["samples"]["test_noisy"]))/20)+math.ceil(len(make_repeat_items(data))/20)
        result["planned_batches"]=planned
        build=Path(os.environ.get("WANG_BUILD_ROOT","/kaggle/temp/bridge_compare"))/job["comparison_stage"]
        progress(root,"compiling",condition="full 20-circuit graph; sensory envelope50-1050ms")
        zero=RateSchedule(np.zeros((30000,20,k)),dt_ms=.1)
        bundle=build_network(cfg,backend="cuda_standalone",stimulus_rates_hz=zero,build_directory=build)
        brian.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[f for f in brian.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if f not in ("-use_fast_math","--use_fast_math")]
        bundle.run();brian.device.build(directory=str(build),run=False)

        def batch(items,model,gain,window,stage,candidate,control_rates=None,sample_done=0,sample_total=None):
            nonlocal counter
            if p["work_deadline"]-time.monotonic()<(max(times)*1.15 if times else 50):raise TimeoutError("No budget for another full batch")
            tick=time.monotonic();padded=np.zeros((20,30,k));valid=[(slot,item) for slot,item in enumerate(items) if item is not None]
            physical_gain=1. if model is None else model.gain_hz(gain)
            if model is None:padded[:]=np.asarray(control_rates)[None,None,:]
            else:
                array_key="regional_sum" if model.representation=="regional_sum" else "global_sum"
                for slot,item in valid:
                    array=data["arrays"][array_key][item["split"]][item["index"]:item["index"]+1]
                    padded[slot]=model.transform(array)[0]
            schedule=construct_schedule(padded,physical_gain,offset_ms=50+window)
            progress(root,stage,condition=candidate+f"/batch{counter}",pooling=model.representation if model else "synthetic",
                gain_multiplier=gain,batches_done=counter,batches_total=planned,stage_samples_done=sample_done,stage_samples_total=sample_total or len(valid))
            brian.device.run(run_args=bundle.run_args(RateSchedule(schedule,dt_ms=.1)),results_directory="current_results",with_output=False)
            raw=bundle.collect();counts=raw["pool_counts"];grid=raw["time_ms"]
            if counts.shape!=(20,k,30000) or not np.allclose(grid,np.arange(30000)*.1,rtol=0,atol=1e-8):raise ValueError("Wrong CUDA shape/time")
            rates=causal_rates(counts,window_ms=50);read=threshold_readout(rates,grid,threshold_hz=25,stimulus_on_ms=50)
            directory=root/"batches"/f"batch_{counter:04d}";directory.mkdir(parents=True)
            active=schedule[500:round((50+window)/.1)];means=active.mean(axis=0);peaks=active.max(axis=0);rows=[]
            for slot,item in valid:
                sample=data["samples"][item["split"]][item["index"]] if model else dict(source_id=candidate,relative_path="synthetic",label=item.get("label",0),class_name="synthetic",noise_level=None)
                choice=int(read["choice"][slot])
                number=lambda name:float(read[name][slot]) if np.isfinite(read[name][slot]) else None
                rows.append(dict(trial_uid=f"{stage}/{candidate}/{item['split']}/{item['index']}/r{item['repeat']}",stage=stage,candidate=candidate,
                    batch=counter,slot=slot,split=item["split"],source_index=item["index"],source_id=sample["source_id"],relative_path=sample["relative_path"],
                    label=sample["label"],class_name=sample["class_name"],noise_level=sample["noise_level"],repeat=item["repeat"],choice=choice,
                    choice_class=classes[choice] if choice>=0 else None,tie=bool(read["tie"][slot]),timeout=bool(read["timeout"][slot]),
                    crossing_time_ms=number("crossing_time_ms"),neural_latency_ms=number("neural_latency_ms"),rate_gap_hz=number("confidence_rate_gap_hz"),
                    input_mean_hz=means[slot].tolist(),input_peak_hz=peaks[slot].tolist(),gain_multiplier=gain,gain_hz=physical_gain,window_ms=window))
            np.savez_compressed(directory/"activity.npz",**_array_payload(raw),input_evidence=padded,gain_hz=physical_gain)
            np.savez_compressed(directory/"readout.npz",**read);write(directory/"trials.json",rows)
            write(directory/"batch.json",dict(index=counter,stage=stage,candidate=candidate,window_ms=window,gain=gain,
                model_sha256=sha256(model_paths[candidate.split("|")[0]]) if model else None,valid_slots=[s for s,_ in valid],
                items=items,padded_slots=[i for i,v in enumerate(items) if v is None],input_window_ms=[50,50+window],
                bin_boundaries_ms=(np.rint(np.linspace(50,50+window,31)/.1)*.1).tolist(),native_seed=1729,raster_slot=0,
                artifacts={f.name:dict(bytes=f.stat().st_size,sha256=sha256(f)) for f in directory.iterdir() if f.is_file()}))
            for name in brian.device.run_args_arrays:
                path=(build/"static_arrays"/name).resolve()
                if path.parent==(build/"static_arrays").resolve() and path.name.startswith("init_") and path.is_file():path.unlink()
            times.append(time.monotonic()-tick);result["batches"].append(dict(index=counter,stage=stage,candidate=candidate,n=len(rows),wall_seconds=times[-1]))
            counter+=1;rows_all.extend(rows);write(root/"trials_partial.json",rows_all);write(root/"result.json",result)
            progress(root,stage,condition=candidate+f"/batch{counter-1} saved",pooling=model.representation if model else "synthetic",
                gain_multiplier=gain,batches_done=counter,batches_total=planned,stage_samples_done=sample_done+len(valid),stage_samples_total=sample_total or len(valid))
            return rows

        def run_items(items,model,gain,window,stage,candidate):
            rows=[]
            for start in range(0,len(items),20):rows.extend(batch(items[start:start+20]+[None]*max(0,20-len(items[start:start+20])),model,gain,window,stage,candidate,sample_done=start,sample_total=len(items)))
            return rows

        if job["comparison_stage"]=="calibrate":
            for duration in WINDOWS:
                for case in pilot_conditions(k,coherences=(.256,)):
                    if case["kind"]=="background_only" and duration!=500:continue
                    items=[dict(split="synthetic",index=i,repeat=i,label=case["favored_pool"] or 0) for i in range(20)]
                    batch(items,None,1.,duration,"controls",f"control-{case['id']}-{duration:g}",case["rates_hz"])
            ids=split["gpu_calibration_indices"]
            items=[dict(split="train_clean",index=i,repeat=0) for i in ids]
            items=[items[i] for i in np.random.default_rng(0).permutation(len(items))]
            for spec in job["cpu_selection"]["nominees"]:
                model=models[spec["id"]]
                train_max=train_maxima[spec["id"]]
                for gain in GAINS:
                    for duration in WINDOWS:
                        entry=dict(connector=spec["id"],gain=gain,window_ms=duration,parameters=model.parameters,status="pending")
                        cid=f"{spec['id']}|g{gain:g}|w{duration:g}"
                        max_rate=train_max*model.gain_hz(gain)
                        if max_rate*.1/1000>1:
                            entry.update(status="invalid",error="native_rate_bound_on_TRAIN")
                        else:
                            rows=run_items(items,model,gain,duration,"calibrating",cid)
                            entry.update(status="complete",metrics=metrics(rows,classes))
                        result["grid"].append(entry);write(root/"result.json",result)
            complete=sorted((r for r in result["grid"] if r["status"]=="complete"),key=grid_key)
            if not complete:raise ValueError("No physically valid completed grid setting")
            for setting in complete[:2]:
                cid=f"{setting['connector']}|g{setting['gain']:g}|w{setting['window_ms']:g}"
                rows=[]
                for pack in confirmation_batches(items):rows.extend(batch(pack,models[setting["connector"]],setting["gain"],setting["window_ms"],"confirming",cid))
                result["confirmed"].append(dict(setting,metrics=metrics(rows,classes)));write(root/"result.json",result)
            selected=min(result["confirmed"],key=grid_key);passed=technical_gate(selected["metrics"],k)
            selection=dict(schema="bridge_comparison_selection_v1",selected=selected,technical_gate_passed=passed,
                           test_labels_used=False,refit_on_all_clean_train=False)
            if passed:
                spec=next(s for s in job["cpu_selection"]["nominees"] if s["id"]==selected["connector"])
                model,path=fit(spec,list(range(len(data["samples"]["train_clean"]))),"all_train")
                selection.update(refit_on_all_clean_train=True,model_relative_path=path.relative_to(root).as_posix(),model_sha256=sha256(path))
            write(root/"selection.json",selection);result["selection"]=selection
        else:
            model=models[chosen_input["connector"]];gain=chosen_input["gain"];duration=chosen_input["window_ms"]
            items=[dict(split=s,index=i,repeat=0) for s in ("test_clean","test_noisy") for i in range(len(data["samples"][s]))]
            items=[items[i] for i in np.random.default_rng(0).permutation(len(items))]
            rows=run_items(items,model,gain,duration,"evaluating",model.fit_manifest.get("selected_connector",chosen_input["connector"])+f"|g{gain:g}|w{duration:g}")
            result["evaluation_by_split"]={s:metrics([r for r in rows if r["split"]==s],classes) for s in ("test_clean","test_noisy")}
            result["evaluation_by_noise"]={str(n):metrics([r for r in rows if r["noise_level"]==n],classes) for n in sorted({r["noise_level"] for r in rows})}
            repeated=run_items(make_repeat_items(data),model,gain,duration,"repeating",chosen_input["connector"]+f"|g{gain:g}|w{duration:g}")
            result["repeats"]=metrics(repeated,classes)
        result.update(status="complete",trial_count=len(rows_all),batch_wall_seconds=times)
    except Exception as exc:
        result.update(status="partial" if isinstance(exc,TimeoutError) else "failed",error=f"{type(exc).__name__}: {exc}")
        (root/"worker_failure.txt").write_text(traceback.format_exc())
    finally:write(root/"result.json",result)
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--worker",choices=("validate","evaluate"),required=True);parser.add_argument("--payload",type=Path,required=True)
    args=parser.parse_args();payload=json.loads(args.payload.read_text())
    if args.worker=="validate":
        from decision.timed_validation import run_gpu_timed_validation
        progress(Path(payload["root"]),"gpu_validation",condition="full-spiking timed CUDA equivalence")
        r=run_gpu_timed_validation(Path(payload["root"])/"gpu_validation",reference_dir=payload["validation_dir"],n_choices=(payload["config"]["n_choices"],),deadline_seconds=min(900,max(1,payload["work_deadline"]-time.monotonic())))
        raise SystemExit(0 if r.get("passed") else 2)
    result=evaluate(payload);raise SystemExit(0 if result["status"]=="complete" else 2)
