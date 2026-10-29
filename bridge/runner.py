"""Bounded CUDA execution of the frozen event-evidence bridge.

The controller uses no Torch, classifier, human targets or CPU simulator fallback.
Every executable launch resets twenty full circuits and reuses the documented
native random streams. Only clean TRAIN validation nominates pooling and gain.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from . import calibration_candidates, construct_schedule, fit_pooling, load_task_cache, prepare_split_manifest, select_candidate
from .data import fingerprint, sha256


def write(path, value):
    from decision.runner import _write
    _write(path, value)


def progress(root, phase, **fields):
    record = dict(schema="connected_bridge_progress_v1", phase=phase,
                  measured_at=datetime.now(timezone.utc).isoformat(), **fields)
    write(Path(root)/"progress.json", record)
    print("WANG_STAGE "+json.dumps(record,separators=(",",":")),flush=True)


def metrics(rows, classes):
    """Keep ties/timeouts in every accuracy denominator and confusion matrix."""
    k = len(classes)
    matrix = np.zeros((k,k+2),dtype=int)
    for row in rows:
        prediction = row["choice"] if row["choice"] >= 0 else k if row["tie"] else k+1
        matrix[row["label"],prediction] += 1
    totals = matrix.sum(axis=1)
    recall = [float(matrix[i,i]/totals[i]) if totals[i] else None for i in range(k)]
    latency = [row["neural_latency_ms"] for row in rows if row["choice"] >= 0]
    gaps = [row["rate_gap_hz"] for row in rows if row["choice"] >= 0]
    return dict(n=len(rows),classes=list(classes),prediction_columns=list(classes)+["tie","no_decision"],
        confusion_matrix=matrix.tolist(),accuracy=float(np.trace(matrix[:,:k])/len(rows)) if rows else None,
        balanced_accuracy=float(np.mean([r for r in recall if r is not None])) if rows else None,
        recall=recall,response_counts=matrix.sum(axis=0).tolist(),ties=sum(r["tie"] for r in rows),
        no_decisions=sum(r["timeout"] for r in rows),
        neural_latency_ms_quantiles=np.quantile(latency,[.1,.5,.9]).tolist() if latency else None,
        rate_gap_hz_quantiles=np.quantile(gaps,[.1,.5,.9]).tolist() if gaps else None,
        timing="simulation milliseconds from modeled sensory onset; not observed human DT or RT",
        confidence="uncalibrated winner-minus-runner-up firing-rate gap in Hz")


def make_repeat_items(cache):
    """Four sorted source images/class, clean + highest noise, five native slots."""
    samples = cache["samples"]
    highest = max(float(row["noise_level"]) for row in samples["test_noisy"])
    noisy = {row["source_id"]:i for i,row in enumerate(samples["test_noisy"]) if float(row["noise_level"]) == highest}
    items = []; selected_sources=[]
    for label in range(len(cache["classes"])):
        clean = sorted((row["source_id"],i) for i,row in enumerate(samples["test_clean"])
                       if row["label"] == label and row["source_id"] in noisy)
        if len(clean) < 4:
            raise ValueError("Four matched clean/high-noise source images per class are required")
        selected_sources.extend((source,index,noisy[source]) for source,index in clean[:4])
    # Match each clean/high-noise image to the same five native stream slots.
    # A batch contains four images x five repeats. The following batch changes
    # only their sensory inputs, providing paired noise-control comparisons.
    for start in range(0,len(selected_sources),4):
        for split,column in (("test_clean",1),("test_noisy",2)):
            for source in selected_sources[start:start+4]:
                for repeat in range(5):items.append(dict(split=split,index=source[column],repeat=repeat))
    return items


def find_source(input_root, task, expected):
    from .data import TASKS
    found = []
    for path in Path(input_root).rglob("fast_feature_manifest.json"):
        value = json.loads(path.read_text())
        if value.get("job") == TASKS[task][2] and value.get("kernel_slug") == expected["ref"]:
            if sha256(path) != expected["feature_manifest_sha256"]:
                raise ValueError("Mounted frozen feature manifest differs from the pinned source")
            found.append(path.parent)
    if len(found) != 1:
        raise ValueError(f"Expected one pinned source for {task}, found {len(found)}")
    return found[0]


def _prepare_models(cache, root):
    classes = cache["classes"]; samples = cache["samples"]["train_clean"]
    split = prepare_split_manifest(samples,classes)
    write(root/"train_split.json",split)
    indices = split["fit_indices"]
    labels = [samples[i]["label"] for i in indices]
    sources = [samples[i]["source_id"] for i in indices]
    models,invalid = {},{}
    for method in ("sum","globalmax"):
        try:
            model = fit_pooling(cache["events"]["train_clean"][indices],labels,classes,method,sources,cache["provenance"])
            models[method] = model
            write(root/"models"/f"calibration_{method}.json",model.to_dict())
        except ValueError as exc:
            invalid[method] = str(exc)
    write(root/"pooling_preflight.json",dict(valid_methods=list(models),invalid_methods=invalid))
    return split,models,invalid


def _child(mode, payload_path, root, work_deadline):
    from decision.runner import _stop
    log = root/(mode+".log")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])+os.pathsep+env.get("PYTHONPATH","")
    started = time.monotonic(); previous_key=None; phase_start=started; emitted=-100.; termination=None
    with log.open("wb") as stream:
        process=subprocess.Popen([sys.executable,"-u","-m","bridge.runner","--worker",mode,"--payload",str(payload_path)],
            stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=os.name=="posix")
        try:
            while process.poll() is None:
                now=time.monotonic(); detail={}
                try:detail=json.loads((root/"progress.json").read_text())
                except (OSError,ValueError):pass
                key=(detail.get("phase"),detail.get("condition"))
                if key != previous_key:previous_key=key;phase_start=now
                if now >= work_deadline:termination="budget_exhausted"
                elif now-phase_start > 900:termination="phase_timeout"
                if termination:_stop(process);break
                if now-emitted >= 10:
                    data={key:detail.get(key) for key in ("phase","condition","pooling","gain_multiplier","stage_samples_done",
                        "stage_samples_total","batches_done","batches_total") if detail.get(key) is not None}
                    data.update(schema="connected_bridge_heartbeat_v1",mode=mode,elapsed_seconds=now-started,
                        phase_elapsed_seconds=now-phase_start,remaining_work_seconds=max(0,work_deadline-now),
                        measured_at=datetime.now(timezone.utc).isoformat())
                    write(root/"heartbeat.json",data)
                    print("WANG_PROGRESS "+json.dumps(data,separators=(",",":")),flush=True);emitted=now
                time.sleep(.25)
        finally:
            if process.poll() is None:_stop(process)
    return dict(worker_exit_code=process.returncode,termination=termination,wall_seconds=time.monotonic()-started,
                log=str(log),log_sha256=sha256(log))


def run_connected(config, input_root, output_dir, *, deadline, provenance, validation_evidence):
    from decision.runner import gpu_preflight
    root=Path(output_dir).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError("A connected baseline requires a fresh output directory")
    started=time.monotonic();work_deadline=deadline-300
    task=f"{config.n_choices}class"
    report=dict(schema="frozen_vision_wang_baseline_v1",status="starting",task=task,config=config.to_dict(),
        provenance=provenance,vision_connected=True,snn_training=False,human_fitting=False,cpu_fallback=False,
        started_at=datetime.now(timezone.utc).isoformat(),stage_total=3,stages_complete=[],
        output_reserve_seconds=300,random_policy="20 independent native streams within a batch; same compiled seed reused across executable launches; paired calibration candidates; not independent noise repetitions across every image")
    try:
        source=find_source(input_root,task,provenance["extraction_source"])
        cache=load_task_cache(source,task)
        report["feature_provenance"]=cache["provenance"]
        split,models,invalid=_prepare_models(cache,root)
        report["pooling_preflight"]=dict(valid_methods=list(models),invalid_methods=invalid)
        if not models:
            report.update(status="blocked_empty_population",reason="No agreed pooling variant supplies every class; no GPU simulation was started")
            return report
        report["preflight"]=gpu_preflight()
        payload=dict(config=asdict(config),root=str(root),source_root=str(source),task=task,
                     work_deadline=work_deadline,provenance=provenance,validation_evidence=validation_evidence)
        write(root/"worker_payload.json",payload)
        write(root/"report.json",report)
        gate=_child("validation",root/"worker_payload.json",root,work_deadline)
        report["validation_process"]=gate
        gpu_report=json.loads((root/"gpu_validation/report.json").read_text()) if (root/"gpu_validation/report.json").exists() else {}
        report["gpu_validation"]=gpu_report
        if gate["worker_exit_code"] or gate["termination"] or not gpu_report.get("passed"):
            raise RuntimeError("Time-varying CUDA reference gate did not pass; evaluation not started")
        process=_child("evaluate",root/"worker_payload.json",root,work_deadline)
        report["evaluation_process"]=process
        worker=json.loads((root/"connected_result.json").read_text()) if (root/"connected_result.json").exists() else {}
        report.update(result=worker,status=worker.get("status","failed"),stages_complete=worker.get("stages_complete",[]))
        if process["termination"]:report.update(status="partial",reason=process["termination"])
        elif process["worker_exit_code"]:report.update(status="failed",reason=worker.get("error","Evaluation worker failed"))
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        (root/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
    finally:
        report.update(ended_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-started)
        report["artifacts"]={p.relative_to(root).as_posix():dict(bytes=p.stat().st_size,sha256=sha256(p))
            for p in sorted(root.rglob("*")) if p.is_file() and p.name!="report.json"}
        write(root/"report.json",report)
        print("WANG_FINISHED "+json.dumps(dict(status=report["status"],kind="connected",n_choices=config.n_choices,
            completed_conditions=len(report["stages_complete"]),stages_total=3),separators=(",",":")),flush=True)
    return report


def _evaluation_worker(payload):
    import brian2 as brian
    from decision.config import WangConfig
    from decision.inputs import RateSchedule
    from decision.model import build_network
    from decision.readout import causal_rates,threshold_readout
    from decision.runner import _array_payload,_debug_sources
    root=Path(payload["root"]);cfg=WangConfig(**payload["config"]);k=cfg.n_choices;b=cfg.batch_size
    cache=load_task_cache(payload["source_root"],payload["task"]);classes=cache["classes"]
    split,models,invalid=_prepare_models(cache,root)
    result=dict(status="running",stages_complete=[],batches=[],calibration=[],invalid_methods=invalid)
    write(root/"connected_result.json",result)
    build=Path(os.environ.get("WANG_BUILD_ROOT","/kaggle/temp/connected_wang"))/"main_connected"
    build.mkdir(parents=True,exist_ok=True)
    rows_all=[];batch_times=[];batch_counter=0
    calibration_items=[dict(split="train_clean",index=i,repeat=0) for i in split["calibration_indices"]]
    calibration_items=[calibration_items[i] for i in np.random.default_rng(0).permutation(len(calibration_items))]
    test_items=[dict(split=s,index=i,repeat=0) for s in ("test_clean","test_noisy") for i in range(len(cache["samples"][s]))]
    rng=np.random.default_rng(0);test_items=[test_items[i] for i in rng.permutation(len(test_items))]
    repeat_items=make_repeat_items(cache)
    candidates=[c for c in calibration_candidates() if c["method"] in models]
    total_batches=len(candidates)*math.ceil(len(calibration_items)/b)+math.ceil(len(test_items)/b)+math.ceil(len(repeat_items)/b)
    result["planned_batches"]=total_batches
    try:
        progress(root,"compiling",condition="connected graph",batches_done=0,batches_total=total_batches)
        compile_start=time.monotonic()
        zero=RateSchedule(np.zeros((30000,b,k)),dt_ms=.1)
        bundle=build_network(cfg,backend="cuda_standalone",stimulus_rates_hz=zero,build_directory=build)
        flags=list(brian.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc)
        brian.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[flag for flag in flags if flag not in ("-use_fast_math","--use_fast_math")]
        bundle.run();brian.device.build(directory=str(build),run=False)
        result["compile_seconds"]=time.monotonic()-compile_start
        result["compile_flags"]=list(brian.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc)
        write(root/"connected_result.json",result)

        def execute_items(items,model,multiplier,stage,candidate_id="selected"):
            nonlocal batch_counter
            rows=[]
            gain=model.gain_hz(multiplier)
            for start in range(0,len(items),b):
                now=time.monotonic()
                if payload["work_deadline"]-now < (max(batch_times)*1.1 if batch_times else 45):
                    raise TimeoutError("Work budget insufficient for another full batch")
                selected=items[start:start+b]
                progress(root,stage,condition=f"{candidate_id}/batch{start//b}",pooling=model.method,gain_multiplier=multiplier,
                    stage_samples_done=start,stage_samples_total=len(items),batches_done=batch_counter,batches_total=total_batches)
                tick=time.monotonic()
                events=np.stack([cache["events"][item["split"]][item["index"]] for item in selected])
                evidence=model.transform(events)
                padded=np.zeros((b,30,k));padded[:len(selected)]=evidence
                schedule=construct_schedule(padded,gain)
                brian.device.run(run_args=bundle.run_args(RateSchedule(schedule,dt_ms=.1)),results_directory="current_results",with_output=False)
                output=bundle.collect();counts=output["pool_counts"];times=output["time_ms"]
                if counts.shape!=(b,k,30000) or not np.allclose(times,np.arange(30000)*.1,rtol=0,atol=1e-8):
                    raise ValueError("CUDA returned wrong output shape/time grid")
                rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50)
                readout=threshold_readout(rates,times,threshold_hz=25,stimulus_on_ms=50)
                directory=root/"batches"/f"batch_{batch_counter:04d}";directory.mkdir(parents=True,exist_ok=True)
                active=schedule[500:5500];input_mean=active.mean(axis=0);input_peak=active.max(axis=0)
                metadata=[]
                for slot,item in enumerate(selected):
                    sample=cache["samples"][item["split"]][item["index"]]
                    choice=int(readout["choice"][slot]);cross=float(readout["crossing_time_ms"][slot])
                    row=dict(trial_uid=f"{stage}/{candidate_id}/{item['split']}/{item['index']}/r{item['repeat']}",stage=stage,candidate=candidate_id,
                        batch=batch_counter,slot=slot,split=item["split"],source_index=item["index"],source_id=sample["source_id"],
                        relative_path=sample["relative_path"],label=sample["label"],class_name=sample["class_name"],
                        noise_level=sample["noise_level"],repeat=item["repeat"],choice=choice,
                        choice_class=classes[choice] if choice>=0 else None,tie=bool(readout["tie"][slot]),timeout=bool(readout["timeout"][slot]),
                        crossing_time_ms=cross if np.isfinite(cross) else None,
                        neural_latency_ms=float(readout["neural_latency_ms"][slot]) if np.isfinite(readout["neural_latency_ms"][slot]) else None,
                        rate_gap_hz=float(readout["confidence_rate_gap_hz"][slot]) if np.isfinite(readout["confidence_rate_gap_hz"][slot]) else None,
                        input_mean_hz=input_mean[slot].tolist(),input_peak_hz=input_peak[slot].tolist(),
                        pooling=model.method,gain_multiplier=multiplier,gain_hz=gain)
                    rows.append(row);metadata.append(row)
                payload_arrays=_array_payload(output)
                np.savez_compressed(directory/"activity.npz",**payload_arrays,input_evidence=padded,gain_hz=np.asarray(gain))
                np.savez_compressed(directory/"readout.npz",**readout)
                write(directory/"trials.json",metadata)
                write(directory/"batch.json",dict(stage=stage,candidate=candidate_id,valid_slots=len(selected),padded_slots=b-len(selected),
                    input_shape=list(schedule.shape),input_window_ms=[50,550],bin_boundaries_ms=(np.rint(np.linspace(50,550,31)/.1)*.1).tolist(),
                    model_sha256=fingerprint(model.to_dict()),raster_slot=0,raster_trial_uid=metadata[0]["trial_uid"],
                    random_stream_policy="Native stream ID equals slot; fixed compiled seed reused at each executable launch",
                    artifacts={p.name:dict(sha256=sha256(p),bytes=p.stat().st_size) for p in directory.iterdir() if p.is_file()}))
                # Outputs are durable before recycling our private compiler input
                # files. Brian checks existence before writing each next override.
                for name in brian.device.run_args_arrays:
                    path=(build/"static_arrays"/name).resolve()
                    if path.parent==(build/"static_arrays").resolve() and path.name.startswith("init_") and path.is_file():path.unlink()
                elapsed=time.monotonic()-tick;batch_times.append(elapsed);batch_counter+=1
                result["batches"].append(dict(index=batch_counter-1,stage=stage,candidate=candidate_id,n=len(selected),wall_seconds=elapsed,
                    path=directory.relative_to(root).as_posix()))
                result["remaining_forecast_seconds"]=max(batch_times)*(total_batches-batch_counter)*1.15
                write(root/"connected_result.json",result)
                rows_all.extend(metadata)
                write(root/"trials_partial.json",rows_all)
                progress(root,stage,condition=f"{candidate_id}/batch{start//b} saved",pooling=model.method,gain_multiplier=multiplier,
                    stage_samples_done=start+len(selected),stage_samples_total=len(items),batches_done=batch_counter,batches_total=total_batches)
                del output,counts,rates,schedule,padded,payload_arrays
            return rows

        for candidate in candidates:
            name=f"{candidate['method']}_g{candidate['gain_multiplier']:g}"
            rows=execute_items(calibration_items,models[candidate["method"]],candidate["gain_multiplier"],"calibrating",name)
            summary=metrics(rows,classes)
            result["calibration"].append(dict(candidate,balanced_accuracy=summary["balanced_accuracy"],metrics=summary))
            write(root/"calibration_results.json",result["calibration"])
        selected=select_candidate(result["calibration"])
        result["selected_candidate"]=selected;result["stages_complete"].append("calibration")
        train=cache["samples"]["train_clean"]
        model=fit_pooling(cache["events"]["train_clean"],[r["label"] for r in train],classes,selected["method"],
                          [r["source_id"] for r in train],cache["provenance"])
        write(root/"models/selected_pooling.json",model.to_dict())
        write(root/"selection.json",dict(selected=selected,selection_rule="highest clean-TRAIN-validation balanced accuracy; then lower gain; then sum",
            test_labels_used_for_selection=False,refit_on_all_clean_train=True,final_gain_hz=model.gain_hz(selected["gain_multiplier"])))
        main=execute_items(test_items,model,selected["gain_multiplier"],"evaluating")
        result["evaluation"]=metrics(main,classes)
        result["evaluation_by_noise"]={str(level):metrics([r for r in main if r["noise_level"]==level],classes)
                                        for level in sorted({r["noise_level"] for r in main})}
        result["evaluation_counts"]={s:sum(r["split"]==s for r in main) for s in ("test_clean","test_noisy")}
        result["stages_complete"].append("evaluation");write(root/"evaluation_summary.json",result["evaluation_by_noise"])
        repeated=execute_items(repeat_items,model,selected["gain_multiplier"],"repeating")
        result["repeats"]=metrics(repeated,classes);result["repeat_manifest"]=repeat_items
        result["stages_complete"].append("repeats");result.update(status="complete",trial_count=len(rows_all))
    except TimeoutError as exc:
        result.update(status="partial",reason=str(exc))
    except Exception as exc:
        result.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        (root/"evaluation_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
    finally:
        write(root/"trials_partial.json",rows_all)
        result["batch_wall_seconds"]=batch_times
        result["generated_sources"]=_debug_sources(build,root/"generated_cuda_sources.zip")
        write(root/"connected_result.json",result)
        if rows_all:
            fields=[key for key in rows_all[0] if key not in ("input_mean_hz","input_peak_hz")]
            with (root/"predictions.csv").open("w",newline="",encoding="utf-8") as stream:
                writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows_all)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=("validation","evaluate"),required=True)
    parser.add_argument("--payload",type=Path,required=True)
    args=parser.parse_args();payload=json.loads(args.payload.read_text());root=Path(payload["root"])
    if args.worker=="validation":
        from decision.timed_validation import run_gpu_timed_validation
        progress(root,"gpu_validation",condition="time-varying CUDA gate")
        result=run_gpu_timed_validation(root/"gpu_validation",reference_dir=payload["validation_evidence"]["reference_dir"],
            n_choices=(payload["config"]["n_choices"],),deadline_seconds=min(900,payload["work_deadline"]-time.monotonic()))
        return 0 if result.get("passed") else 1
    result=_evaluation_worker(payload)
    return 0 if result["status"] in ("complete","partial") else 1


if __name__=="__main__":raise SystemExit(main())
