"""GPU-only frozen full-circuit trajectory banks. No human rows enter this worker."""
from __future__ import annotations
import json,os,subprocess,sys,time,traceback
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .common import read,write,sha,fingerprint,THRESHOLDS
from .protocol import contrast
from bridge.comparison_data import load_regional
from bridge.evidence import EvidenceModel
from bridge.schedule import construct_schedule
from bridge.runner import progress
from decision.config import WangConfig

def validate_plan(plan):
    copy=dict(plan);expected=copy.pop("plan_sha256")
    if fingerprint(copy)!=expected or plan["human_outcomes_included"] or plan["batch_size"]!=20 or plan["seed"]!=1729:raise ValueError("Native identity plan changed")
    for i,b in enumerate(plan["batches"]):
        if b["index"]!=i or len(b["items"])!=20:raise ValueError("Malformed native batch")

def model_from_inputs(inputs,source):
    paths=[p for p in Path(inputs).rglob("selection.json") if sha(p)==source["selection_sha256"]]
    if len(paths)!=1:raise ValueError("Expected one exact frozen TRAIN selection")
    selection=read(paths[0]);path=paths[0].parent/selection["model_relative_path"]
    if sha(path)!=source["sha256"] or sha(path.with_suffix(".json"))!=source["metadata_sha256"]:raise ValueError("Frozen connector differs")
    return EvidenceModel.load(path)

def child_evaluate(payload):
    import brian2 as br
    from decision.model import build_network
    from decision.inputs import RateSchedule
    from decision.readout import causal_rates,threshold_readout
    from decision.runner import _array_payload
    root=Path(payload["root"]);job=payload["job"];plan=job["native_plan"];validate_plan(plan)
    cfg=WangConfig(**payload["config"]);data=load_regional(payload["source"],f"{cfg.n_choices}class",job["regional_source"]["manifest_sha256"])
    model=model_from_inputs(payload["inputs"],job["model_source"])
    if tuple(data["classes"])!=model.classes or model.fit_manifest["provenance"]["checkpoint_sha256"]!=job["expected_checkpoint_sha256"][f"{cfg.n_choices}class"]:raise ValueError("Frozen model/task provenance differs")
    result=dict(schema="human_pilot_native_result_v1",status="starting",stage=plan["stage"],batches=[],planned_batches=len(plan["batches"]),
        native_plan_sha256=plan["plan_sha256"],model_sha256=job["model_source"]["sha256"],human_rows_used=False)
    write(root/"native_plan.json",plan);write(root/"result.json",result)
    times=[]
    try:
        build=Path(os.environ.get("WANG_BUILD_ROOT","/kaggle/temp/human_pilot"))/plan["stage"]
        progress(root,"compiling",condition="frozen 20x2000 full circuits; 50-1050ms envelope")
        network=build_network(cfg,backend="cuda_standalone",stimulus_rates_hz=RateSchedule(np.zeros((30000,20,cfg.n_choices))),build_directory=build)
        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if s not in ("-use_fast_math","--use_fast_math")]
        network.run();br.device.build(directory=str(build),run=False)
        key="regional_sum" if model.representation=="regional_sum" else "global_sum"
        for b in plan["batches"]:
            if payload["work_deadline"]-time.monotonic()<(max(times)*1.2 if times else 60):raise TimeoutError("Insufficient remaining budget for a complete native batch")
            tick=time.monotonic();setting=b["setting"];e=np.zeros((20,30,cfg.n_choices));valid=[]
            for slot,item in enumerate(b["items"]):
                if item is None:continue
                sample=data["samples"][item["split"]][item["index"]]
                if (sample["source_id"],sample["label"],sample["noise_level"])!=(item["source_id"],item["label"],item["noise_level"]):raise ValueError("Source/label/noise/native-slot mismatch")
                e[slot]=model.transform(data["arrays"][key][item["split"]][item["index"]:item["index"]+1])[0];valid.append(slot)
            e=contrast(e,setting["contrast"]);gain=model.gain_hz(setting["gain"])
            schedule=construct_schedule(e,gain,offset_ms=50+setting["window_ms"])
            progress(root,b["phase"],condition=setting["id"]+f"/batch{b['index']}",pooling=model.representation,gain_multiplier=setting["gain"],
                batches_done=b["index"],batches_total=len(plan["batches"]),remaining_work_seconds=max(0,payload["work_deadline"]-time.monotonic()))
            br.device.run(run_args=network.run_args(RateSchedule(schedule)),results_directory="current_results",with_output=False)
            raw=network.collect();counts=raw["pool_counts"];t=raw["time_ms"]
            if counts.shape!=(20,cfg.n_choices,30000) or not np.allclose(t,np.arange(30000)*.1,atol=1e-8,rtol=0):raise ValueError("Bad full-circuit counts/clock")
            rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50)
            readouts={f"h{h:g}_{name}":v for h in THRESHOLDS for name,v in threshold_readout(rates,t,threshold_hz=h,stimulus_on_ms=50).items()}
            folder=root/"batches"/f"batch_{b['index']:04d}";folder.mkdir(parents=True)
            np.savez_compressed(folder/"activity.npz",**_array_payload(raw),input_evidence=e,gain_hz=gain)
            np.savez_compressed(folder/"readout.npz",**readouts)
            write(folder/"batch.json",dict(b,valid_slots=valid,padded_slots=[i for i in range(20) if i not in valid],
                native_seed=1729,input_window_ms=[50,50+setting["window_ms"]],model_sha256=job["model_source"]["sha256"],
                bin_boundaries_ms=(np.rint(np.linspace(50,50+setting["window_ms"],31)/.1)*.1).tolist(),raster_slot=0,
                artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in folder.iterdir() if p.is_file()}))
            for name in br.device.run_args_arrays:
                path=(build/"static_arrays"/name).resolve()
                if path.parent==(build/"static_arrays").resolve() and path.name.startswith("init_") and path.is_file():path.unlink()
            times.append(time.monotonic()-tick)
            result["batches"].append(dict(index=b["index"],candidate=setting["id"],phase=b["phase"],n=len(valid),wall_seconds=times[-1]))
            write(root/"result.json",result)
            progress(root,b["phase"],condition=setting["id"]+f"/batch{b['index']} saved",batches_done=len(result["batches"]),batches_total=len(plan["batches"]),
                gain_multiplier=setting["gain"],remaining_work_seconds=max(0,payload["work_deadline"]-time.monotonic()))
        result.update(status="complete",trial_count=sum(b["n"] for b in result["batches"]))
    except Exception as exc:
        result.update(status="partial" if isinstance(exc,TimeoutError) else "failed",error=f"{type(exc).__name__}: {exc}")
        (root/"worker_failure.txt").write_text(traceback.format_exc())
    finally:write(root/"result.json",result)
    return result

def run_stage(job,inputs,output,deadline,validation_dir):
    from decision.runner import gpu_preflight,_stop
    from bridge.compare_runner import _child,source_root
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError(root)
    cfg=WangConfig(job["n_choices"],batch_size=20,seed=1729,stim_on_ms=50,stim_off_ms=1050)
    report=dict(schema="human_pilot_gpu_report_v1",status="starting",job=job,config=cfg.to_dict(),snn_training=False,
        recurrent_fitting=False,human_fitting=False,human_data_uploaded=False,cpu_fallback=False,started_at=datetime.now(timezone.utc).isoformat())
    started=time.monotonic()
    try:
        validate_plan(job["native_plan"]);source=source_root(inputs,job["regional_source"])
        report["gpu_preflight"]=gpu_preflight()
        payload=dict(job=job,config=asdict(cfg),root=str(root),source=str(source),inputs=str(inputs),validation_dir=str(validation_dir),work_deadline=deadline-300)
        write(root/"payload.json",payload);write(root/"report.json",report)
        gate=_child("validate",root/"payload.json",root,deadline-300)
        report["validation_process"]=gate;gpu=read(root/"gpu_validation/report.json")
        report["gpu_validation"]=gpu
        if gate["worker_exit_code"] or not gpu.get("passed"):raise RuntimeError("Full-spiking timed CUDA fidelity failed")
        env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[2])+os.pathsep+os.environ.get("PYTHONPATH",""))
        last=None;phase_started=time.monotonic();emitted=0
        with (root/"evaluate.log").open("w") as stream:
            process=subprocess.Popen([sys.executable,"-u","-m","behavioral.pilot.gpu","--payload",str(root/"payload.json")],stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=os.name=="posix")
            try:
                while process.poll() is None:
                    now=time.monotonic()
                    try:p=read(root/"progress.json")
                    except (OSError,ValueError):p={}
                    identity=(p.get("phase"),p.get("condition"))
                    if identity!=last:last=identity;phase_started=now
                    if now>=deadline-300 or now-phase_started>900:_stop(process);report["termination"]="budget_or_phase_timeout";break
                    if now-emitted>=10:
                        p.update(elapsed_seconds=now-started,remaining_work_seconds=max(0,deadline-300-now),measured_at=datetime.now(timezone.utc).isoformat())
                        write(root/"heartbeat.json",p);print("WANG_PROGRESS "+json.dumps(p,separators=(",",":")),flush=True);emitted=now
                    time.sleep(.5)
            finally:
                if process.poll() is None:_stop(process)
        result=read(root/"result.json") if (root/"result.json").exists() else {}
        report.update(result=result,worker_exit_code=process.returncode,status=result.get("status","failed"))
        if process.returncode or report.get("termination"):report["status"]="partial" if report.get("termination") else "failed"
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}");(root/"failure.txt").write_text(traceback.format_exc())
    finally:
        report.update(ended_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-started)
        report["artifacts"]={p.relative_to(root).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in root.rglob("*") if p.is_file() and p.name!="report.json"}
        write(root/"report.json",report);print("WANG_FINISHED "+json.dumps(dict(kind="connected",status=report["status"],n_choices=cfg.n_choices)),flush=True)
    return report

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--payload",type=Path,required=True);a=parser.parse_args()
    r=child_evaluate(read(a.payload));raise SystemExit(0 if r["status"]=="complete" else 2)
