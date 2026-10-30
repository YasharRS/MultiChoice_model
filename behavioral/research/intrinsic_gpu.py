"""Full-spiking GPU banks that vary the intrinsic Wang circuit, not SNN weights."""
from __future__ import annotations
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import json,os,subprocess,sys,time,traceback
import numpy as np
from behavioral.pilot.common import read,write,sha,THRESHOLDS
from behavioral.pilot.protocol import contrast
from behavioral.pilot.gpu import validate_plan,model_from_inputs
from .intrinsic_plan import control_evidence
from bridge.comparison_data import load_regional
from bridge.schedule import construct_schedule
from bridge.runner import progress
from decision.config import WangConfig

def child_evaluate(payload):
    import brian2 as br
    if payload['job'].get('circuit_variant','core_runtime_v1')=='extended_runtime_v2':
        from decision.extended import build_extended_network as build_network,ExtendedCircuit as CircuitParameters
    else:
        from decision.tunable import build_tunable_network as build_network,CircuitParameters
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
        build=Path(os.environ.get("WANG_BUILD_ROOT","/kaggle/temp/intrinsic_search"))/plan["stage"]
        progress(root,"compiling",condition="frozen 20x2000 full circuits; 50-1050ms envelope")
        network=build_network(cfg,backend="cuda_standalone",stimulus_rates_hz=RateSchedule(np.zeros((30000,20,cfg.n_choices))),build_directory=build)
        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if s not in ("-use_fast_math","--use_fast_math")]
        network.run();br.device.build(directory=str(build),run=False)
        key="regional_sum" if model.representation=="regional_sum" else "global_sum"
        for b in plan["batches"]:
            if payload["work_deadline"]-time.monotonic()<(max(times)*1.2 if times else 60):raise TimeoutError("Insufficient remaining budget for a complete native batch")
            tick=time.monotonic();setting=b["setting"];e=np.zeros((20,30,cfg.n_choices));valid=[]
            gain=model.gain_hz(setting["gain"])
            for slot,item in enumerate(b["items"]):
                if item is None:continue
                if "control" in item:
                    e[slot]=control_evidence(item,cfg.n_choices,gain);valid.append(slot);continue
                sample=data["samples"][item["split"]][item["index"]]
                if (sample["source_id"],sample["label"],sample["noise_level"])!=(item["source_id"],item["label"],item["noise_level"]):raise ValueError("Source/label/noise/native-slot mismatch")
                e[slot]=model.transform(data["arrays"][key][item["split"]][item["index"]:item["index"]+1])[0];valid.append(slot)
            if not all("control" in item for item in b["items"] if item is not None):e=contrast(e,setting["contrast"])
            parameters=CircuitParameters.from_dict(setting["circuit"])
            schedule=construct_schedule(e,gain,offset_ms=50+setting["window_ms"])
            progress(root,b["phase"],condition=setting["id"]+f"/batch{b['index']}",pooling=model.representation,gain_multiplier=setting["gain"],
                batches_done=b["index"],batches_total=len(plan["batches"]),remaining_work_seconds=max(0,payload["work_deadline"]-time.monotonic()))
            br.device.run(run_args=network.run_args(RateSchedule(schedule),parameters),results_directory="current_results",with_output=False)
            raw=network.collect();counts=raw["pool_counts"];t=raw["time_ms"]
            if counts.shape!=(20,cfg.n_choices,30000) or not np.allclose(t,np.arange(30000)*.1,atol=1e-8,rtol=0):raise ValueError("Bad full-circuit counts/clock")
            rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50)
            readouts={f"h{h:g}_{name}":v for h in THRESHOLDS for name,v in threshold_readout(rates,t,threshold_hz=h,stimulus_on_ms=50).items()}
            folder=root/"batches"/f"batch_{b['index']:04d}";folder.mkdir(parents=True)
            np.savez_compressed(folder/"activity.npz",**_array_payload(raw),input_evidence=e,gain_hz=gain)
            np.savez_compressed(folder/"readout.npz",**readouts)
            write(folder/"batch.json",dict(b,valid_slots=valid,padded_slots=[i for i in range(20) if i not in valid],
                native_seed=1729,circuit_parameters=parameters.to_dict(),input_window_ms=[50,50+setting["window_ms"]],model_sha256=job["model_source"]["sha256"],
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

def neural_seed_for_job(job):
    seed=job.get('native_seed',1729);plan=job['native_plan']
    if plan['stage'] in ('robust_full_repeated','robust_subset_repeated'):
        if seed==1729 or seed!=plan.get('neural_seed'):raise ValueError('Repeated confirmation needs its explicit fresh native seed')
    elif seed!=1729:raise ValueError('Existing search experiments retain their native seed')
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32:raise ValueError('Native seed must be an unsigned32-bit integer')
    return seed


def run_stage(job,inputs,output,deadline,validation_dir):
    from decision.runner import gpu_preflight,_stop
    from bridge.compare_runner import source_root
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError(root)
    sensory_kind=job.get('sensory_kind','frozen_original_mapping')
    if sensory_kind not in ('frozen_original_mapping','prepared_evidence_capsule'):raise ValueError('Unknown native sensory provider')
    envelope=job.get('stimulus_envelope_ms',1050)
    if not 50<envelope<=3000:raise ValueError('Invalid native stimulus envelope')
    cfg=WangConfig(job['n_choices'],batch_size=20,seed=neural_seed_for_job(job),stim_on_ms=50,stim_off_ms=envelope)
    variant=job.get('circuit_variant','core_runtime_v1')
    if variant not in ('core_runtime_v1','extended_runtime_v2'):raise ValueError('Unknown intrinsic circuit variant')
    validation_module='decision.extended_validation' if variant=='extended_runtime_v2' else 'decision.tunable_validation'
    optimized=['w_plus','inhibition_scale','tau_nmda_ms','background_scale']
    if variant=='extended_runtime_v2':optimized+=['selective_recurrence_scale','excitatory_tau_ms']
    full=job['native_plan']['stage'] in ('robust_full_repeated','robust_subset_repeated')
    if full and job.get('recurrent_fitting') is not False:raise ValueError('Repeated confirmation must keep its selected Wang circuit fixed')
    report=dict(schema='intrinsic_wang_gpu_report_v1',status='starting',job=job,config=cfg.to_dict(),snn_training=False,
        recurrent_fitting=not full,human_fitting=False,human_data_uploaded=False,cpu_fallback=False,
        optimized_circuit_parameters=[] if full else optimized,circuit_variant=variant)
    if full:report['fixed_circuit_parameters']=job['native_plan']['batches'][0]['setting']['circuit']
    if full:report['repeated_scope']=job['native_plan']['coverage'].get('scope','full_clean_noisy_evaluation')
    started=time.monotonic()
    def supervise(command,mode,limit):
        env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[2])+os.pathsep+os.environ.get('PYTHONPATH',''))
        with (root/(mode+'.log')).open('w') as stream:
            process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=os.name=='posix')
            emitted=0;last=None;phase_started=time.monotonic()
            try:
                while process.poll() is None:
                    now=time.monotonic()
                    try:p=read(root/'progress.json')
                    except (OSError,ValueError):p={}
                    key=(p.get('phase'),p.get('condition'))
                    if key!=last:last=key;phase_started=now
                    if now>=limit or now-phase_started>900:_stop(process);report['termination']=mode+'_time_limit';break
                    if now-emitted>=10:
                        p.update(elapsed_seconds=now-started,remaining_work_seconds=max(0,deadline-300-now),measured_at=datetime.now(timezone.utc).isoformat())
                        write(root/'heartbeat.json',p);print('WANG_PROGRESS '+json.dumps(p,separators=(',',':')),flush=True);emitted=now
                    time.sleep(.5)
            finally:
                if process.poll() is None:_stop(process)
        return process.returncode
    try:
        validate_plan(job['native_plan'])
        if sensory_kind=='prepared_evidence_capsule':
            from bridge.evidence_capsule import EvidenceCapsule
            spec=job['evidence_capsule'];code_root=Path(__file__).resolve().parents[2];source=(code_root/spec['relative_directory']).resolve()
            if not source.is_relative_to(code_root):raise ValueError('Sensory capsule escaped immutable code bundle')
            task=f"{cfg.n_choices}class";capsule=EvidenceCapsule(source,spec['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
            for batch in job['native_plan']['batches']:
                if batch['setting']['evidence_case'] not in capsule.cases or 50+batch['setting']['window_ms']>envelope:
                    raise ValueError('Unknown sensory mapping or input truncated by native envelope')
            report['evidence_capsule_sha256']=spec['manifest_sha256'];worker_module='behavioral.research.connector_gpu'
        else:
            if 'evidence_capsule' in job or envelope!=1050:raise ValueError('Legacy intrinsic jobs keep their original source/envelope contract')
            source=source_root(inputs,job['regional_source']);worker_module='behavioral.research.intrinsic_gpu'
        report['sensory_kind']=sensory_kind;report['gpu_preflight']=gpu_preflight()
        payload=dict(job=job,config=asdict(cfg),root=str(root),source=str(source),inputs=str(inputs),work_deadline=deadline-300)
        write(root/'payload.json',payload);write(root/'report.json',report)
        progress(root,'gpu_validation',condition='runtime Wang parameter / CPU-CUDA / isolated replica gate')
        code=supervise([sys.executable,'-u','-m',validation_module,'--output',str(root/'gpu_validation'),
            '--reference',str(validation_dir),'--k',str(cfg.n_choices)],'validate',min(deadline-300,time.monotonic()+600))
        gate=read(root/'gpu_validation/report.json') if (root/'gpu_validation/report.json').exists() else {}
        report['gpu_validation']=gate
        if code or not gate.get('passed'):raise RuntimeError('Parameterized full Wang CUDA gate failed')
        # Compiled gate intermediates are disposable build products. Keep the
        # numerical NPZ fixtures/reports/logs, and move only the compiler cache
        # outside working outputs so later stages do not publish ~800 redundant
        # generated files per job. Previously submitted publications are intact.
        import shutil
        generated=(root/'gpu_validation/cuda_build').resolve()
        expected=(root/'gpu_validation').resolve()
        if generated.is_dir() and generated.parent==expected:
            cache=Path('/kaggle/temp/intrinsic_gate_cache')/(job['job']+'-'+str(os.getpid()))
            cache.parent.mkdir(parents=True,exist_ok=True)
            if cache.exists():raise FileExistsError('Gate build cache destination already exists')
            shutil.move(str(generated),str(cache));report['temporary_gate_build_cache']=str(cache)
        exitcode=supervise([sys.executable,'-u','-m',worker_module,'--payload',str(root/'payload.json')],'evaluate',deadline-300)
        result=read(root/'result.json') if (root/'result.json').exists() else {}
        report.update(result=result,worker_exit_code=exitcode,status=result.get('status','failed'))
        if exitcode or report.get('termination'):report['status']='partial' if report.get('termination') else 'failed'
    except Exception as exc:
        report.update(status='failed',error=type(exc).__name__+': '+str(exc));(root/'failure.txt').write_text(traceback.format_exc())
    finally:
        report['wall_seconds']=time.monotonic()-started
        report['artifacts']={p.relative_to(root).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in root.rglob('*') if p.is_file() and p.name!='report.json'}
        write(root/'report.json',report);print('WANG_FINISHED '+json.dumps(dict(kind='intrinsic_search',status=report['status'],n_choices=cfg.n_choices)),flush=True)
    return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--payload',type=Path,required=True);a=p.parse_args()
    result=child_evaluate(read(a.payload));raise SystemExit(0 if result['status']=='complete' else 2)
