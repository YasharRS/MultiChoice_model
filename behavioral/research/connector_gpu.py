"""Full 20x2000 Wang simulations with explicit, hash-bound robust sensory capsules."""
from __future__ import annotations
from pathlib import Path
import json,os,time,traceback
import numpy as np
from behavioral.pilot.common import read,write,sha,THRESHOLDS
from behavioral.pilot.gpu import validate_plan
from behavioral.pilot.protocol import contrast
from behavioral.research.intrinsic_plan import control_evidence
from bridge.evidence_capsule import EvidenceCapsule
from bridge.schedule import construct_schedule
from bridge.runner import progress
from decision.config import WangConfig


def batch_input(capsule,batch,cfg):
    """Bind actual image identities to twenty isolated physical input schedules."""
    from decision.extended import ExtendedCircuit
    setting=batch['setting'];name=setting['evidence_case'];gain=capsule.gain_hz(name,setting['gain'])
    if len(batch['items'])!=20 or cfg.batch_size!=20 or gain<=0:raise ValueError('Twenty slots and a positive task-wide gain required')
    if 50+setting['window_ms']>cfg.stim_off_ms:raise ValueError('Sensory window would be truncated')
    e=np.zeros((20,30,cfg.n_choices));valid=[]
    kinds={'control' in item for item in batch['items'] if item is not None}
    if len(kinds)!=1:raise ValueError('Do not mix sensory/control trials in a batch')
    for slot,item in enumerate(batch['items']):
        if item is None:continue
        e[slot]=control_evidence(item,cfg.n_choices,gain) if 'control' in item else capsule.evidence(name,item);valid.append(slot)
    if not next(iter(kinds)):e=contrast(e,setting['contrast'])
    parameters=ExtendedCircuit.from_dict(setting['circuit']);schedule=construct_schedule(e,gain,offset_ms=50+setting['window_ms'])
    return e,gain,valid,parameters,schedule


def child_evaluate(payload):
    import brian2 as br
    from decision.extended import build_extended_network,ExtendedCircuit
    from decision.inputs import RateSchedule
    from decision.readout import causal_rates,threshold_readout
    from decision.runner import _array_payload
    root=Path(payload['root']);job=payload['job'];plan=job['native_plan'];validate_plan(plan)
    if job['sensory_kind']!='prepared_evidence_capsule' or job['circuit_variant']!='extended_runtime_v2':raise ValueError('Explicit robust evidence/full extended Wang required')
    cfg=WangConfig(**payload['config']);task=f'{cfg.n_choices}class';capsule_spec=job['evidence_capsule']
    if plan['stage'] in ('robust_full_repeated','robust_subset_repeated') and cfg.seed!=plan['neural_seed']:raise ValueError('Confirmation seed differs from the actual native circuit')
    capsule=EvidenceCapsule(payload['source'],capsule_spec['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
    result=dict(schema='human_pilot_native_result_v1',status='starting',stage=plan['stage'],batches=[],planned_batches=len(plan['batches']),
        native_plan_sha256=plan['plan_sha256'],evidence_capsule_sha256=capsule_spec['manifest_sha256'],human_rows_used=False,
        full_neurons_per_replica=2000,snn_training=False,sensory_kind='prepared_evidence_capsule')
    write(root/'native_plan.json',plan);write(root/'result.json',result);times=[]
    try:
        build=Path(os.environ.get('WANG_BUILD_ROOT','/kaggle/temp/robust_connector'))/plan['stage']
        progress(root,'compiling',condition='robust sensory mappings; full 20x2000 Wang circuits')
        network=build_extended_network(cfg,backend='cuda_standalone',stimulus_rates_hz=RateSchedule(np.zeros((30000,20,cfg.n_choices))),build_directory=build)
        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if s not in ('-use_fast_math','--use_fast_math')]
        network.run();br.device.build(directory=str(build),run=False)
        for batch in plan['batches']:
            if payload['work_deadline']-time.monotonic()<(max(times)*1.2 if times else 60):raise TimeoutError('Insufficient remaining budget for a complete native batch')
            tick=time.monotonic();setting=batch['setting'];name=setting['evidence_case'];case=capsule.cases[name]
            e,gain,valid,parameters,schedule=batch_input(capsule,batch,cfg)
            progress(root,batch['phase'],condition=setting['id']+f"/batch{batch['index']}",pooling=case['representation'],gain_multiplier=setting['gain'],
                batches_done=batch['index'],batches_total=len(plan['batches']),remaining_work_seconds=max(0,payload['work_deadline']-time.monotonic()))
            br.device.run(run_args=network.run_args(RateSchedule(schedule),parameters),results_directory='current_results',with_output=False)
            raw=network.collect();counts=raw['pool_counts'];t=raw['time_ms']
            if counts.shape!=(20,cfg.n_choices,30000) or not np.allclose(t,np.arange(30000)*.1,atol=1e-8,rtol=0):raise ValueError('Bad full-circuit counts/clock')
            rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50)
            readouts={f'h{h:g}_{key}':v for h in THRESHOLDS for key,v in threshold_readout(rates,t,threshold_hz=h,stimulus_on_ms=50).items()}
            folder=root/'batches'/f"batch_{batch['index']:04d}";folder.mkdir(parents=True)
            np.savez_compressed(folder/'activity.npz',**_array_payload(raw),input_evidence=e,gain_hz=gain)
            np.savez_compressed(folder/'readout.npz',**readouts)
            if plan['stage'] in ('robust_full_repeated','robust_subset_repeated'):
                from .gated_readout import gated_readout
                readout_spec=job['decision_readout']
                if readout_spec['threshold_hz'] not in THRESHOLDS:raise ValueError('Unregistered fixed confirmation threshold')
                selected=gated_readout(rates,t,threshold_hz=readout_spec['threshold_hz'],window_ms=setting['window_ms'],gate_fraction=readout_spec['gate_fraction'])
                np.savez_compressed(folder/'selected_readout.npz',**selected)
            write(folder/'batch.json',dict(batch,valid_slots=valid,padded_slots=[i for i in range(20) if i not in valid],native_seed=cfg.seed,
                circuit_parameters=parameters.to_dict(),input_window_ms=[50,50+setting['window_ms']],model_sha256=case['mapping_sha256'],
                evidence_case=name,evidence_capsule_sha256=capsule_spec['manifest_sha256'],
                bin_boundaries_ms=(np.rint(np.linspace(50,50+setting['window_ms'],31)/.1)*.1).tolist(),raster_slot=0,
                artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in folder.iterdir() if p.is_file()}))
            for name in br.device.run_args_arrays:
                path=(build/'static_arrays'/name).resolve()
                if path.parent==(build/'static_arrays').resolve() and path.name.startswith('init_') and path.is_file():path.unlink()
            times.append(time.monotonic()-tick)
            result['batches'].append(dict(index=batch['index'],candidate=setting['id'],phase=batch['phase'],n=len(valid),wall_seconds=times[-1]))
            write(root/'result.json',result)
            progress(root,batch['phase'],condition=setting['id']+f"/batch{batch['index']} saved",batches_done=len(result['batches']),batches_total=len(plan['batches']),
                gain_multiplier=setting['gain'],remaining_work_seconds=max(0,payload['work_deadline']-time.monotonic()))
        result.update(status='complete',trial_count=sum(b['n'] for b in result['batches']))
    except Exception as exc:
        result.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=type(exc).__name__+': '+str(exc))
        (root/'worker_failure.txt').write_text(traceback.format_exc())
    finally:write(root/'result.json',result)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--payload',type=Path,required=True);a=p.parse_args()
    result=child_evaluate(read(a.payload));raise SystemExit(0 if result['status']=='complete' else 2)
