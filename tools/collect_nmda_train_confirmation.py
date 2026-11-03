"""Independent full-physics, input, raw-spike and selected-readout image review."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
from pathlib import Path
import json
import sys
import time
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from bridge.nmda_charge_capsule import batch_input
from behavioral.research.nmda_train_confirmation_plan import load_capsule,reconstruct_plan,DATA_PHASE
from behavioral.research.nmda_train_confirmation_validation import verify_parallel,verify_old_anchor,validate_rows
from behavioral.research.case_locked_readout import apply_policy,row_metadata
from behavioral.research.control_eligibility import preferred_response
from decision.readout import causal_rates,threshold_readout
from decision.config import WangConfig
from tools.collect_connected_wang_results import verify_rasters
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.kaggle_parallel_vision import write_json
from tools.nmda_train_confirmation_api import bind,read,sha,DESIGN


def require(value,message):
    if not value:raise ValueError(message)


def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent image review')
    cpu,tick=time.process_time(),time.monotonic();manifest=read(jobs);deployment=read(state);design=read(DESIGN)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==3,'Three registered complementary shards required')
    output.mkdir(parents=True);results=[];entries=[]
    for job in manifest['jobs']:
        saved=deployment['jobs'][job['job']];task=job['tasks'][0];k=job['n_choices']
        require(saved['status']=='COMPLETE' and saved['version_number']==1 and saved['ref']==job['kernel_slug'],'Exact complete privatev1 required')
        require(job['nmda_confirmation_design']==design['jobs'][job['job']],'Prospective source/arm ownership differs')
        inv=WindowsArtifactInventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent)
        require(inv.value['backup_complete'] and not inv.unavailable,'Back up every published artifact first')
        require(sha(job['bundle_path'])==job['bundle_sha256'],'Canonical source capsule changed')
        with zipfile.ZipFile(job['bundle_path']) as source:
            code='wang_code/'+job['bundle_sha256'][:16]+'/'
            sm=json.loads(source.read('source_manifest.json'))
            require(inv.json(code+'source_manifest.json')==sm,'Published source manifest differs')
            for name,digest in sm['files'].items():
                if name.startswith('wheelhouse/'):
                    with source.open(name) as stream:
                        import hashlib
                        require(hashlib.file_digest(stream,'sha256').hexdigest()==digest,'Original dependency wheel changed')
                else:require(sha(inv.get(code+name))==digest,'Published code/feature/fixture changed: '+name)
        report=inv.json('human_outputs/report.json')
        require(report['status']=='complete' and report['job']=={n:v for n,v in job.items() if n!='notebook_sha256'},'Published completed job differs')
        cfg=WangConfig(k,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        require(report['config']==cfg.to_dict(),'Actual full2000-neuron configuration differs')
        caproot=Path(job['evidence_origin_manifest']).parent
        for prefix in ('evidence_inputs/','human_evidence/','coupling_evidence/'):
            for name,digest in sm['files'].items():
                if name.startswith(prefix):require(sha(caproot.parent/name)==digest,'Local frozen cache differs')
        capsule=load_capsule(caproot,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        plan=reconstruct_plan(job,capsule)
        require(plan==inv.json('human_outputs/native_plan.json'),'Executed native plan differs')
        reference=inv.json(code+job['nmda_CPU_reference']['relative_directory']+'/report.json')
        require(reference['passed'] and sha(inv.get(code+job['nmda_CPU_reference']['relative_directory']+'/report.json'))==job['nmda_CPU_reference']['manifest_sha256'],'Original full CPU NMDA proof changed')
        parallel=verify_parallel(inv,job,plan,cfg,reference,code)
        old_anchor=verify_old_anchor(inv,job,code)
        for gpu in (0,1):
            worker=inv.json(f'human_outputs/parallel_workers/gpu{gpu}/result.json')
            gate=inv.json('human_outputs/'+worker['gate_path']+'/report.json')
            require(gate['schema']=='nmda_area_control_full_neuron_gpu_v29'
                and gate['parameter_cases']==reference['parameter_cases']
                and gate['CPU_reference_sha256']==job['nmda_CPU_reference']['manifest_sha256'],
                'All eight original/new physical CPU/CUDA cases required per device')
        rows=[];controls={c['id']:{} for c in plan['candidates']}
        for batch in plan['batches']:
            path=f"human_outputs/batches/batch_{batch['index']:04d}/"
            meta=inv.json(path+'batch.json')
            require(all(meta[n]==batch[n] for n in ('index','items','setting','phase')),'Saved image/slot/parameter plan differs')
            e,gain,slots,physical,schedule,audit=batch_input(capsule,batch,cfg)
            require(meta['circuit_parameters']==physical.to_dict() and meta['valid_slots']==slots
                and meta['native_seed']==cfg.seed and meta['decision_readout_policy']==job['decision_readout'],
                'Actual parameters/slots/seed/readout differ')
            require(inv.json(path+'human_bridge.json')==audit,'Frozen input/training provenance differs')
            require(meta['model_sha256']==capsule.cases[batch['setting']['evidence_case']]['mapping_sha256'],'Actual selected output head changed')
            for name,spec in meta['artifacts'].items():inv.bound(path+name,spec)
            with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as saved_raw:
                raw={n:saved_raw[n] for n in saved_raw.files}
                counts,clock=raw['pool_counts'],raw['time_ms']
                require(counts.shape==(20,k,30000) and counts.dtype.kind in 'ui'
                    and np.all(counts<=240) and np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8),'Physical counts/clock differs')
                verify_rasters(raw,counts,k)
                require(np.array_equal(raw['input_evidence'],e) and float(raw['gain_hz'])==gain,'Actual frozen sensory evidence/rates differ')
                rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)
            decoded=apply_policy(rates,clock,job['decision_readout'],window_ms=1000.)
            with np.load(inv.get(path+'selected_readout.npz'),allow_pickle=False) as a:
                require(set(a.files)==set(decoded) and all(np.allclose(a[n],v,rtol=1e-10,atol=1e-8,equal_nan=True) for n,v in decoded.items()),'Locked causal/dwell/gate readout differs')
            with np.load(inv.get(path+'readout.npz'),allow_pickle=False) as a:
                from behavioral.pilot.common import THRESHOLDS
                for threshold in THRESHOLDS:
                    r=threshold_readout(rates,clock,threshold_hz=threshold,stimulus_on_ms=50)
                    require(all(np.allclose(a[f'h{threshold:g}_{n}'],v,rtol=1e-10,atol=1e-8,equal_nan=True) for n,v in r.items()),'Diagnostic threshold replay differs')
            if batch['setting']['id'] in controls:
                control=controls[batch['setting']['id']]
                if batch['phase']=='background_control':control['background_crossings']=int(np.count_nonzero(~decoded['timeout']))
                if batch['phase']=='rotating_control':control['preferred']=preferred_response(batch['items'],decoded['choice'],k)
            for slot in slots:
                item=batch['items'][slot];number=lambda n:float(decoded[n][slot]) if np.isfinite(decoded[n][slot]) else None
                rows.append(dict(task=task,candidate=batch['setting']['id'],setting=batch['setting'],threshold_hz=job['decision_readout']['threshold_hz'],
                    phase=batch['phase'],batch=batch['index'],slot=slot,**item,choice=int(decoded['choice'][slot]),tie=bool(decoded['tie'][slot]),timeout=bool(decoded['timeout'][slot]),
                    L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000.,gap_hz=number('confidence_rate_gap_hz'),
                    input_mean_hz=(e[slot].mean(axis=0)*gain).tolist(),native_seed=cfg.seed,readout_gate_fraction=job['decision_readout']['gate_fraction'],**row_metadata(job['decision_readout']),
                    physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=batch['index'],slot=slot,seed=cfg.seed)))
        paths=validate_rows(rows,plan,job['decision_readout'])
        for candidate in plan['candidates']:
            point=str(int(candidate['circuit']['tau_nmda_ms']))
            chosen=[r for r in rows if r['phase']==DATA_PHASE and r['candidate']==candidate['id']]
            require(len(chosen)==3*len(plan['coverage']['image_indices']),'Incomplete candidate shard')
            path=output/(job['job']+'_'+point+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for row in chosen:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            control=controls[candidate['id']]
            eligible=control['background_crossings']<=1 and control['preferred']['eligible']
            results.append(dict(task=task,context='source_0',job=job['job'],candidate=candidate,point=point,
                endpoint_path=str(path),endpoint_sha256=sha(path),native_paths=len(chosen),
                image_indices=plan['coverage']['image_indices'],native_repeats_per_image=3,
                readout_eligible=eligible,background_crossings=control['background_crossings'],
                preferred_control=control['preferred'],human_supervised_connector=True,
                Wang_parameters_changed=point=='75',connector_weights_changed=False,
                full_presented_stimulus_coverage=False,full_ownTRAIN_confirmation_union_pending=True,
                final_R10_confirmation=False))
        entries.append(dict(job=job['job'],status='verified',inventory=bind(inv.path),parallel=parallel,
                            old_anchor=old_anchor,published_files=len(inv.files)))
    expected=sum(j['native_plan']['coverage']['native_data_paths'] for j in manifest['jobs'])
    require(sum(c['native_paths'] for c in results)==expected,'Incomplete actual paired image coverage')
    result=dict(schema='verified_NMDA_full_TRAIN_complement_paired_R3_v29',status='verified',jobs_manifest=bind(jobs),terminal_state=bind(state),design=bind(DESIGN),jobs=entries,candidates=results,
        native_data_paths=expected,new_human_fits=0,no_best_promotion=True,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'comparison.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();result=collect(args.jobs,args.state,args.output)
    print(json.dumps(dict(status=result['status'],native_data_paths=result['native_data_paths'])))
