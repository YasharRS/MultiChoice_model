"""Verify actual intrinsic-parameter CUDA banks before local human calibration."""
from __future__ import annotations
import argparse,json,sys,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,THRESHOLDS,BASE_RUN
from behavioral.pilot.diagnostics import frozen_inputs
from behavioral.pilot.protocol import contrast
from behavioral.research.intrinsic_plan import make_search_plan
from decision.config import WangConfig
from decision.tunable import CircuitParameters
from decision.validation import compare_snapshots
from decision.readout import causal_rates,threshold_readout
from tools.collect_kaggle_wang_results import Inventory
from tools.collect_connected_wang_results import verify_rasters


def require(value,message):
    if not value:raise ValueError(message)


def verify(job,state,root,output):
    variant=job.get('circuit_variant','core_runtime_v1')
    if variant=='extended_runtime_v2':
        from behavioral.research.extended_plan import make_search_plan
        from decision.extended import ExtendedCircuit as CircuitParameters
        gate_cases=('default','mixed_ab','mixed_ba','excitation_only','membrane_only')
    elif variant=='core_runtime_v1':
        from behavioral.research.intrinsic_plan import make_search_plan
        from decision.tunable import CircuitParameters
        gate_cases=('default','mixed_ab','mixed_ba')
    else:raise ValueError('Unknown circuit variant')
    task=job['tasks'][0];k=job['n_choices'];prefix='human_outputs/';rows=[]
    summary=dict(task=task,ref=job['kernel_slug'],version=1,status='invalid',errors=[],verified_batches=0,native_trials=0)
    try:
        require(state.get('version_number')==1 and state.get('status')=='COMPLETE','Require completed exact version 1')
        inv=Inventory(root/'artifact_inventory'/(job['job']+'.json'),job,state,root)
        require(inv.value.get('backup_complete'),'All publication files must be backed up first')
        remote=inv.json('remote_job_manifest.json');report=inv.json(prefix+'report.json');expected=dict(job);expected.pop('notebook_sha256',None)
        require(remote['kernel_slug']==job['kernel_slug'] and remote['bundle_sha256']==job['bundle_sha256'] and report['job']==expected,'Exact source/job identity differs')
        require(all(report.get(key) is False for key in ('snn_training','human_fitting','human_data_uploaded','cpu_fallback')) and report['recurrent_fitting'] is True,'Wrong scientific scope')
        optimized=['w_plus','inhibition_scale','tau_nmda_ms','background_scale']
        if variant=='extended_runtime_v2':optimized+=['selective_recurrence_scale','excitatory_tau_ms']
        require(report['optimized_circuit_parameters']==optimized,'Executed search dimensions differ')
        cfg=WangConfig(k,batch_size=20,seed=1729,stim_on_ms=50,stim_off_ms=1050)
        require(report['config']==cfg.to_dict(),'Full circuit/integration configuration differs')
        require(sha(job['bundle_path'])==job['bundle_sha256'],'Immutable bundle changed')
        with zipfile.ZipFile(job['bundle_path']) as archive:
            source=json.loads(archive.read('source_manifest.json'));code='wang_code/'+job['bundle_sha256'][:16]+'/'
            require(remote['source_manifest']==source,'Source manifest differs')
            for name,digest in source['files'].items():require(sha(inv.get(code+name))==digest,'Published source differs: '+name)
            cpu=json.loads(archive.read('validation_evidence/tunable/report.json'))
        gate=inv.json(prefix+'gpu_validation/report.json')
        require(gate['passed'] and cpu['passed'] and gate['source_hashes']==cpu['source_hashes'] and gate['batch_size']==2 and gate['full_neurons_per_replica']==2000,'Parameterized CUDA gate/config/source differs')
        require(gate['runtime_parameter_replacement'] is True,'No compiled parameter replacement evidence')
        checks={}
        for name in gate_cases:
            spec=cpu['cases'][str(k)]['files'][name+'.npz']
            with np.load(inv.get(code+'validation_evidence/tunable/'+spec['path']),allow_pickle=False) as a:reference={key:a[key] for key in a.files}
            with np.load(inv.get(prefix+'gpu_validation/'+name+'.npz'),allow_pickle=False) as a:actual={key:a[key] for key in a.files}
            checks[name]=compare_snapshots(reference,actual)
            require(checks[name]['passed']==gate['cases'][name]['passed'] is True,'Independent CUDA state/conductance/spike parity failed')
        summary['independent_gpu_parity']=checks
        data,model,frozen=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task)
        require(frozen['regional_source']==job['regional_source'] and frozen['model_source']==job['model_source'] and frozen['checkpoint_sha256']==job['expected_checkpoint_sha256'][task],'Original frozen SNN/connector provenance differs')
        supplied=job['native_plan'];setting=supplied['batches'][0]['setting'];input_setting={key:value for key,value in setting.items() if key!='circuit'}
        plan=make_search_plan(data,task,supplied['candidates'],input_setting,supplied['sources_per_class'])
        require(plan==supplied==inv.json(prefix+'native_plan.json'),'Source-image/native-slot/candidate plan differs')
        result=inv.json(prefix+'result.json')
        require(report['result']==result and result['status']=='complete' and result['planned_batches']==len(result['batches'])==len(plan['batches']),'Neural coverage incomplete')
        key='regional_sum' if model.representation=='regional_sum' else 'global_sum';eligibility={};background={}
        for batch in plan['batches']:
            index=batch['index'];path=prefix+f'batches/batch_{index:04d}/';meta=inv.json(path+'batch.json')
            for field in ('index','items','setting','phase'):require(meta[field]==batch[field],'Saved batch plan differs: '+field)
            setting=batch['setting'];parameters=CircuitParameters.from_dict(setting['circuit']);gain=model.gain_hz(setting['gain']);e=np.zeros((20,30,k));valid=[]
            require(meta['circuit_parameters']==parameters.to_dict() and meta['native_seed']==1729 and meta['model_sha256']==job['model_source']['sha256'],'Executed circuit/model/native seed differs')
            control=all('control' in item for item in batch['items'] if item is not None)
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                valid.append(slot)
                if control:
                    # Independent closed-form reconstruction; no learned label
                    # mapping or shared worker control helper is consulted.
                    rates=np.zeros(k) if item['control']=='background' else np.full(k,40.)
                    if item['control']=='preferred':rates[:]=40*(1-.256/(k-1));rates[item['preferred']]=40*(1+.256)
                    e[slot]=rates/gain
                else:
                    sample=data['samples']['test_noisy'][item['index']]
                    require((sample['source_id'],sample['label'],sample['noise_level'])==(item['source_id'],item['label'],item['noise_level']),'Image/label/noise alignment differs')
                    e[slot]=model.transform(data['arrays'][key]['test_noisy'][item['index']:item['index']+1])[0]
            if not control:e=contrast(e,setting['contrast'])
            require(meta['valid_slots']==valid and meta['padded_slots']==[i for i in range(20) if i not in valid],'Native padding differs')
            boundaries=np.rint(np.linspace(50,50+setting['window_ms'],31)/.1)*.1
            require(np.allclose(meta['bin_boundaries_ms'],boundaries,atol=1e-8,rtol=0) and meta['input_window_ms']==[50,50+setting['window_ms']],'Physical input time window differs')
            require(e.max()*gain*.0001<=1,'Sensory probability exceeds native range')
            for name,spec in meta['artifacts'].items():inv.bound(path+name,spec)
            with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as a:
                counts=a['pool_counts'];t=a['time_ms']
                require(counts.shape==(20,k,30000) and counts.dtype.kind in 'ui' and np.all(counts<=240),'Full neuron pool counts invalid')
                require(np.allclose(t,np.arange(30000)*.1,atol=1e-8,rtol=0),'Native simulation clock differs')
                require(np.allclose(a['input_evidence'],e,rtol=1e-10,atol=1e-12) and np.isclose(float(a['gain_hz']),gain,rtol=1e-12),'Actual sensory evidence differs')
                verify_rasters(a,counts,k);rates=causal_rates(counts)
            means=np.average(e,axis=1,weights=np.diff(boundaries))*gain
            with np.load(inv.get(path+'readout.npz'),allow_pickle=False) as a:
                for h in THRESHOLDS:
                    r=threshold_readout(rates,t,threshold_hz=h,stimulus_on_ms=50)
                    for field,value in r.items():require(np.allclose(a[f'h{h:g}_{field}'],value,equal_nan=True,atol=1e-8,rtol=1e-10),'Neural readout differs from raw population spikes')
                    if batch['phase']=='background_control':background.setdefault(setting['id'],{})[str(h)]=int(np.count_nonzero(~r['timeout']))
                    for slot in valid:
                        item=batch['items'][slot]
                        number=lambda field:float(r[field][slot]) if np.isfinite(r[field][slot]) else None
                        rows.append(dict(task=task,candidate=setting['id'],setting=setting,threshold_hz=h,phase=batch['phase'],batch=index,slot=slot,**item,
                            choice=int(r['choice'][slot]),tie=bool(r['tie'][slot]),timeout=bool(r['timeout'][slot]),
                            L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000,gap_hz=number('confidence_rate_gap_hz'),input_mean_hz=means[slot].tolist()))
            summary['verified_batches']+=1;summary['native_trials']+=len(valid)
        require(summary['native_trials']==result['trial_count'],'Native sample coverage differs')
        eligibility={candidate:{h:n<=1 for h,n in values.items()} for candidate,values in background.items()}
        require(len(eligibility)==len(plan['candidates']) and all(len(v)==7 for v in eligibility.values()),'Incomplete background readout gate')
        destination=output/(task+'_endpoints.jsonl')
        with destination.open('x',encoding='utf-8') as stream:
            for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        summary.update(status='verified',threshold_eligibility=eligibility,background_crossings=background,
            endpoint_path=str(destination.resolve()),endpoint_sha256=sha(destination),inventory_sha256=sha(inv.path),
            source_bundle_sha256=job['bundle_sha256'],model_sha256=job['model_source']['sha256'],plan_sha256=plan['plan_sha256'])
    except (ValueError,KeyError,TypeError,OSError,IndexError) as exc:summary['errors']=[type(exc).__name__+': '+str(exc)]
    return summary


def collect(jobs,state,output):
    jobs,state,output=map(Path,(jobs,state,output))
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);manifest=read(jobs);deployment=read(state)
    require(manifest['run_id']==deployment['run_id'],'Deployment mismatch')
    cohort={j['cohort_sha256'] for j in manifest['jobs']};require(len(cohort)==1,'Different human cohorts')
    result=dict(schema='intrinsic_wang_verified_bank_v1',run_id=manifest['run_id'],cohort_sha256=next(iter(cohort)),
        jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),jobs=[])
    for job in manifest['jobs']:result['jobs'].append(verify(job,deployment['jobs'][job['job']],state.parent,output))
    result['status']='verified' if all(j['status']=='verified' for j in result['jobs']) else 'incomplete_or_invalid'
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('jobs','state','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],jobs=[{k:j.get(k) for k in ('task','status','native_trials','verified_batches','errors')} for j in r['jobs']])))
    raise SystemExit(0 if r['status']=='verified' else 1)
