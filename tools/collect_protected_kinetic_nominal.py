"""Independently replay all nominal-control artifacts and both physical CUDA gates."""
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
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.dual_gpu import native_equal
from decision.validation import compare_snapshots
from tools.audit_archived_operating_controls import bind,bound,expected_rates
from tools.review_archived_operating_controls import scalar_preference
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.kaggle_parallel_vision import write_json
from tools.review_synaptic_precision_readback import verify_receipt


def arrays(path):
    with np.load(path,allow_pickle=False) as a:return {n:a[n] for n in a.files}


def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve each independent native collection')
    tick,cpu=time.monotonic(),time.process_time();manifest=json.loads(jobs.read_text());deployment=json.loads(state.read_text())
    if manifest['run_id']!=deployment['run_id'] or len(manifest['jobs'])!=2:raise ValueError('Exact nominal run required')
    results=[]
    for job in manifest['jobs']:
        saved=deployment['jobs'][job['job']]
        if saved['version_number']!=1 or saved['ref']!=job['kernel_slug'] or saved['status']!='COMPLETE':
            raise ValueError('Exact terminal privatev1 execution required')
        inv=WindowsArtifactInventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent)
        if not inv.value['backup_complete'] or inv.unavailable:raise ValueError('Preserve every published output before review')
        with zipfile.ZipFile(job['bundle_path']) as z:
            source=json.loads(z.read('source_manifest.json'))
            if bind(job['bundle_path'])['sha256']!=job['bundle_sha256']:raise ValueError('Original sourceZIP changed')
        prefix='wang_code/'+job['bundle_sha256'][:16]+'/'
        if inv.json(prefix+'source_manifest.json')!=source:raise ValueError('Published source capsule differs')
        for name,digest in source['files'].items():
            if bind(inv.get(prefix+name))['sha256']!=digest:raise ValueError('Published physical source/fixture differs')
        report=inv.json('human_outputs/report.json');k=job['n_choices'];task='K'+str(k)
        if report['status']!='complete' or report['job']!={n:v for n,v in job.items() if n!='notebook_sha256'}:
            raise ValueError('Published job or completed physical stage differs')
        index=inv.json(prefix+'validation_evidence/protected_kinetics/index.json')
        original=inv.json(prefix+'validation_evidence/protected_kinetics/report.json')
        if (bind(inv.get(prefix+'validation_evidence/protected_kinetics/index.json'))['sha256']!=job['CPU_portable_index_sha256']
                or index['original_report']['sha256']!=job['CPU_reference_sha256']
                or bind(inv.get(prefix+'validation_evidence/protected_kinetics/report.json'))['sha256']!=job['CPU_reference_sha256']
                or index['source_hashes']!=original['source_hashes']):
            raise ValueError('Published original CPU report or portable index differs')
        taskref=index['tasks'][str(k)]
        original_cases={c['id']:c for c in original['cases'] if c['task']==f'{k}class'}
        if set(taskref['cases'])!=set(original_cases)|{'default'}:raise ValueError('Both exact newvalues inbothslotorders required')
        files={'fixture.npz':dict(path=taskref['fixture']['relative_path'])}
        for name,case in taskref['cases'].items():
            expected=original['tasks'][f'{k}class']['default'] if name=='default' else original_cases[name]['snapshot']
            if case['snapshot']['sha256']!=expected['sha256']:raise ValueError('Relocated CPU snapshot differs')
            files[name+'.npz']=dict(path=case['snapshot']['relative_path'])
        reference=dict(source_hashes=index['source_hashes'],parameter_cases={n:c['parameters'] for n,c in taskref['cases'].items()},cases={str(k):dict(files=files)})
        device_checks=[];replays={};workers=[];nominal=[]
        for gpu in (0,1):
            folder=f'human_outputs/{task}/gpu{gpu}/';worker=inv.json(folder+'report.json');compiled=inv.json(folder+'compiled.json');workers.append(worker)
            if (worker['status']!='complete' or worker['gpu']!=gpu or worker['k']!=k
                    or worker['config']!=compiled['config'] or compiled['visible_devices']!=str(gpu)
                    or worker['config']['n_e']!=1600 or worker['config']['n_i']!=400
                    or worker['config']['batch_size']!=20 or worker['config']['dt_ms']!=.1
                    or worker['config']['seed']!=1729):raise ValueError('Actual full2000-neuron device/config differs')
            gate=inv.json(folder+'gate/report.json')
            if (not gate['passed'] or gate['schema']!='protected_kinetic_full_neuron_gpu_v30'
                    or gate['CPU_reference_sha256']!=job['CPU_reference_sha256']
                    or gate['source_hashes']!=reference['source_hashes']
                    or set(gate['cases'])!=set(reference['parameter_cases'])):raise ValueError('Exact per-device CPU/CUDA gate required')
            parity={};transport={}
            fixture=arrays(inv.get(prefix+'validation_evidence/protected_kinetics/'+reference['cases'][str(k)]['files']['fixture.npz']['path']))
            for name in reference['parameter_cases']:
                spec=reference['cases'][str(k)]['files'][name+'.npz']
                left=arrays(inv.get(prefix+'validation_evidence/protected_kinetics/'+spec['path']))
                right=arrays(inv.get(folder+'gate/'+name+'.npz'))
                transport[name]=verify_receipt(inv,folder+'gate/'+name+'_arguments.json',reference['parameter_cases'][name],fixture['rates'])
                parity[name]=compare_snapshots(left,right)
                if not parity[name]['passed'] or not gate['cases'][name]['passed']:raise ValueError('Independent original-plus-new CUDA replay failed')
            device_checks.append(dict(gpu=gpu,physical_pci=worker['physical_pci'],CPU_CUDA=parity,actual_argument_readbacks=transport))
            native_rates=np.zeros((30000,20,k))
            for slot in range(20):
                native_rates[500:10500,slot,:]=40*(1.-.256/(k-1))
                native_rates[500:10500,slot,slot%k]=40*(1.+.256)
            for phase in ('sequential','parallel'):
                replays[gpu,phase]=arrays(inv.get(folder+phase+'.npz'))
                verify_receipt(inv,folder+phase+'_arguments.json',[reference['parameter_cases']['default'][0]]*20,native_rates)
            for phase in ('background_control','rotating_control'):
                p=folder+'nominal/'+phase+'/';meta=inv.json(p+'batch.json');raw=arrays(inv.get(p+'activity.npz'))
                if (meta['parameters']!=job['nominal_points'][gpu] or meta['phase']!=phase
                        or meta['decision_readout']!=job['decision_readout'] or meta['native_control_paths']!=20
                        or meta['new_image_paths']!=0 or meta['native_seed']!=1729):raise ValueError('Prospective nominal case differs')
                if bind(inv.get(p+'activity.npz'))['sha256']!=meta['activity_sha256'] or bind(inv.get(p+'readout.npz'))['sha256']!=meta['readout_sha256']:
                    raise ValueError('Nominal raw/readout hashes differ')
                wanted=expected_rates(meta['items'],k)[:,0,:]
                divisor=meta['parameters']['sensory_event_scale']*meta['parameters']['ampa_decay_ms']/2.
                physical=np.zeros((30000,20,k));physical[500:10500]=wanted/divisor
                verify_receipt(inv,p+'arguments.json',[meta['parameters']]*20,physical)
                counts,clock=raw['pool_counts'],raw['time_ms']
                if (counts.shape!=(20,k,30000) or counts.dtype.kind not in 'iu' or np.any(counts>240)
                        or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8)
                        or not np.allclose(raw['reference_rates_hz'],wanted,rtol=0,atol=1e-12)
                        or not np.allclose(raw['physical_rates_hz'],wanted/divisor,rtol=0,atol=1e-12)):
                    raise ValueError('Nominal physical input/clock/geometry differs')
                sums=np.pad(np.cumsum(counts,axis=-1,dtype=np.int64),((0,0),(0,0),(1,0)))
                right=np.arange(1,30001);left=np.maximum(0,right-500)
                rates=(sums[...,right]-sums[...,left]).astype(np.float64)/12.
                decoded=apply_policy(rates,clock,job['decision_readout'],window_ms=1000.)
                saved_readout=arrays(inv.get(p+'readout.npz'))
                if set(decoded)!=set(saved_readout) or any(not np.allclose(v,saved_readout[n],rtol=0,atol=1e-12,equal_nan=True) for n,v in decoded.items()):
                    raise ValueError('Independent causal readout replay differs')
                measured=dict(phase=phase,parameters=meta['parameters'],raw=bind(inv.get(p+'activity.npz')))
                if phase=='background_control':
                    measured['background_crossings']=sum(not bool(v) for v in decoded['timeout'])
                    if measured['background_crossings']!=meta['background_crossings']:raise ValueError('Background scalar check differs')
                else:
                    measured['preferred_control']=scalar_preference(meta['items'],decoded['choice'],k)
                    if any(v!=meta['preferred_response'][n] for n,v in measured['preferred_control'].items()):raise ValueError('Scalar preferred response check differs')
                nominal.append(measured)
        if len({v['physical_pci'] for v in device_checks})!=2:raise ValueError('Both workers used the same physical device')
        anchor=arrays(inv.get(prefix+job['nominal_anchor']['relative_path']));replay_checks={}
        replay_checks['original_default']=native_equal(anchor,replays[0,'sequential'])
        replay_checks['across_devices']=native_equal(replays[0,'sequential'],replays[1,'sequential'])
        for gpu in (0,1):replay_checks['serial_parallel_'+str(gpu)]=native_equal(replays[gpu,'sequential'],replays[gpu,'parallel'])
        if not all(v['passed'] for v in replay_checks.values()):raise ValueError('Default/serial/concurrent actual spikes differ')
        overlap=min(v['timings']['parallel']['end'] for v in workers)-max(v['timings']['parallel']['start'] for v in workers)
        if overlap<=0:raise ValueError('No actual physical-device computation overlap')
        cases=[]
        for params in job['nominal_points']:
            bg=next(v for v in nominal if v['parameters']==params and v['phase']=='background_control')
            pref=next(v for v in nominal if v['parameters']==params and v['phase']=='rotating_control')
            cases.append(dict(parameters=params,background_crossings=bg['background_crossings'],preferred_control=pref['preferred_control'],
                nominal_control_eligible=bg['background_crossings']<=1 and pref['preferred_control']['eligible'],
                native_control_paths=40,new_image_paths=0,raw=[bg['raw'],pref['raw']]))
        results.append(dict(task=f'{k}class',ref=job['kernel_slug'],version=1,status='verified',
            physical_devices=device_checks,physical_overlap_seconds=overlap,replay_checks=replay_checks,cases=cases,
            published_files=len(inv.files),inventory=bind(inv.path)))
    result=dict(schema='independently_verified_full_Wang_protected_kinetic_nominal_bank_v30',status='verified',
        jobs_manifest=bind(jobs),terminal_state=bind(state),jobs=results,new_native_control_paths=160,
        new_native_image_paths=0,new_human_fits=0,old_anchor_replays_not_new_data=True,
        no_best_promotion=True,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();result=collect(args.jobs,args.state,args.output)
    print(json.dumps(dict(status=result['status'],nominal_control_paths=result['new_native_control_paths'],eligible=sum(c['nominal_control_eligible'] for j in result['jobs'] for c in j['cases']))))
