"""Independently verify physical devices, full native replay and measured timing.

This is an execution diagnostic, never a human-fit result or extra independent
neural repetition. A native-only speedup excludes setup/compilation costs.
"""
from __future__ import annotations
import argparse,json,math,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.research.dual_gpu import native_equal,validate_native_geometry
from decision.config import WangConfig
from decision.extended_validation import source_hashes
from decision.validation import compare_snapshots
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_kaggle_wang_results import Inventory


def require(value,message):
    if not value:raise ValueError(message)


def measured_timing(workers):
    require(len(workers)==2 and len({w['physical_pci'] for w in workers})==2,'Two distinct physical PCI devices required')
    for worker in workers:
        for phase in ('sequential','parallel'):
            t=worker['timings'][phase]
            require(all(math.isfinite(t[k]) for k in ('start','end','native_seconds'))
                and t['start']<t['end'] and math.isclose(t['end']-t['start'],t['native_seconds'],abs_tol=1e-8,rel_tol=1e-9),
                'Native timing interval differs from the actual measurement')
        require(worker['timings']['parallel']['start']>=worker['timings']['sequential']['end'],
            'Parallel work preceded its sequential baseline')
    first,second=workers
    require(second['timings']['sequential']['start']>=first['timings']['sequential']['end'],
        'The sequential baseline was not sequential')
    starts=[w['timings']['parallel']['start'] for w in workers];ends=[w['timings']['parallel']['end'] for w in workers]
    require(max(starts)<min(ends),'The two physical devices were not measured concurrently')
    sequential=sum(w['timings']['sequential']['native_seconds'] for w in workers)
    parallel=max(ends)-min(starts)
    return dict(sequential_native_seconds=sequential,parallel_native_seconds=parallel,
        measured_native_only_speedup=sequential/parallel,compilation_excluded_from_speedup=True)


def verify(inv,job,manifest):
    remote=inv.json('remote_job_manifest.json');report=inv.json('human_outputs/report.json')
    expected=dict(job);expected.pop('notebook_sha256',None)
    require(report['schema']=='full_wang_dual_gpu_probe_v1' and report['status']=='complete' and report['job']==expected,
        'Complete exact probe job required')
    for key in ('snn_training','human_fitting','model_parameters_fitted','cpu_fallback'):
        require(report[key] is False,'An execution probe cannot fit or simplify the model')
    for key,expected in [('kernel_slug',job['kernel_slug']),('version_number',1),('job',job['job']),
        ('run_id',manifest['run_id']),('account',job['account']),('bundle_sha256',job['bundle_sha256']),
        ('n_choices',3),('gpu_required',True),('vision_connected',False),('human_fitting',False),('snn_training',False)]:
        require(remote[key]==expected,'Remote identity/scope differs: '+key)
    require(remote['status']=='complete' and remote['worker_exit_code']==0,'Remote execution did not complete')
    require(sha(job['bundle_path'])==job['bundle_sha256'],'Immutable source ZIP changed')
    with zipfile.ZipFile(job['bundle_path']) as archive:source=json.loads(archive.read('source_manifest.json'))
    require(source==manifest['source_manifests']['probe']==remote['source_manifest'],'Prepared/published source differs')
    code='wang_code/'+job['bundle_sha256'][:16]+'/'
    require(inv.json(code+'source_manifest.json')==source,'Published source manifest changed')
    for name,digest in source['files'].items():require(sha(inv.get(code+name))==digest,'Published source bytes changed: '+name)
    for name in ('behavioral/research/dual_gpu.py','decision/validation.py','decision/config.py'):
        require(sha(ROOT/name)==source['files'][name],'Interpretation source differs: '+name)
    cpu=inv.json(code+'validation_evidence/tunable/report.json')
    require(cpu['passed'] and cpu['source_hashes']==source_hashes(),'Full-neuron CPU proof/source changed')
    require(set(report['cases'])=={'3','4'},'Both choice counts must be checked before adoption')
    cases={}
    for k in (3,4):
        prefix=f'human_outputs/K{k}/';case=report['cases'][str(k)];workers=[];arrays={};gates={}
        for gpu in (0,1):
            folder=prefix+f'gpu{gpu}/';worker=inv.json(folder+'report.json');compiled=inv.json(folder+'compiled.json')
            require(worker==case['workers'][gpu] and worker['status']=='complete' and worker['k']==k and worker['gpu']==gpu,
                'Per-device worker report differs')
            cfg=WangConfig(k,batch_size=20,duration_ms=3000,stim_on_ms=50,stim_off_ms=1050,seed=1729)
            require(worker['config']==cfg.to_dict()==compiled['config'] and worker['physical_pci']==compiled['physical_pci']
                and compiled['visible_devices']==str(gpu),'Actual physical device/full circuit identity differs')
            gate=inv.json(folder+'gate/report.json')
            require(gate['passed'] and gate['source_hashes']==cpu['source_hashes'] and gate['full_neurons_per_replica']==2000
                and gate['batch_size']==2 and gate['runtime_parameter_replacement'] is True,'Physical-device CUDA gate differs')
            require(worker['cpu_cuda_gate_sha256']==sha(inv.get(folder+'gate/report.json')),'Worker CUDA proof changed')
            gate_checks={}
            for name in ('default','mixed_ab','mixed_ba','excitation_only','membrane_only'):
                spec=cpu['cases'][str(k)]['files'][name+'.npz'];cpu_path=inv.get(code+'validation_evidence/tunable/'+spec['path'])
                require(sha(cpu_path)==spec['sha256'],'CPU fixture bytes changed')
                with np.load(cpu_path,allow_pickle=False) as data:left={n:data[n] for n in data.files}
                with np.load(inv.get(folder+'gate/'+name+'.npz'),allow_pickle=False) as data:right={n:data[n] for n in data.files}
                check=compare_snapshots(left,right);require(check['passed'] and gate['cases'][name]['passed'],'Actual CPU/CUDA replay differs')
                gate_checks[name]=check
            gates[str(gpu)]=gate_checks
            for phase in ('sequential','parallel'):
                timing=worker['timings'][phase];require(inv.json(folder+phase+'.json')==timing,'Independent timing file differs')
                path=inv.get(folder+phase+'.npz')
                require(sha(path)==timing['activity_sha256'] and path.stat().st_size==timing['activity_bytes'],'Native replay bytes changed')
                with np.load(path,allow_pickle=False) as data:raw={name:data[name].copy() for name in data.files}
                validate_native_geometry(raw,k);verify_rasters(raw,raw['pool_counts'],k);arrays[gpu,phase]=raw
            workers.append(worker)
        checks={str(gpu):native_equal(arrays[gpu,'sequential'],arrays[gpu,'parallel']) for gpu in (0,1)}
        checks['across_devices']=native_equal(arrays[0,'sequential'],arrays[1,'sequential'])
        require(checks==case['checks'] and all(c['passed'] for c in checks.values()),'Concurrent native spikes did not exactly replay')
        measured=measured_timing(workers)
        for key in ('sequential_native_seconds','parallel_native_seconds','measured_native_only_speedup'):
            require(math.isclose(measured[key],case[key],rel_tol=1e-9,abs_tol=1e-8),'Reported timing differs: '+key)
        cases[str(k)]=dict(status='verified',independent_cpu_cuda_checks=gates,exact_native_replay=checks,
            physical_pci=[w['physical_pci'] for w in workers],**measured)
    return dict(status='verified',cases=cases,probe_notebook_wall_seconds=remote['notebook_wall_seconds'],
        parallel_native_execution_faster=all(v['measured_native_only_speedup']>1 for v in cases.values()),
        actual_model_parameters_changed=False,new_human_fit_results=False,new_independent_image_repetitions=0,
        full_neurons_per_replica=2000,replicas_per_physical_gpu=20,
        adoption_requires_separate_runner_and_identity_alignment_checks=True)


def collect(jobs,state,output):
    jobs,state,output=map(Path,(jobs,state,output))
    if output.exists():raise FileExistsError('Keep independent verification attempts immutable')
    manifest=read(jobs);deployment=read(state)
    require(manifest['stage']=='research_wang_dual_gpu_probe' and len(manifest['jobs'])==1,'Exact single-probe manifest required')
    job=manifest['jobs'][0];saved=deployment['jobs'][job['job']]
    require(saved['status']=='COMPLETE' and saved['version_number']==1 and saved['ref']==job['kernel_slug'],'Completed exact version required')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent)
    require(inv.value['backup_complete'] and not inv.unavailable,'All published files must be backed up first')
    result=verify(inv,job,manifest)
    result.update(schema='full_wang_dual_gpu_verified_v1',jobs_manifest_sha256=sha(jobs),inventory_sha256=sha(inv.path),
        ref=job['kernel_slug'],version=1,goal_complete=False,independent_final_human_test=False)
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();value=collect(args.jobs,args.state,args.output);print(dict(status=value['status'],native_faster=value['parallel_native_execution_faster']))
