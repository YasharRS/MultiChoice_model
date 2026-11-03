"""Preflight, journaled private upload and exact-v1 audit for two on/off canaries."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import argparse
import hashlib
import json
import time
import zipfile
from tools.seal_nmda_charge_image_review import read,meta as bind
from tools.kaggle_parallel_vision import (write_json,account_client,get_existing,prepare_job,
    notebook_fingerprint,normalize_kernel_ref,state_lock)

ROOT=Path(__file__).resolve().parents[1]


def preflight(jobs,output):
    import numpy as np
    from behavioral.research.recurrence_nominal import nominal_programs
    from tools.recurrence_nominal_source import derive
    from tools.recurrence_canary_sources import collector,controller
    tick,cpu=time.monotonic(),time.process_time();jobs,output=Path(jobs),Path(output)
    if output.exists():raise FileExistsError('Preserve each independent source/input preflight')
    manifest=read(jobs)
    if len(manifest['jobs'])!=2 or {j['n_choices'] for j in manifest['jobs']}!={3,4}:
        raise ValueError('One registered canary per task required')
    if (ROOT/'behavioral/research/recurrence_nominal.py').read_bytes()!=derive(ROOT):raise ValueError('Worker derivation changed')
    if (ROOT/'tools/collect_recurrence_nominal.py').read_bytes()!=collector(ROOT):raise ValueError('Collector derivation changed')
    if (ROOT/'tools/monitor_recurrence_nominal.py').read_bytes()!=controller(ROOT):raise ValueError('Monitor derivation changed')
    checked=[]
    for job in manifest['jobs']:
        if (job.get('current_recurrence_ablation_v29') is not True or job['human_fitting']
                or job['human_data_uploaded'] or job['snn_training'] or job['native_control_paths']!=200
                or job['new_native_image_paths']!=0):raise ValueError('Wrong scientific scope')
        bundle=Path(job['bundle_path'])
        if bind(bundle)['sha256']!=job['bundle_sha256']:raise ValueError('Capsule bytes changed')
        with zipfile.ZipFile(bundle) as archive:
            source=json.loads(archive.read('source_manifest.json'))
            if any(source[n] for n in ('contains_human_data','human_outcomes_included','contains_vision_weights')):
                raise ValueError('Raw humans or vision weights must not be uploaded')
            if set(archive.namelist())!=set(source['files'])|{'source_manifest.json'}:raise ValueError('Unknown payload')
            for name,digest in source['files'].items():
                if hashlib.sha256(archive.read(name)).hexdigest()!=digest:raise ValueError('Source hash differs')
            reference=json.loads(archive.read('validation_evidence/recurrence/report.json'))
            independent=json.loads(archive.read('validation_evidence/recurrence/independent_review/review.json'))
            if (not reference['passed'] or not independent['passed'] or independent['status']!='verified_CPU_only'
                    or independent['producer']['sha256']!=job['CPU_reference_sha256']):raise ValueError('Independent CPU proof required')
            if job['recurrence_points']!=[reference['parameter_cases']['retained_default'][0],reference['parameter_cases']['off100'][0]]:
                raise ValueError('Binary on/off identity changed')
        programs=[];k=job['n_choices']
        for phase,gain,rates,items in nominal_programs(k,job['nominal_gains']):
            expected=np.zeros((20,k))
            for slot in range(20):
                preferred=slot%(k+1)-1
                if gain:
                    expected[slot,:]=40*gain
                    if preferred>=0:
                        for c in range(k):expected[slot,c]=40*gain*(1+.256 if c==preferred else 1-.256/(k-1))
                if items[slot]['slot']!=slot or items[slot]['preferred']!=preferred:raise ValueError('Slot/class order changed')
            np.testing.assert_allclose(rates,expected,rtol=0,atol=1e-12)
            np.testing.assert_allclose(rates.sum(axis=1),40*gain*k,rtol=0,atol=1e-9)
            if rates.shape!=(20,k) or rates.min()<0 or rates.max()*.1/1000>1:raise ValueError('Hz/Poisson domain failed')
            programs.append(dict(phase=phase,gain=gain,rate_sha256=hashlib.sha256(rates.tobytes()).hexdigest(),
                                 maximum_Hz=float(rates.max()),slots=20))
        notebook=read(Path(job['directory'])/'recurrence.ipynb');body=notebook['cells'][1]['source']
        compile(body,'private_recurrence_canary','exec')
        if "os.environ['PYTHONPATH']=str(code)" not in body:raise ValueError('Child immutable import path not exported')
        metadata=read(Path(job['directory'])/'kernel-metadata.json')
        if not metadata['is_private'] or not metadata['enable_gpu'] or metadata['dataset_sources']!=[job['bundle_input']['ref']]:
            raise ValueError('Private source/GPU metadata differs')
        checked.append(dict(job=job['job'],ref=job['kernel_slug'],programs=programs,
            full_neurons_per_replica=2000,replicas_per_device=20,independent_CPU_checks=32,
            clock_ms=.1,sensory_on_tick=500,sensory_off_tick=10500,simulation_ticks=30000,
            rates_identical_across_switch_arms=True,raw_humans_uploaded=False))
    result=dict(status='verified_not_submitted',jobs_manifest=bind(jobs),jobs=checked,
        native_control_paths_planned=400,new_human_fits=0,actual_GPU_access_verified=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        failed_untuned_control_not_recurrence_necessity=True,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


def upload(jobs,state,proof):
    from tools.upload_private_wang_bundles import upload as transfer
    jobs,state,proof=map(Path,(jobs,state,proof));manifest=read(jobs);pre=read(proof)
    if pre['status']!='verified_not_submitted' or pre['jobs_manifest']!=bind(jobs):raise ValueError('Independent preflight required')
    record=state.parent/'source_upload_controller.json'
    if record.exists():raise FileExistsError('Reconcile an existing upload; never duplicate')
    folder=state.parent/'private_sources';folder.mkdir()
    value=dict(status='running',jobs_manifest=bind(jobs),preflight=bind(proof),results=[])
    def one(job):
        journal=folder/(job['job']+'.json');transfer(job,journal);r=read(journal)
        return dict(ref=r['ref'],status=r['status'],journal=bind(journal))
    with state_lock(record):
        write_json(record,value)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for r in pool.map(one,manifest['jobs']):value['results'].append(r);write_json(record,value)
        value['status']='ready' if all(r['status']=='ready_private_v1' for r in value['results']) else 'needs_review'
        write_json(record,value)
    return value


def verify(jobs,state,output):
    jobs,state,output=map(Path,(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve official version audit')
    manifest,deployment=read(jobs),read(state);checked=[]
    for job in manifest['jobs']:
        saved=deployment['jobs'][job['job']];_,_,expected=prepare_job(job)
        if saved['version_number']!=1 or saved['ref']!=job['kernel_slug']:raise ValueError('Exact submitted v1 required')
        with account_client(job) as client:entry=get_existing(client,job)
        if entry is None:raise ValueError('Unknown submission; reconcile without duplicating')
        m=entry.metadata;actual=notebook_fingerprint(entry.blob.source)
        if (not m.is_private or not m.enable_gpu or m.machine_shape!='NvidiaTeslaT4' or m.current_version_number!=1
                or normalize_kernel_ref(m.ref,job['kernel_slug'])!=job['kernel_slug']
                or actual!=expected or saved['source_fingerprint']!=expected):raise ValueError('Official source/privacy/GPU request differs')
        checked.append(dict(ref=job['kernel_slug'],version=1,is_private=True,machine_shape=m.machine_shape,
            source_fingerprint=actual,runtime_GPU_access_verified=False))
    result=dict(status='verified',checked_at=datetime.now(timezone.utc).isoformat(),jobs_manifest=bind(jobs),
        deployment=bind(state),jobs=checked,actual_GPU_requires_worker_gates=True,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action',choices=('preflight','upload','verify'),required=True)
    for name in ('jobs','state','proof','output'):p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    if a.action=='preflight':r=preflight(a.jobs,a.output)
    elif a.action=='upload':r=upload(a.jobs,a.state,a.proof)
    else:r=verify(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'])))
