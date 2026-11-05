"""Offline complete source/input proof and finite private execution contract.

Use numerical Python for preflight/register; Python313 for verify-server. API
submission/upload remain separate existing isolated-auth tools.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,shutil,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.protected_kinetic_api import read,bind,sha,verify_server
from tools.kaggle_parallel_vision import write_json,prepare_job


def preflight(jobs,output):
    import numpy as np
    from tools.upload_private_wang_bundles import validate
    from tools.goal32_native_api import embedded_job
    from tools.class_shared_coupling_source import verify
    from behavioral.research.class_shared_coupling_plan import load_capsule,reconstruct_plan,PARENT_PHASE,DATA_PHASE
    from behavioral.research.class_shared_coupling_input import batch_input,compare_fixed_parent
    from behavioral.research.class_shared_coupling_objective import registration_inputs
    from decision.config import WangConfig
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent preparation proofs')
    manifest=read(jobs);work=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id'];prep=read(work/'preparation.json')
    design=read(manifest['native_measurement_design']['path']);req=read(design['Ax_requests']['path'])
    if (prep['jobs_manifest']!=bind(jobs) or prep['native_design']!=manifest['native_measurement_design']
            or len(manifest['jobs'])!=6 or len({j['account'] for j in manifest['jobs']})!=6):
        raise ValueError('One exact six-account immutable preparation required')
    verify(ROOT);checked=[]
    for job in manifest['jobs']:
        task=job['tasks'][0];reg=registration_inputs(design['bindings']['objective_registration']['path'],task)
        if job['class_shared_coupling_design']!=design['jobs'][job['job']]:raise ValueError('Point ownership differs')
        requests=[r for r in req['tasks'][task]['candidates'] if r['trial_index']==job['Ax_trial_index']]
        if len(requests)!=1 or requests[0]['parameter_key']!=job['class_shared_coupling_design']['parameter_key']:
            raise ValueError('Job is not its existing pending Ax request')
        bundle,_=validate(job);nb=Path(job['directory'])/'native_images.ipynb'
        if embedded_job(nb)!={n:v for n,v in job.items() if n!='notebook_sha256'}:raise ValueError('Job literal differs')
        meta,_,fingerprint=prepare_job(job)
        if meta['enable_gpu'] is not True or meta['is_private'] is not True or meta['machine_shape']!='NvidiaTeslaT4':
            raise ValueError('Exact private T4 request required')
        source=work/'source_portable'/job['job']
        with zipfile.ZipFile(bundle) as z:sm=json.loads(z.read('source_manifest.json'))
        if any(n.startswith('wheelhouse/') for n in sm['files']):raise ValueError('Unused source wheels were unexpectedly repackaged')
        for n,digest in sm['files'].items():
            if sha(source/n)!=digest:raise ValueError('Cold source member changed')
        for n,digest in reg['source_sha256'].items():
            if sm['files'].get(n)!=digest or sha(ROOT/n)!=digest:raise ValueError('Scientific source differs: '+n)
        env=dict(os.environ,PYTHONPATH=str(source),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        command="from pathlib import Path;import os;import behavioral.research.class_shared_coupling_gpu as w;import behavioral.research.class_shared_coupling_validation as v;p=Path(os.environ['PYTHONPATH']).resolve();assert Path(w.__file__).resolve().is_relative_to(p);assert Path(v.__file__).resolve().is_relative_to(p);print('SHARED_COUPLING_COLD_IMPORT_PASS')"
        child=subprocess.run([str(ROOT.parent/'work/vision_runtime/Scripts/python.exe'),'-c',command],cwd=ROOT.parent,
            env=env,capture_output=True,text=True,timeout=90)
        log=work/('cold_source_'+job['job']+'.log');log.write_text(child.stdout+child.stderr,encoding='utf-8')
        if child.returncode or 'SHARED_COUPLING_COLD_IMPORT_PASS' not in child.stdout:raise RuntimeError('Foreign-CWD cold import failed')
        caps=job['evidence_capsule'];cap=load_capsule(source/caps['relative_directory'],caps['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        plan=reconstruct_plan(job,cap);cfg=WangConfig(int(task[0]),batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        n=0;maximum=0.;parent_input=False;old_input=False
        for b in plan['batches']:
            e,gain,slots,physical,schedule,audit=batch_input(cap,b,cfg)
            if (physical.to_dict()!=b['setting']['circuit'] or e.shape!=(20,30,int(task[0]))
                    or schedule.shape!=(30000,20,int(task[0])) or not np.isfinite(schedule).all()
                    or np.any(schedule<0) or float(schedule.max())*.0001>1):raise ValueError('Full clock/physical/Hz input invalid')
            maximum=max(maximum,float(schedule.max()))
            if b['phase']==DATA_PHASE:n+=len(slots)
            if b['index']==2 or b['phase']==PARENT_PHASE:
                spec=job['baseline_anchor'] if b['index']==2 else job['parent_anchor']
                path=source/spec['relative_path']
                if sha(path)!=spec['sha256']:raise ValueError('Exact actual input fixture changed')
                with np.load(path,allow_pickle=False) as z:
                    if not np.array_equal(z['input_evidence'],e) or float(z['gain_hz'])!=gain:
                        raise ValueError('Technical anchor input differs from its actual native source')
                if b['index']==2:old_input=True
                else:parent_input=True
        if n!=180*int(task[0]) or not old_input or not parent_input:raise ValueError('Incomplete full image/anchor input coverage')
        checked.append(dict(ref=job['kernel_slug'],parameter_key=plan['point']['parameter_key'],source_fingerprint=fingerprint,
            noisy_images=n,maximum_rate_hz=maximum,cold_import=True,original_and_parent_inputs_exact=True,
            raw_human_upload=False,full_CUDA_gate_still_required=True))
    required=prep['storage']['all_future_outputs_forecast_bytes']+prep['storage']['save_reserve_bytes']
    free=shutil.disk_usage(work).free
    if free<required:raise OSError('All published outputs and save reserve must fit after preparation')
    r=dict(schema='independent_shared_coupling_six_native_preflight_v33',status='verified_not_submitted',jobs_manifest=bind(jobs),
        native_design=manifest['native_measurement_design'],requests=design['Ax_requests'],checked=checked,
        free_bytes=free,required_future_output_and_reserve_bytes=required,source_bundles_complete_without_unused_wheels=True,
        raw_human_upload=False,new_native_jobs=0,actual_CUDA_requires_runtime_gates=True,human_fit_accepted=False,goal_complete=False)
    write_json(output,r);return r


def register(jobs,output,quota,prior_costs,reference_caches):
    from tools.class_shared_coupling_controller_source import verify
    from behavioral.research.class_shared_coupling_objective import registration_inputs
    output=Path(output);jobs=Path(jobs).resolve();manifest=read(jobs)
    if output.exists():raise FileExistsError('Preserve each finite execution registration')
    work=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id'];prep=read(work/'preparation.json');proof=read(work/'independent_preflight_01.json')
    design=read(manifest['native_measurement_design']['path']);analysis=design['bindings']['objective_registration'];reg=read(analysis['path'])
    if proof['status']!='verified_not_submitted' or proof['jobs_manifest']!=bind(jobs):raise ValueError('Independent source/input proof required')
    verify(ROOT);q=read(quota);journals=[]
    for job in manifest['jobs']:
        registration_inputs(analysis['path'],job['tasks'][0]);value=q[job['account']]
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(value['checked_at'])).total_seconds()
        if value['status']!='available' or not 0<=age<600 or value['remaining_hours']<=0 or value['profile']!=job['profile']:
            raise ValueError('Fresh exact-account quota required')
        path=work/'source_uploads'/(job['job']+'.json');journal=read(path)
        if (journal['status']!='ready_private_v1' or journal['ref']!=job['bundle_input']['ref']
                or journal['version']!=1 or journal['bundle_sha256']!=job['bundle_sha256']):raise ValueError('Exact private own-account source v1 required')
        journals.append(bind(path))
    for task,cache in reference_caches.items():
        c=read(cache)
        if c['identity']['registration']!=reg['prior_Ax_objective']:raise ValueError('Matching unchanged prior observer cache required')
    names=set(reg['source_sha256'])|{'tools/monitor_class_shared_coupling.py','tools/class_shared_coupling_controller_source.py',
        'tools/class_shared_coupling_native_api.py','tools/kaggle_parallel_vision.py','tools/backup_vision_outputs.py',
        'tools/backup_vision_outputs_zip.py','tools/backup_zip_transport.py'}
    r=dict(schema='registered_goal33_class_shared_native_execution_v33',status='ready_for_single_exact_submission',
        jobs_manifest=bind(jobs),native_design=manifest['native_measurement_design'],state_path=str(work/'deployment.json'),
        input_preflight=bind(work/'independent_preflight_01.json'),private_source_journals=journals,quota=bind(quota),
        source_sha256={n:sha(ROOT/n) for n in sorted(names)},analysis_registration=analysis,reference_bank=reg['reference_bank'],
        reference_observer_caches={t:bind(p) for t,p in reference_caches.items()},prior_costs=bind(prior_costs),
        API_interpreter=r'C:\Users\YRS\AppData\Local\Programs\Python\Python313\python.exe',
        input_weight_backup_root=prep['input_weight_backup_root'],artifact_backup_script='tools/backup_vision_outputs_zip.py',
        child_idle_watchdogs_seconds=dict(status=180,backup=900,collection=1200,scoring=1500,quota=120),
        recurring_monitor=False,old_recurring_monitor_remains_PAUSED=True,raw_human_upload=False,
        human_fit_accepted=False,goal_complete=False)
    write_json(output,r);return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('preflight','register','verify-server'))
    p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--state',type=Path)
    p.add_argument('--quota',type=Path);p.add_argument('--prior-costs',type=Path);p.add_argument('--reference-cache-3',type=Path);p.add_argument('--reference-cache-4',type=Path)
    a=p.parse_args()
    if a.action=='preflight':r=preflight(a.jobs,a.output)
    elif a.action=='verify-server':r=verify_server(a.jobs,a.state,a.output)
    else:r=register(a.jobs,a.output,a.quota,a.prior_costs,{'3class':a.reference_cache_3,'4class':a.reference_cache_4})
    print(json.dumps(dict(status=r['status'])))
