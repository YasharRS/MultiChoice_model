"""Exact-source local preflight, execution registration and official server audit."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.upload_private_wang_bundles import validate
from tools.kaggle_parallel_vision import (write_json,prepare_job,account_client,get_existing,
    notebook_fingerprint,normalize_kernel_ref)
BASE=ROOT.parent/'work/pooled_human_fit_20261104_v30'
REG=ROOT/'research/PROTECTED_KINETIC_SENSITIVITY_20261104_v30.json'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def preflight(jobs,output):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every input audit')
    manifest=read(jobs);reg=read(REG);work=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']
    prep=read(work/'preparation.json');checked=[]
    if prep['jobs_manifest']!=bind(jobs) or len(manifest['jobs'])!=2:raise ValueError('Exact two-task preparation required')
    for job in manifest['jobs']:
        bundle,spec=validate(job);k=job['n_choices']
        points=[p for p in reg['points'] if p['task']==f'{k}class']
        from decision.synaptic_precision import SynapticCircuit
        if (job['nominal_points']!=[SynapticCircuit(**p['changed']).to_dict() for p in points]
            or job['nominal_point_ids']!=[p['id'] for p in points] or job['snn_training'] or job['human_fitting']
            or job['human_data_uploaded'] or job['native_control_paths']!=80 or job['new_native_image_paths']!=0):
            raise ValueError('Only four registered nominal changes allowed')
        if job['decision_readout']!=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25 if k==3 else 0.):
            raise ValueError('Do not relax prospective operating-point acceptance')
        nb=Path(job['directory'])/'protected_kinetic.ipynb'
        if sha(nb)!=job['notebook_sha256']:raise ValueError('Prepared notebook changed')
        metadata,body,fingerprint=prepare_job(job)
        tree=ast.parse(read(nb)['cells'][1]['source']);literal=json.loads(ast.literal_eval(tree.body[0].value))
        if literal!={n:v for n,v in job.items() if n!='notebook_sha256'}:raise ValueError('Submitted job binding differs')
        with zipfile.ZipFile(bundle) as z:
            source=read(work/'source_portable/source_manifest.json')
            for n,d in source['files'].items():
                if n.endswith('.py') and sha(ROOT/n)!=d:raise ValueError('Immutable capsule source differs from reviewed code')
        env=dict(os.environ,PYTHONPATH=str(work/'source_portable'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        code="import pathlib;import behavioral.research.protected_kinetic_nominal as m;assert pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path(__import__('os').environ['PYTHONPATH']).resolve());print('FOREIGN_CWD_CHILD_IMPORT_PASS')"
        answer=subprocess.run([str(ROOT.parent/'work/vision_runtime/Scripts/python.exe'),'-c',code],cwd=ROOT.parent,
            env=env,capture_output=True,text=True,timeout=60)
        if answer.returncode or 'FOREIGN_CWD_CHILD_IMPORT_PASS' not in answer.stdout:
            raise RuntimeError('Actual child environment cannot import immutable worker: '+answer.stderr[-500:])
        checked.append(dict(ref=job['kernel_slug'],source_fingerprint=fingerprint,point_ids=job['nominal_point_ids'],
                            worker_child_import=True,source_and_input_hashes=True,raw_human_data=False))
    free=shutil.disk_usage(work).free
    if free<prep['storage']['required_bytes']:raise OSError('Preserve every output and save reserve before any upload')
    value=dict(status='verified_not_submitted',jobs_manifest=bind(jobs),checked=checked,preparation=bind(work/'preparation.json'),
               checked_at=datetime.now(timezone.utc).isoformat(),storage=prep['storage'],current_free_bytes=free,
               new_native_jobs=0,human_fit_accepted=False,goal_complete=False)
    write_json(output,value);return value


def register(jobs,output):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve immutable execution authority')
    manifest=read(jobs);work=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']
    proof=work/'input_preflight_01.json'
    if read(proof)['jobs_manifest']!=bind(jobs) or read(proof)['status']!='verified_not_submitted':raise ValueError('Independent input preflight required')
    journals=[]
    for job in manifest['jobs']:
        journal=work/'source_uploads'/(job['job']+'.json');value=read(journal)
        if value['status']!='ready_private_v1' or value['ref']!=job['bundle_input']['ref'] or value['bundle_sha256']!=job['bundle_sha256']:
            raise ValueError('Private own-account source must be ready at exactv1')
        journals.append(bind(journal))
    names=['decision/protected_kinetic_validation.py','behavioral/research/protected_kinetic_nominal.py',
           'tools/collect_protected_kinetic_nominal.py','tools/monitor_protected_kinetic_nominal.py',
           'tools/protected_kinetic_api.py','tools/backup_vision_outputs.py']
    value=dict(schema='registered_protected_kinetic_nominal_execution_v30',status='ready_for_single_exact_submission',
        recorded_at=datetime.now(timezone.utc).isoformat(),run_id=manifest['run_id'],jobs_manifest=bind(jobs),
        registration=bind(REG),preflight=bind(proof),source_upload_journals=journals,
        source_sha256={n:sha(ROOT/n) for n in names},native_control_paths=160,new_native_image_paths=0,
        input_weight_backup_root=str(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'),
        prior_GPU_costs=bind(BASE/'account_costs_after_log_gain_confirmation_01.json'),prior_local_costs=bind(BASE/'goal30_local_costs_04.json'),
        one_finite_controller=True,recurring_scheduler='paused',max_local_fitters=2,
        next_stage='Only independently nominal-qualified points may enter paired exact-protected-head source0ownTRAIN imagepilot; no observer rescue of failedchoices',
        raw_humans_uploaded=False,new_observer_fits=0,best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,value);return value


def verify_server(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve official exact-version audits')
    manifest,deployment=read(jobs),read(state);checked=[]
    if manifest['run_id']!=deployment['run_id']:raise ValueError('Exact run identity required')
    for job in manifest['jobs']:
        saved=deployment['jobs'][job['job']];_,_,fingerprint=prepare_job(job)
        if saved['version_number']!=1 or saved['ref']!=job['kernel_slug']:raise ValueError('Exact submittedref/v1 required')
        with account_client(job) as client:existing=get_existing(client,job)
        if existing is None:raise ValueError('Reconcile ambiguous submission; never duplicate')
        m=existing.metadata;actual=notebook_fingerprint(existing.blob.source)
        if (not m.is_private or not m.enable_gpu or m.machine_shape!='NvidiaTeslaT4' or m.current_version_number!=1
            or normalize_kernel_ref(m.ref,job['kernel_slug'])!=job['kernel_slug'] or actual!=fingerprint or saved['source_fingerprint']!=fingerprint):
            raise ValueError('Official source/version/privacy/GPU request differs')
        checked.append(dict(ref=job['kernel_slug'],version=1,is_private=True,enable_gpu=True,machine_shape=m.machine_shape,
                            source_fingerprint=actual,runtime_GPU_access_verified=False))
    value=dict(status='verified',checked_at=datetime.now(timezone.utc).isoformat(),jobs_manifest=bind(jobs),deployment=bind(state),jobs=checked,
               actual_CUDA_requires_worker_gates=True,actual_utilization_requires_fresh_worker_telemetry=True,human_fit_accepted=False,goal_complete=False)
    write_json(output,value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['preflight','register','verify-server'])
    p.add_argument('--jobs',type=Path,required=True);p.add_argument('--state',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=verify_server(a.jobs,a.state,a.output) if a.action=='verify-server' else (preflight if a.action=='preflight' else register)(a.jobs,a.output)
    print(json.dumps(dict(status=r['status'])))
