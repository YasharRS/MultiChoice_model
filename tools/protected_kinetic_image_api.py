"""Preflight and seal a single qualified exact-head native image measurement."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,base64,json,lzma,os,shutil,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.protected_kinetic_api import read,bind,sha,verify_server
from tools.kaggle_parallel_vision import prepare_job,write_json
from tools.upload_private_wang_bundles import validate

DESIGN=ROOT/'research/PROTECTED_KINETIC_IMAGE_DESIGN_20261104_v30.json'


def preflight(jobs,output):
    import numpy as np
    from behavioral.research.protected_kinetic_image_plan import load_capsule,reconstruct_plan
    from bridge.synaptic_image_capsule import batch_input
    from decision.config import WangConfig
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each independent input review')
    manifest=read(jobs);design=read(DESIGN);work=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id'];prep=read(work/'preparation.json')
    if len(manifest['jobs'])!=1 or prep['jobs_manifest']!=bind(jobs):raise ValueError('Exact single qualified image preparation required')
    job=manifest['jobs'][0];bundle,_=validate(job)
    if job['protected_kinetic_image_design']!=design['jobs'][job['job']]:raise ValueError('Prospective image ownership changed')
    nb=read(Path(job['directory'])/'native_images.ipynb');tree=ast.parse(nb['cells'][1]['source'])
    assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='JOB' for t in n.targets))
    encoded=ast.literal_eval(assignment.value.args[0].args[0].args[0]);literal=json.loads(lzma.decompress(base64.b64decode(encoded)))
    if literal!={n:v for n,v in job.items() if n!='notebook_sha256'}:raise ValueError('Embedded native job changed')
    _,_,fingerprint=prepare_job(job)
    source=Path(prep['portable_source']);capspec=job['evidence_capsule'];origin=source/capspec['relative_directory']
    cap=load_capsule(origin,capspec['manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
    plan=reconstruct_plan(job,cap);cfg=WangConfig(3,batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
    proof=[]
    from copy import deepcopy
    for b in plan['batches']:
        e,g,slots,p,s,a=batch_input(cap,b,cfg)
        neutral=deepcopy(b);neutral['setting']['circuit']['tau_nmda_ms']=100.
        old=batch_input(cap,neutral,cfg)
        if not np.array_equal(e,old[0]) or g!=old[1] or slots!=old[2] or not np.array_equal(s,old[4]):
            raise ValueError('Intrinsic time constant changed the frozen sensory program')
        if e.max()*g*.1/1000>1 or np.any(s<0) or not np.isfinite(s).all():raise ValueError('Invalid native Hz domain')
        if b['index']==2:
            with np.load(source/job['baseline_anchor']['relative_path'],allow_pickle=False) as z:
                if not np.array_equal(z['input_evidence'],e) or float(z['gain_hz'])!=g:raise ValueError('Actual old raw input anchor differs')
        proof.append(dict(batch=b['index'],frozen_sensory_program_unchanged=True,head_sha256=a['spec']['mapping_sha256'],slots=slots))
    env=dict(os.environ,PYTHONPATH=str(source),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    command="from pathlib import Path;import os;import behavioral.research.protected_kinetic_image_gpu as m;import behavioral.research.protected_kinetic_image_validation as v;root=Path(os.environ['PYTHONPATH']).resolve();assert Path(m.__file__).resolve().is_relative_to(root);assert Path(v.__file__).resolve().is_relative_to(root);print('EXACT_HEAD_IMAGE_CHILD_IMPORT_PASS')"
    answer=subprocess.run([str(ROOT.parent/'work/vision_runtime/Scripts/python.exe'),'-c',command],cwd=ROOT.parent,env=env,capture_output=True,text=True,timeout=90)
    (work/'cold_child_import.log').write_text(answer.stdout+answer.stderr,encoding='utf-8')
    if answer.returncode or 'EXACT_HEAD_IMAGE_CHILD_IMPORT_PASS' not in answer.stdout:raise RuntimeError('Cold native child import failed')
    with zipfile.ZipFile(bundle) as z:
        source_manifest=json.loads(z.read('source_manifest.json'))
        for n,d in source_manifest['files'].items():
            if n.endswith('.py') and sha(ROOT/n)!=d:raise ValueError('Packaged source differs from reviewed source')
    if shutil.disk_usage(work).free<prep['storage_required_bytes']:raise OSError('Full output/save reserve no longer fits')
    result=dict(schema='independent_exact_head_kinetic_image_input_preflight_v30',status='verified_not_submitted',jobs_manifest=bind(jobs),registration=bind(DESIGN),
        checked_at=datetime.now(timezone.utc).isoformat(),source_fingerprint=fingerprint,actual_head_sha256=cap.cases['source_0']['mapping_sha256'],
        cached_pairing=job['paired_scope'],batches=proof,all405native_paths_preserve_inputs=True,cold_child_import=True,
        raw_human_data=False,new_neural_paths=0,new_human_fits=0,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


def register(jobs,output):
    from tools.kaggle_account_quota import query
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each immutable dispatch authority')
    manifest=read(jobs);work=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id'];prep=read(work/'preparation.json');job=manifest['jobs'][0]
    proof=work/'independent_input_preflight_01.json'
    if read(proof)['status']!='verified_not_submitted' or read(proof)['jobs_manifest']!=bind(jobs):raise ValueError('Exact independent preflight required')
    journal=work/'source_uploads'/(job['job']+'.json');uploaded=read(journal)
    if uploaded['status']!='ready_private_v1' or uploaded['ref']!=job['bundle_input']['ref'] or uploaded['bundle_sha256']!=job['bundle_sha256']:
        raise ValueError('Exact own-account private sourcev1 required')
    quota=query(job['account'],job['profile'])
    if quota['remaining_hours']<1.5:raise ValueError('Actual account quota insufficient')
    qp=work/'quota_before_dispatch_01.json';write_json(qp,quota)
    names=['tools/monitor_protected_kinetic_images.py','tools/collect_protected_kinetic_images.py',
           'tools/protected_kinetic_image_api.py','tools/protected_kinetic_api.py','tools/backup_vision_outputs.py',
           'behavioral/research/protected_kinetic_image_plan.py','behavioral/research/protected_kinetic_image_validation.py',
           'behavioral/research/protected_kinetic_image_gpu.py']
    result=dict(schema='registered_exact_protected_kinetic_image_execution_v30',status='ready_for_single_exact_submission',
        recorded_at=datetime.now(timezone.utc).isoformat(),run_id=manifest['run_id'],jobs_manifest=bind(jobs),registration=bind(DESIGN),
        preflight=bind(proof),source_upload_journal=bind(journal),quota=bind(qp),source_sha256={n:sha(ROOT/n) for n in names},
        input_weight_backup_root=prep['input_weight_backup_root'],prior_GPU_costs=read(DESIGN)['prior_GPU_costs'],
        native_data_paths=405,one_finite_controller=True,recurring_scheduler='paused',max_local_fitters=2,
        raw_humans_uploaded=False,new_observer_fits=0,best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['preflight','register','verify-server'])
    for n in ('jobs','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--state',type=Path);a=p.parse_args()
    r=verify_server(a.jobs,a.state,a.output) if a.action=='verify-server' else (preflight if a.action=='preflight' else register)(a.jobs,a.output)
    print(json.dumps(dict(status=r['status'])))
