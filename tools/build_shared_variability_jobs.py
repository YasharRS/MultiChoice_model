"""Prepare, never submit, paired full-Wang input-variability pilots.

Reuse the five authorized private source readers, full trained frozen evidence,
the exact R10 native seed/slots and a source-bound old raw-spike anchor.
"""
from __future__ import annotations
import argparse,ast,base64,copy,hashlib,inspect,json,math,shutil,subprocess,sys,zipfile,zlib
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from behavioral.research.shared_variability_plan import make_plan,reconstruct_plan,NATIVE_SEED,BACKEND,SENSORY_SEED
from bridge.shared_variability_capsule import batch_input
from decision.config import WangConfig
from tools.build_current_noisy_r10 import read_zip_manifest,checked_parent
from tools.build_locked_full_pilot import isolated_check
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.wang_source_overlay import assemble

PHASE='20261031t201300z'
REFERENCE=PHASE+'-current-r10-20261101t213001z'
ASSIGNMENTS=(('3class',('mean_matched','bounded_normal_per_bin'),'yasharrs','yasharrs'),
    ('3class',('bounded_normal_per_trial',),'yshahir','yshahir'),
    ('4class',('mean_matched',),'yasharrshahir','personal'),
    ('4class',('bounded_normal_per_bin',),'aahm18766','aahm18766'),
    ('4class',('bounded_normal_per_trial',),'ibrainbytes','ibrainbytes'))
ADDITIONS=('behavioral/research/sensory_variability.py','behavioral/research/shared_variability_plan.py',
           'behavioral/research/shared_variability_gpu.py','bridge/shared_variability_capsule.py')


def source_overlay(parent,anchor):
    with zipfile.ZipFile(parent['bundle_path']) as z:
        original=read_zip_manifest(z);files={n:z.read(n) for n in original['files']}
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Verified source changed')
    for name in ADDITIONS:
        if name in files:raise ValueError('Do not replace a verified parent helper')
        files[name]=(ROOT/name).read_bytes()
    files['input_anchor/activity.npz']=Path(anchor['local_path']).read_bytes()
    if hashlib.sha256(files['input_anchor/activity.npz']).hexdigest()!=anchor['sha256']:raise ValueError('Actual raw anchor changed')
    base=Path(parent['pilot_base_bundle_path'])
    if sha(base)!=parent['pilot_base_bundle_sha256']:raise ValueError('Private immutable source changed')
    with zipfile.ZipFile(base) as z:bm=read_zip_manifest(z);base_files={n:z.read(n) for n in bm['files']}
    final=copy.deepcopy(original)
    final.update(files={n:hashlib.sha256(raw).hexdigest() for n,raw in files.items()},
        retained_runtime_sha256=original['files'],
        retained_neuronal_sha256={n:d for n,d in original['files'].items() if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in original['files'].items() if n.startswith('evidence_inputs/')},
        contains_human_data=False,human_outcomes_included=False,source_overlay_changes_wang_equations=False,
        source_overlay_changes_evidence=False,overlay_base_sha256=sha(base),verified_parent_bundle_sha256=parent['bundle_sha256'],
        overlay_scope='New explicit sensory-input variability; original frozen sensory evidence, recurrent equations, numerical fixtures and readout retained.')
    return dict(source_manifest=final,replacements_base64={n:base64.b64encode(v).decode() for n,v in files.items() if n not in base_files or v!=base_files[n]})


def fitting_reservation(prior):
    if prior['status']!='complete' or prior['independent_arithmetic_review']['status']!='verified':raise ValueError('Reviewed retained fitting budget required')
    remaining=prior['retained_local_fit_seconds']
    # Every candidate gets a separate same-TRAIN calibration. Initial four
    # and at most two own adaptive points per context; no cross-fold sharing.
    total=40*2.+20*2.+25.+35.
    if any(remaining[t]<total for t in ('3class','4class')):raise ValueError('Retained local allowance cannot fund the bounded optimization')
    return dict(initial_candidates=4,outer_contexts=10,maximum_own_adaptive_points_per_context=2,
        histogram_limit_seconds=.35,parametric_limit_seconds=1.65,per_candidate_limit_seconds=2.,
        initial_reservation_seconds=80.,adaptive_reservation_seconds=40.,overhead_reserve_seconds=25.,
        final_R10_calibration_reserve_seconds=35.,total_reserved_seconds_per_task=total,
        retained_before_run=remaining,max_processes=2,threads_per_process=1,
        invalid_calibrations_never_scored=True,no_automatic_retry=True,
        candidate_selection='Outer TRAIN-only normalized joint score and TRAIN choice guard; initial candidates plus own GP proposal and its mean control only',
        GP='Fixed-kernel expected-improvement proposal, not posterior parameter inference/MCMC')


def checked_reference(task):
    root=ROOT.parent/'work/kaggle_parallel_vision'/REFERENCE
    bank=read(root/'verified_01/comparison.json');manifest=ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'
    if bank['status']!='verified' or bank['jobs_manifest_sha256']!=sha(manifest):raise ValueError('Full preserved reference proof required')
    parent=next(j for j in read(manifest)['jobs'] if j['tasks']==[task] and j['native_plan']['coverage']['shard_index']==0)
    inv=read(root/'artifact_inventory'/(parent['job']+'.json'))
    if not inv['backup_complete'] or inv['session_status']!='COMPLETE':raise ValueError('Reference must be preserved before reuse')
    record=next(r for r in inv['files'] if r['name']=='human_outputs/batches/batch_0002/activity.npz')
    path=Path(record['local_path'])
    if sha(path)!=record['sha256']:raise ValueError('Old raw-spike anchor differs')
    anchor=dict(relative_path='input_anchor/activity.npz',local_path=str(path),sha256=record['sha256'],
        ref=parent['kernel_slug'],version=1,batch=2,source_job=parent['job'],source_inventory_sha256=sha(root/'artifact_inventory'/(parent['job']+'.json')))
    _,capsule,candidate,policy,lockpath,_=checked_parent(task)
    if candidate!=parent['native_plan']['candidates'][0] or policy!=parent['decision_readout']:raise ValueError('Current base identity changed')
    sizes={}
    for r in inv['files']:
        if '/batches/' in r['name']:
            key=r['name'].split('/batches/')[1].split('/')[0];sizes[key]=sizes.get(key,0)+r['downloaded_bytes']
    fixed=sum(r['downloaded_bytes'] for r in inv['files'] if '/batches/' not in r['name'] and r['name']!='human_pilot_outputs.zip')
    return parent,capsule,candidate,policy,anchor,dict(fixed=fixed,max_batch=max(sizes.values())),lockpath


def build(stamp,quota_path):
    if len(stamp)!=16 or any(c not in '0123456789tz' for c in stamp):raise ValueError('Explicit UTC stamp required')
    run=PHASE+'-input-var-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Do not overwrite or retry a preparation')
    quota_path=Path(quota_path).resolve();quota=read(quota_path)
    if (datetime.now(timezone.utc)-datetime.fromisoformat(quota['measured_at'])).total_seconds()>1800:raise ValueError('Fresh exact-account GPU allowance required')
    for _,_,account,_ in ASSIGNMENTS:
        q=next(q for q in quota['accounts'] if q['account']==account)
        if q['status']!='available' or q['remaining_hours']<1:raise ValueError('Actual GPU allowance is insufficient or unknown')
    base=ROOT.parent/'work/pooled_human_fit_20261101'
    budget_path=base/'current_reference_R10_comparison_01/comparison.json';reservation=fitting_reservation(read(budget_path))
    costpath=base/'account_costs_after_current_R10_01.json';cost=read(costpath)
    authpath=ROOT/'research/EXECUTION_TIME_AUTHORIZATION_20261101.json'
    if read(authpath)['software_gpu_account_cap_seconds'] is not None or cost['account_cap_seconds'] is not None:raise ValueError('Latest execution authorization required')
    parents={t:checked_reference(t) for t in ('3class','4class')};plans=[];domains=[]
    for task,conditions,account,profile in ASSIGNMENTS:
        p=parents[task];specs=[dict(condition=c,relative_sigma=1.,seed=SENSORY_SEED) for c in conditions]
        plan=make_plan(p[1],task,p[2],specs)
        if plan['batches'][2]['items']!=p[0]['native_plan']['batches'][2]['items']:raise ValueError('Old anchor image slots changed')
        cfg=WangConfig(int(task[0]),batch_size=20,seed=NATIVE_SEED,stim_on_ms=50,stim_off_ms=1050)
        maximum=0.
        for batch in plan['batches']:
            *_,schedule,audit=batch_input(p[1],batch,cfg)
            maximum=max(maximum,float(schedule.max()))
        domains.append(dict(task=task,account=account,all_planned_inputs_valid=True,max_rate_hz=maximum))
        plans.append(plan)
    published=sum(parents[t][5]['fixed']+math.ceil(2.5*len(p['batches'])*parents[t][5]['max_batch'])+10*1024**2 for (t,*_),p in zip(ASSIGNMENTS,plans))
    preparation=sum(Path(p[0]['bundle_path']).stat().st_size+32*1024**2 for p in parents.values())
    reserve=512*1024**2;free=shutil.disk_usage(ROOT.anchor).free;needed=published+preparation+reserve
    if free<needed:raise OSError(f'Need{needed}bytes for all published files/source/reserve; available{free}')
    work.mkdir(parents=True);target.mkdir(parents=True);jobs=[];source_proofs={}
    design=dict(schema='shared_sensory_variability_native_design_v1',reference_run=REFERENCE,native_seed=NATIVE_SEED,
        sensory_seed=SENSORY_SEED,relative_sigma=1.,new_native_repeats=1,unchanged_reference_repeat=0,
        conditions=['mean_matched','bounded_normal_per_bin','bounded_normal_per_trial'],
        baseline_reference='Same actual repeat0 seed and physical replica slot for every image; R10 averaged outcomes are not the R1 pilot control',
        zero_extra_neurons=True,neurons_per_replica=2000,replicas_per_GPU=20,physical_GPUs_per_notebook=2,
        unchanged=['SNN checkpoint','causal-kernel connector','visual-TRAIN q95','gain16/8','1000ms input','readout','recurrent dynamics','0.1ms Euler float64'],
        input_domain_preflight=domains,direct_controls_bypass_visual_variability=True,raw_human_uploaded=False,goal_complete=False)
    write(work/'design.json',design);write(work/'cpu_fitting_reservation.json',dict(reservation,budget_source=str(budget_path),budget_source_sha256=sha(budget_path)))
    registration=work/'registration.json'
    registration.write_bytes((ROOT/'research/INPUT_VARIABILITY_OPTIMIZATION_20261101.json').read_bytes())
    for task,(parent,capsule,candidate,policy,anchor,_,lockpath) in parents.items():
        overlay=source_overlay(parent,anchor);private=Path(parent['pilot_base_bundle_path']);raw=assemble(private.read_bytes(),sha(private),overlay)
        bundle=target/f'source_{task}.zip';bundle.write_bytes(raw)
        portable=work/(task+'_portable');proof=isolated_check(raw,portable)
        script="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('behavioral.research.shared_variability_gpu','behavioral.research.shared_variability_plan','bridge.shared_variability_capsule')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('INPUT_VARIABILITY_PORTABLE_PASS')"
        q=subprocess.run([sys.executable,'-I','-c',script,str(portable)],cwd=portable,capture_output=True,text=True,timeout=60)
        (portable/'variability_import.log').write_text(q.stdout+q.stderr,encoding='utf-8')
        if q.returncode or 'INPUT_VARIABILITY_PORTABLE_PASS' not in q.stdout:raise ValueError('Actual portable imports failed: '+q.stderr)
        source_proofs[task]=dict(source_sha256=sha(bundle),isolated_imports=True,protected_native_files=len(proof['retained_neuronal_sha256']),protected_sensory_files=len(proof['retained_evidence_sha256']))
        for n,((t,conditions,account,profile),plan) in enumerate(zip(ASSIGNMENTS,plans)):
            if t!=task:continue
            k=int(task[0]);name=f'wang-var-{k}c-{n}';folder=target/name;folder.mkdir();job=copy.deepcopy(parent);job.pop('notebook_sha256',None)
            job.update(job=name,account=account,profile=profile,kernel_slug=f'{account}/{name}-{stamp}',directory=str(folder),run_id=run,
                round_id=PHASE,stage='research_shared_variability_R1',operation='controlled_shared_input_variability',
                family='Shared sensory variability / full Wang / paired R1',native_plan=plan,native_seed=NATIVE_SEED,
                native_execution=BACKEND,required_GPU_workers=2,current_trained_R10=False,full_pilot=False,
                current_variability_R1=True,decision_readout=policy,recurrent_fitting=False,snn_training=False,human_fitting=False,
                human_data_uploaded=False,input_search=True,joint_search=False,varied_intrinsic_dimensions=[],
                varied_sensory_dimensions=['population_shared_variability'],baseline_anchor={n:v for n,v in anchor.items() if n!='local_path'},
                bundle_path=str(bundle),bundle_sha256=sha(bundle),
                bundle_assembly=dict(kind='deterministic_stored_zip_overlay_v1',base_sha256=sha(private),final_sha256=sha(bundle),
                    overlay_sha256=hashlib.sha256(json.dumps(overlay,sort_keys=True).encode()).hexdigest(),assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py')),
                variability_design=dict(path=str(work/'design.json'),sha256=sha(work/'design.json')),
                variability_registration=dict(path=str(registration),sha256=sha(registration)),
                reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
                reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
                no_automatic_retry=True,no_automatic_next_stage=True,wall_seconds=43200,platform_notebook_limit_seconds=43200,
                prior_gpu_wall_seconds=cost['accounts'][account]['used_seconds'],prior_gpu_attempts=cost['accounts'][account]['attempts'],
                retained_cost_snapshot=dict(path=str(costpath),sha256=sha(costpath)),requested_machine_shape='NvidiaTeslaT4',
                scientific_preflight=dict(eligible=True,meaning='CPU input/source checks only; actual per-device fixture, baseline anchor and concurrent replay gates still mandatory'),
                execution_time_authorization=dict(path=str(authpath),sha256=sha(authpath)),
                new_round_reason='Controlled input variability with analytic expected-mean control, followed by outerTRAIN-only limited GP proposals')
            assert reconstruct_plan(job,capsule)==plan
            encoded=lambda value:base64.b64encode(zlib.compress(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),9)).decode()
            header='import base64,hashlib,io,json,zipfile,zlib\nfrom pathlib import Path\n'
            header+='JOB=json.loads(zlib.decompress(base64.b64decode('+repr(encoded(job))+')))\n'
            header+='OVERLAY=json.loads(zlib.decompress(base64.b64decode('+repr(encoded(overlay))+')))\n'+inspect.getsource(assemble)+'\n'
            literal={};exec(compile(header,'bound_notebook_header','exec'),literal)
            if literal['JOB']!=job or literal['OVERLAY']!=overlay:raise ValueError('Actual literal notebook header differs')
            header+="_inputs=[p for p in Path('/kaggle/input').rglob('wang_source.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_assembly']['base_sha256']]\nif len(_inputs)!=1:raise ValueError('Exactly one authorized private source v1 required')\n_assembled=assemble(_inputs[0].read_bytes(),JOB['bundle_assembly']['base_sha256'],OVERLAY)\nif hashlib.sha256(_assembled).hexdigest()!=JOB['bundle_sha256']:raise ValueError('Assembled source hash differs')\nBUNDLE_BASE64=base64.b64encode(_assembled).decode()\n"
            boot,execute=notebook_code();execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.shared_variability_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
            nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Shared input-variability control\nFrozen SNN/evidence/circuit/readout. All human-presented noisy images, one matched native path each; deterministic mean and stochastic conditions. Per-device CPU/CUDA and exact old-image spike replay required. No raw human observations.'),nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
            for cell in nb.cells:
                if cell.cell_type=='code':ast.parse(cell.source)
            path=folder/'input_variability.ipynb';nbformat.write(nb,path)
            if path.stat().st_size>=950000:raise ValueError('Notebook literal/anchor exceeds the safe source size')
            job['notebook_sha256']=sha(path);write(folder/'job-spec.json',job)
            write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,
                language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
                dataset_sources=[parent['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
            jobs.append(job)
    manifest=target/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,
        stage='research_shared_variability_R1',jobs=jobs,source_manifests=source_proofs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),
        scientific_conditions=6,new_native_image_paths=sum(p['coverage']['native_data_paths'] for p in plans),
        new_human_fits=0,new_snn_training=False,new_source_uploads=0,raw_human_uploaded=False,
        source_proofs=source_proofs,disk_free_before_bytes=free,forecast_all_published_bytes=published,
        preparation_bytes=preparation,disk_reserve_bytes=reserve,required_bytes=needed,
        no_automatic_retry=True,goal_complete=False)
    write(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.stamp,a.quota)))
