"""Prepare six private full-Wang native initial-point jobs, never submit."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,copy,hashlib,json,shutil,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json
from tools.build_shared_variability_jobs import checked_reference,REFERENCE,PHASE
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.build_human_head_contrast_jobs import stored
from tools.wang_bo_adaptive_util import owned_base_spec,quote_required_seconds
from tools.native_code_payload import with_code_file,header
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.native_source_storage import render,publication_policy
from tools.wang_bo_adaptive_inventory import ADDITIONS
from tools.wang_bo_adaptive_source import derive_gpu
from behavioral.research.wang_bo_adaptive_plan import reconstruct_plan,BACKEND
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule

def binding(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))

def packages(parent,anchor):
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Immutable native source changed')
    with zipfile.ZipFile(parent['bundle_path']) as z:
        old=read_zip_manifest(z);sizes={i.filename:i.file_size for i in z.infolist()}
    private=Path(parent['pilot_base_bundle_path'])
    if sha(private)!=parent['pilot_base_bundle_sha256']:raise ValueError('Immutable private base changed')
    with zipfile.ZipFile(private) as z:base=read_zip_manifest(z)
    if derive_gpu((ROOT/'behavioral/research/wang_bo_gpu_v2.py').read_bytes())!=(ROOT/'behavioral/research/wang_bo_adaptive_gpu.py').read_bytes():raise ValueError('Protected native executor changed')
    extra={n:(ROOT/n).read_bytes() for n in ADDITIONS};extra['input_anchor/activity.npz']=Path(anchor['local_path']).read_bytes()
    if set(extra)&set(old['files']):raise ValueError('Do not replace original runtime or sensory files')
    with zipfile.ZipFile(parent['bundle_path']) as z:delta={n:z.read(n) for n,d in old['files'].items() if base['files'].get(n)!=d}
    delta.update(extra);files=dict(old['files'],**{n:hashlib.sha256(v).hexdigest() for n,v in extra.items()})
    source=dict(old,files=files,retained_runtime_sha256=old['files'],
        retained_neuronal_sha256={n:d for n,d in old['files'].items() if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in old['files'].items() if n.startswith('evidence_inputs/')},
        verified_parent_bundle_sha256=parent['bundle_sha256'],overlay_base_sha256=sha(private),
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
        raw_human_records_included=False,human_response_targets_included=False,human_supervision_used=False,
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=False,
        runtime_circuit_parameter_search=True,
        overlay_scope='Native Wang ownTRAIN GP parameters with a frozen visual-only connector; raw human outcomes/targets and GP loss values are not uploaded. Identical independently proposed physics is shared without adding repetitions.')
    pm=dict(schema='qualified_private_code_head_patch_v1',package_role='native_parameter_search_code_overlay_v1',
        files={n:hashlib.sha256(v).hexdigest() for n,v in delta.items()},contains_human_data=False,
        human_outcomes_included=False,contains_vision_weights=False,human_supervision_used=False,
        raw_human_records_included=False,human_response_targets_included=False)
    patch=stored(dict(delta,**{'source_manifest.json':json.dumps(pm,sort_keys=True,separators=(',',':')).encode()}))
    raw=json.dumps(source,sort_keys=True,separators=(',',':')).encode();sizes.update({n:len(v) for n,v in extra.items()});sizes['source_manifest.json']=len(raw)
    size=sum(v+76+2*len(n.encode()) for n,v in sizes.items())+22
    portable=sum(v for n,v in sizes.items() if not n.startswith('wheelhouse/'))
    return patch,dict(source_manifest=source,replacements_base64={}),private,size,portable,hashlib.sha256(raw).hexdigest()

def build(stamp,quota):
    if len(stamp)!=16 or any(c not in '0123456789tz' for c in stamp):raise ValueError('Explicit fresh UTC stamp required')
    local=ROOT.parent/'work/pooled_human_fit_20261103_v29';prepath=local/'adaptive_inputs_01/preparation.json';pre=read(prepath)
    regpath=ROOT/'research/WANG_BO_FACTORED_NATIVE_DESIGN_20261103_v29.json';reg=read(regpath)
    if pre['status']!='verified_not_uploaded_not_submitted' or binding(pre['design']['path'])!=pre['design']:raise ValueError('Registered immutable plans required')
    quota=Path(quota).resolve();qs=read(quota);plans=pre['plans']
    if len(plans)!=6 or len({p['account'] for p in plans})!=6:raise ValueError('Exact six-account initial design required')
    for p in plans:
        q=qs[p['account']]
        if (q['profile']!=p['profile'] or q['status']!='available' or q.get('remaining_hours') is None
                or q['remaining_hours']*3600<quote_required_seconds(p)
                or not 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()<1800):
            raise ValueError('Fresh real quota must cover conservative actual prior timing plus save reserve')
        if binding(p['plan']['path'])!=p['plan']:raise ValueError('Registered plan changed')
    parents={t:checked_reference(t) for t in pre['tasks']};packs={};fixed={}
    cost_binding=reg['prior_GPU_costs'];ledger=read(cost_binding['path'])
    if binding(cost_binding['path'])!=cost_binding or ledger['account_cap_seconds'] is not None:raise ValueError('All prior costs and removed contractual cap must remain')
    for task,(parent,_,_,_,anchor,_,_) in parents.items():
        packs[task]=packages(parent,anchor)
        inv=read(ROOT.parent/'work/kaggle_parallel_vision'/REFERENCE/'artifact_inventory'/(parent['job']+'.json'))
        fixed[task]=sum(x['downloaded_bytes'] for x in inv['files'] if '/batches/' not in x['name'] and x['name']!='human_pilot_outputs.zip' and not x['name'].startswith('wang_code/'))
    published=int(sum(fixed[p['task']]+2.5*p['canonical_batches']*p['publication_max_batch_bytes']+1024**2 for p in plans))
    prepared=sum(len(p[0])+p[3]+p[4] for p in packs.values())+8*1024**2
    local_review=sum(p[4] for p in packs.values())+100*1024**2;reserve=512*1024**2;weights=2*18*1024**2
    needed=prepared+published+local_review+reserve+weights;free=shutil.disk_usage(ROOT.anchor).free
    if free<needed:raise OSError(f'Complete input/output/collector/weights/save forecast {needed}bytes exceeds available {free}')
    run=PHASE+'-wang-gp-f1-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite immutable preparation/submission')
    target.mkdir(parents=True);work.mkdir(parents=True);compiled={};proofs={}
    for task,pack in packs.items():
        patch,overlay,private,forecast,_,manifest_sha=pack;patch_path=target/('patch_'+task+'.bin');patch_path.write_bytes(patch);bundle=target/('source_'+task+'.zip')
        with_code_file(private,sha(private),overlay,patch_path,sha(patch_path),bundle)
        if bundle.stat().st_size!=forecast:raise ValueError('Stored source size differs from forecast')
        portable=work/('portable_'+task);portable.mkdir()
        with zipfile.ZipFile(bundle) as z:
            for name in z.namelist():
                if name.startswith('wheelhouse/'):continue
                path=(portable/name).resolve()
                if not path.is_relative_to(portable.resolve()):raise ValueError('Unsafe source member')
                path.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
                if name!='source_manifest.json' and sha(path)!=overlay['source_manifest']['files'][name]:raise ValueError('Portable source differs')
        code="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('behavioral.research.wang_bo_adaptive_gpu','behavioral.research.wang_bo_adaptive_plan','bridge.wang_bo_capsule_v2')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('WANG_BO_ISOLATED_PASS')"
        r=subprocess.run([sys.executable,'-I','-c',code,str(portable)],cwd=portable,capture_output=True,text=True,timeout=60)
        (work/(task+'_isolated_import.log')).write_text(r.stdout+r.stderr,encoding='utf-8')
        if r.returncode or 'WANG_BO_ISOLATED_PASS' not in r.stdout:raise RuntimeError(r.stderr)
        proofs[task]=dict(bundle=binding(bundle),manifest_sha256=manifest_sha,parent_neuronal_and_sensory_files_preserved=True,isolated_imports=True)
        compiled[task]=bundle,patch_path,overlay,private,manifest_sha
    jobs=[]
    for spec in plans:
        task,account,profile=spec['task'],spec['account'],spec['profile'];parent,_,_,policy,anchor,_,lock=parents[task]
        plan=read(spec['plan']['path']);bundle,patch,overlay,private,manifest_sha=compiled[task]
        capref=pre['tasks'][task]['capsule_manifest'];caproot=Path(capref['path']).parent
        cap=FrozenCaseEvidenceCapsule(caproot,capref['sha256'],task,parent['expected_checkpoint_sha256'][task])
        name='wang-gp-'+task[0]+'c-s'+str(spec['shard_index'])+'-'+account;folder=target/name;folder.mkdir();j=copy.deepcopy(parent)
        for key in ('notebook_sha256','evaluation_shard_index','evaluation_shard_count'):j.pop(key,None)
        base_spec,clone=owned_base_spec(spec,private)
        patch_spec=dict(ref=account+'/wang-bo-patch-'+task[0]+'c-'+sha(patch)[:12],file_name='wang_patch.bin',version=1,sha256=sha(patch),is_private=True)
        history=ledger['accounts'][account]
        j.update(job=name,account=account,profile=profile,directory=str(folder),kernel_slug=account+'/'+name+'-'+stamp,run_id=run,
            stage='research_native_Wang_context_GP',comparison_stage=plan['stage'],pilot_stage=plan['stage'],
            family='Frozen R-STDP vision / visual-TRAIN connector / full2000-neuron Wang parameter search',operation='native_Wang_context_GP_R3',
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=base_spec,private_patch_path=str(patch),private_patch_input=patch_spec,
            bundle_assembly=dict(kind='private_base_plus_small_reviewed_patch_v1',base_sha256=sha(private),final_sha256=sha(bundle),patch_sha256=sha(patch),assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py'),patch_assembler_sha256=sha(ROOT/'tools/native_code_payload.py')),
            source_publication_policy=publication_policy(),source_manifest_sha256=manifest_sha,
            evidence_capsule=dict(relative_directory='evidence_inputs',manifest_sha256=capref['sha256']),evidence_origin_manifest=str(caproot/'manifest.json'),evidence_origin_manifest_sha256=capref['sha256'],
            native_plan=plan,native_execution=BACKEND,required_GPU_workers=2,native_seed=2026110201,stimulus_envelope_ms=1050,
            reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
            baseline_anchor={k:v for k,v in anchor.items() if k!='local_path'},bo_registration=binding(regpath),bo_design=reg,
            current_trained_R10=False,current_human_bridge_R1=False,current_drive_time_connector_TRAIN_pilot=False,current_drive_matched_input_control=False,current_native_precision_R3=False,current_Wang_BO_initial_v29=False,current_Wang_BO_adaptive_v29=True,base_input_clone_required=clone,
            recurrent_fitting=True,snn_training=False,human_data_uploaded=False,human_fitting=False,human_supervised_connector=False,raw_human_records_included=False,
            wall_seconds=43200,prior_gpu_wall_seconds=history['used_seconds'],prior_gpu_attempts=copy.deepcopy(history['attempts']),retained_cost_snapshot=cost_binding,input_program_version=2,behavioral_parameter_supervision=True,proposal_bank=reg['proposals'],scientific_search_model_revision=2,
            no_automatic_retry=False,no_automatic_next_stage=True,software_notebook_cap_seconds=None,
            expected_input_versions={s['ref'].split('/')[1]:dict(owner=s['ref'].split('/')[0],version=1) for s in (base_spec,patch_spec)},
            decision_readout=policy,deployment_lock=str(lock),deployment_lock_sha256=sha(lock),evaluation_lock_sha256=sha(lock),
            hardware_quota=binding(quota),conservative_expected_run_seconds=quote_required_seconds(spec),bo_input_preparation=binding(prepath),
            changed_parameters=['gain','contrast','w_plus','inhibition_scale'],varied_intrinsic_dimensions=['w_plus','inhibition_scale'],
            varied_sensory_dimensions=['gain','contrast'],new_unique_intrinsic_parameter_points=len(plan['candidates']))
        if reconstruct_plan(j,cap)!=plan:raise ValueError('Reconstructed point/source/slot plan differs')
        boot,execute=notebook_code();boot,execute=render(boot,execute)
        execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.wang_bo_adaptive_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Full Wang parameter optimization: ownTRAIN Bayesian paired R3 proposals\nFrozen visual-TRAIN-only connector and SNN. Vary registered gain/contrast/w_plus/inhibition only. Actual2000neurons/replica, CPU-CUDA/raw-anchor/two-device controls. No human rows/targets, local behavioral score, or accepted-fit claim.'),nbformat.v4.new_code_cell(header(j,overlay,private,patch)+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for c in nb.cells:
            if c.cell_type=='code':ast.parse(c.source)
        path=folder/'wang_gp_ownTRAIN.ipynb';nbformat.write(nb,path)
        if path.stat().st_size>=950000:raise ValueError('Notebook source size cap')
        j['notebook_sha256']=sha(path);write_json(folder/'job-spec.json',j)
        write_json(folder/'kernel-metadata.json',dict(id=j['kernel_slug'],title=j['kernel_slug'].split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[base_spec['ref'],patch_spec['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'));jobs.append(j)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_native_Wang_context_GP',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),native_data_paths=pre['native_data_paths'],canonical_batches=[p['canonical_batches'] for p in plans],source_proofs=proofs,registration=binding(regpath),input_preparation=binding(prepath),publication_policy=publication_policy(),
        prepared_forecast_bytes=prepared,published_forecast_bytes=published,collector_forecast_bytes=local_review,weights_forecast_bytes=weights,save_reserve_bytes=reserve,required_bytes=needed,free_before_bytes=free,new_fits=0,raw_human_data_uploaded=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();r=build(a.stamp,a.quota);print(json.dumps({k:r[k] for k in ('status','run_id','jobs','state','required_bytes','free_before_bytes')}))

