"""Prepare one immutable protected-K3 two-arm job, no upload/submission."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,copy,hashlib,json,shutil,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,sha
from behavioral.research.incumbent_wang_plan import make_plan,reconstruct_plan,BACKEND
from bridge.incumbent_wang_capsule import EvidenceCapsule
from tools.build_shared_variability_jobs import checked_reference,REFERENCE,PHASE
from tools.build_human_head_contrast_jobs import stored,header
from tools.human_head_payload import with_heads_file
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.wang_bo_adaptive_util import owned_base_spec,quote_required_seconds
from tools.incumbent_wang_inventory import ADDITIONS,CODE_ADDITIONS,HEAD_ADDITIONS
from tools.incumbent_wang_source import derive
from tools.incumbent_wang_collector_source import derive as derive_collector
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.native_source_storage import render,publication_policy
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
DESIGN=ROOT/'research/INCUMBENT_WANG_NATIVE_DESIGN_20261103_v29.json'


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Immutable preparation input changed')
    return read(spec['path'])


def packages(parent,anchor,original_capsule):
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Original native source changed')
    with zipfile.ZipFile(parent['bundle_path']) as z:
        old=read_zip_manifest(z);sizes={i.filename:i.file_size for i in z.infolist()}
    private=Path(parent['pilot_base_bundle_path'])
    if sha(private)!=parent['pilot_base_bundle_sha256']:raise ValueError('Preserved private base changed')
    with zipfile.ZipFile(private) as z:base=read_zip_manifest(z)
    for kind in ('gpu','validation'):
        if derive((ROOT/('behavioral/research/native_critic_wang_'+kind+'.py')).read_bytes())!=(ROOT/('behavioral/research/incumbent_wang_'+kind+'.py')).read_bytes():
            raise ValueError('A neuronal/stepping/validation function changed')
    if derive_collector(ROOT)!=(ROOT/'tools/collect_incumbent_wang.py').read_bytes():raise ValueError('Native independent verifier changed')
    origin=Path(original_capsule['path']);manifest=bound(original_capsule);subset=copy.deepcopy(manifest)
    subset['contexts']={'source_0':subset['contexts']['source_0']}
    subset['scope']='Only the independently reviewed, frozen source_0 human-TRAIN incumbent; no other head, raw human or targets. Separate relative-Wang control, not visual-only training.'
    extra={n:(ROOT/n).read_bytes() for n in CODE_ADDITIONS}
    extra['human_evidence/manifest.json']=json.dumps(subset,sort_keys=True,separators=(',',':')).encode()
    for n,key in (('human_evidence/source_0/head.npy','head_path'),('human_evidence/source_0/evidence.npz','evidence_path')):
        extra[n]=(origin.parent/manifest['contexts']['source_0'][key]).read_bytes()
    extra['input_anchor/activity.npz']=Path(anchor['local_path']).read_bytes()
    if set(extra)&set(old['files']):raise ValueError('Never replace original source/evidence/physics')
    with zipfile.ZipFile(parent['bundle_path']) as z:delta={n:z.read(n) for n,d in old['files'].items() if base['files'].get(n)!=d}
    delta.update(extra);files=dict(old['files'],**{n:hashlib.sha256(v).hexdigest() for n,v in extra.items()})
    source=dict(old,files=files,retained_runtime_sha256=old['files'],
        retained_neuronal_sha256={n:d for n,d in old['files'].items() if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in old['files'].items() if n.startswith('evidence_inputs/')},
        verified_parent_bundle_sha256=parent['bundle_sha256'],overlay_base_sha256=sha(private),
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
        raw_human_records_included=False,human_response_targets_included=False,human_supervision_used=True,
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=True,
        runtime_circuit_parameter_search=True,local_behavioral_parameter_supervision=True,
        scoped_human_capsule_parent=original_capsule,
        overlay_scope='Frozen human-TRAIN source0 head, raw nonnegative evidence and static cleanTRAINq95. Two paired R3 Wang arms. No human rows/targets or classifier probabilities.')
    pm=dict(schema='qualified_private_code_head_patch_v1',package_role='qualified_code_and_human_heads_overlay_v1',
        files={n:hashlib.sha256(v).hexdigest() for n,v in delta.items()},contains_human_data=False,
        human_outcomes_included=False,contains_vision_weights=False,raw_human_records_included=False,
        human_response_targets_included=False,human_supervision_used=True)
    patch=stored(dict(delta,**{'source_manifest.json':json.dumps(pm,sort_keys=True,separators=(',',':')).encode()}))
    raw=json.dumps(source,sort_keys=True,separators=(',',':')).encode();sizes.update({n:len(v) for n,v in extra.items()});sizes['source_manifest.json']=len(raw)
    size=sum(v+76+2*len(n.encode()) for n,v in sizes.items())+22
    portable=sum(v for n,v in sizes.items() if not n.startswith('wheelhouse/'))
    return patch,dict(source_manifest=source,replacements_base64={}),private,size,portable,hashlib.sha256(raw).hexdigest(),hashlib.sha256(extra['human_evidence/manifest.json']).hexdigest()


def build(stamp,quota):
    cpu,tick=time.process_time(),time.monotonic()
    if DESIGN.exists():raise FileExistsError('Preserve immutable native incumbent design')
    registration=ROOT/'research/INCUMBENT_WANG_REFINEMENT_20261103_v29.json';reg=read(registration)
    proof=bound(read(ROOT/'research/INCUMBENT_WANG_REFINEMENT_REVIEW_20261103_v29.json')['independent_review'])
    if proof['status']!='verified_incumbent_preparation_not_new_human_fit' or proof['registration']!=bind(registration):
        raise ValueError('Independent exact-incumbent preparation first')
    parent,_,_,policy,anchor,sizes,lock=checked_reference('3class')
    original_capsule=reg['human_capsule'];cap=EvidenceCapsule(Path(original_capsule['path']).parent,original_capsule['sha256'],'3class',parent['expected_checkpoint_sha256']['3class'])
    original_job=next(j for j in bound(reg['source_of_transfer'])['jobs'] if j['tasks']==['3class'])
    inherited=original_job['native_plan']['coverage']['candidate_owners'][original_job['native_plan']['candidates'][0]['id']][0]
    owner={n:inherited[n] for n in ('context','original_ownTRAIN_signature','pilot_TRAIN_signature')}
    plan=make_plan(cap,parent['native_plan']['candidates'][0],reg['comparison'],owner,reg['native_image_indices'])
    account,profile='yshahir','yshahir';spec=dict(task='3class',account=account,profile=profile,canonical_batches=len(plan['batches']))
    quote=quote_required_seconds(spec);quota=Path(quota).resolve();q=read(quota)[account]
    if (q['profile']!=profile or q['status']!='available' or q.get('remaining_hours') is None or q['remaining_hours']*3600<2*quote
            or not 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()<1800):raise ValueError('Fresh measured quota must cover conservative two-device quote')
    patch_bytes,overlay,private,source_size,portable_size,source_sha,head_manifest_sha=packages(parent,anchor,original_capsule)
    published=int(sizes['fixed']+2.5*len(plan['batches'])*sizes['max_batch'])
    # Include both already-running W0 pilots even though most of their forecast
    # has not yet become a published local file.
    active_run=bound(reg['source_of_transfer'])['run_id']
    active_pre=read(ROOT.parent/'work/kaggle_parallel_vision'/active_run/'preparation.json')
    pending_bytes=active_pre['published_forecast_bytes']+active_pre['collector_forecast_bytes']+active_pre['weights_forecast_bytes']
    required=len(patch_bytes)+source_size+2*portable_size+published+18*1024**2+pending_bytes+512*1024**2+64*1024**2
    free=shutil.disk_usage(ROOT.anchor).free
    if free<required:raise OSError('Combined active+incumbent source/output/checkpoint/save forecast exceeds free space')
    prior_costs=ROOT.parent/'work/pooled_human_fit_20261103_v29/account_costs_after_background_variance_construction_01.json'
    native_original=read(ROOT/'research/HUMAN_BRIDGE_NATIVE_3C_20261102.json')
    design=dict(schema='protected_K3_human_TRAIN_incumbent_native_Wang_design_v29',status='registered_before_submission',
        recorded_at=datetime.now(timezone.utc).isoformat(),incumbent_registration=bind(registration),independent_preparation_review=bind(BASE/'incumbent_Wang_refinement_TRAIN_review_01.json'),
        contexts=['source_0'],independent_TRAIN_review=native_original['independent_TRAIN_review'],
        settings=reg['comparison'],image_indices=reg['native_image_indices'],owner=owner,account=account,profile=profile,
        original_human_capsule=original_capsule,scoped_human_capsule_sha256=head_manifest_sha,
        native_data_paths=810,human_supervision_used=True,raw_human_records_included=False,human_response_targets_included=False,
        local_behavioral_parameter_supervision=True,absolute_factorial_established=False,final_R10_confirmation=False,
        prior_GPU_costs=bind(prior_costs),prior_local_costs=bind(BASE/'native_critic_execution_and_incumbent_preparation_costs_01.json'),
        conservative_expected_run_seconds=quote,required_bytes=required,free_before_bytes=free,combined_pending_active_output_bytes=pending_bytes,
        human_fit_accepted=False,goal_complete=False)
    names=('tools/build_incumbent_wang_jobs.py','tools/incumbent_wang_source.py','tools/incumbent_wang_collector_source.py',
        'tools/collect_incumbent_wang.py','tools/incumbent_wang_inventory.py','bridge/incumbent_wang_capsule.py',
        'behavioral/research/incumbent_wang_plan.py','behavioral/research/incumbent_wang_gpu.py','behavioral/research/incumbent_wang_validation.py',
        'tools/human_head_payload.py','tools/native_source_storage.py','tools/windows_artifact_inventory.py')
    design['source_sha256']={n:sha(ROOT/n) for n in names};write_json(DESIGN,design)
    run=PHASE+'-incumbent-wang-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite prepared/unknown run')
    target.mkdir(parents=True);work.mkdir(parents=True);patch=target/'wang_patch.bin';bundle=target/'source_3class.zip';patch.write_bytes(patch_bytes)
    with_heads_file(private,sha(private),overlay,patch,sha(patch),bundle)
    if bundle.stat().st_size!=source_size:raise ValueError('Assembled size differs from forecast')
    portable=work/'portable';portable.mkdir()
    with zipfile.ZipFile(bundle) as archive:
        for name in archive.namelist():
            if name.startswith('wheelhouse/'):continue
            path=(portable/name).resolve()
            if not path.is_relative_to(portable.resolve()):raise ValueError('Source member escaped portable root')
            path.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(name) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
            if name!='source_manifest.json' and sha(path)!=overlay['source_manifest']['files'][name]:raise ValueError('Portable source changed')
    check="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('behavioral.research.incumbent_wang_gpu','behavioral.research.incumbent_wang_plan','behavioral.research.incumbent_wang_validation','bridge.incumbent_wang_capsule')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('INCUMBENT_PORTABLE_PASS')"
    result=subprocess.run([sys.executable,'-I','-c',check,str(portable)],cwd=portable,capture_output=True,text=True,timeout=60)
    (work/'isolated_import.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode or 'INCUMBENT_PORTABLE_PASS' not in result.stdout:raise RuntimeError(result.stderr)
    source=owned_base_spec(spec,private)[0];patch_spec=dict(ref=account+'/wang-incumbent-patch-'+sha(patch)[:12],file_name='wang_patch.bin',version=1,sha256=sha(patch),is_private=True)
    name='wang-incumbent-3c-source0';directory=target/name;directory.mkdir();job=copy.deepcopy(parent)
    for key in ('notebook_sha256','evaluation_shard_index','evaluation_shard_count'):job.pop(key,None)
    history=read(prior_costs)['accounts'][account]
    job.update(job=name,account=account,profile=profile,directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,
        run_id=run,stage='research_protected_incumbent_Wang_transfer',comparison_stage=plan['stage'],pilot_stage=plan['stage'],
        family='Frozen R-STDP / frozen human-TRAIN source0 incumbent / full2000-neuron paired Wang transfer',operation='incumbent_Wang_transfer_R3',
        bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=source,private_patch_path=str(patch),private_patch_input=patch_spec,
        bundle_assembly=dict(kind='private_base_plus_small_reviewed_human_head_patch_v1',base_sha256=sha(private),final_sha256=sha(bundle),patch_sha256=sha(patch),
            assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py'),patch_assembler_sha256=sha(ROOT/'tools/human_head_payload.py')),
        source_publication_policy=publication_policy(),source_manifest_sha256=source_sha,
        evidence_capsule=dict(relative_directory='human_evidence',manifest_sha256=head_manifest_sha),
        evidence_origin_manifest=str(portable/'human_evidence/manifest.json'),evidence_origin_manifest_sha256=head_manifest_sha,
        native_plan=plan,native_execution=BACKEND,required_GPU_workers=2,native_seed=2026110201,stimulus_envelope_ms=1050,
        reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
        baseline_anchor={k:v for k,v in anchor.items() if k!='local_path'},incumbent_native_registration=bind(DESIGN),incumbent_native_design=design,human_bridge_registration=bind(DESIGN),
        current_trained_R10=False,current_human_bridge_R1=False,current_drive_time_connector_TRAIN_pilot=False,current_drive_matched_input_control=False,
        current_native_precision_R3=False,current_Wang_BO_initial_v29=False,current_Wang_BO_adaptive_v29=False,current_native_critic_Wang_GP_v29=False,current_incumbent_Wang_transfer_v29=True,
        recurrent_fitting=True,snn_training=False,human_data_uploaded=False,human_fitting=False,human_supervised_connector=True,raw_human_records_included=False,
        wall_seconds=43200,software_notebook_cap_seconds=None,prior_gpu_wall_seconds=history['used_seconds'],prior_gpu_attempts=copy.deepcopy(history['attempts']),retained_cost_snapshot=bind(prior_costs),
        no_automatic_retry=False,no_automatic_next_stage=True,input_program_version=2,behavioral_parameter_supervision=True,
        expected_input_versions={s['ref'].split('/')[1]:dict(owner=s['ref'].split('/')[0],version=1) for s in (source,patch_spec)},
        decision_readout=policy,deployment_lock=str(lock),deployment_lock_sha256=sha(lock),evaluation_lock_sha256=sha(lock),
        hardware_quota=bind(quota),conservative_expected_run_seconds=quote,changed_parameters=['gain','contrast','w_plus','inhibition_scale'])
    scoped=EvidenceCapsule(portable/'human_evidence',head_manifest_sha,'3class',parent['expected_checkpoint_sha256']['3class'])
    if reconstruct_plan(job,scoped)!=plan:raise ValueError('Scoped actual source plan differs')
    boot,execute=render(*notebook_code());execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.incumbent_wang_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Protected K3 incumbent: paired full-Wang transfer\nExplicitly human-TRAIN-supervised frozen source0 head; baseline and relative Wang perturbation.20x2000neurons/device, actual pairedR3. No human rows, targets or classifier probabilities. Not a final single R10 identity.'),
        nbformat.v4.new_code_cell(header(job,overlay,private,patch)+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
    for cell in notebook.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    nb=directory/'incumbent_wang.ipynb';nbformat.write(notebook,nb)
    if nb.stat().st_size>=950000:raise ValueError('Notebook source size limit exceeded')
    job['notebook_sha256']=sha(nb);write_json(directory/'job-spec.json',job)
    write_json(directory/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=nb.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
        dataset_sources=[source['ref'],patch_spec['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_protected_incumbent_Wang_transfer',jobs=[job]))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),registration=bind(DESIGN),
        source_bundle=bind(bundle),canonical_batches=len(plan['batches']),planned_native_paths=810,required_bytes=required,free_before_bytes=free,
        published_forecast_bytes=published,save_reserve_bytes=512*1024**2,scoped_human_source=True,
        neuronal_and_validation_function_AST_preserved=True,isolated_imports=True,process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_jobs=0,new_human_fits=0,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();r=build(a.stamp,a.quota);print(json.dumps(r))
