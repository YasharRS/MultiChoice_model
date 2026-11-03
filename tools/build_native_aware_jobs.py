"""Two immutable private K3 coupling jobs; prepare only, never submit."""
from pathlib import Path
from datetime import datetime,timezone
from copy import deepcopy
import argparse,ast,hashlib,json,shutil,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,sha
from behavioral.research.native_aware_plan import make_plan,reconstruct_plan,BACKEND
from bridge.native_aware_capsule import EvidenceCapsule,EXTRA_MANIFEST_SHA256
from tools.build_shared_variability_jobs import checked_reference,REFERENCE,PHASE
from tools.build_human_head_contrast_jobs import stored
from tools.native_aware_payload import with_heads_file,header
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.wang_bo_adaptive_util import owned_base_spec,quote_required_seconds
from tools.native_aware_inventory import ADDITIONS,CODE_ADDITIONS,COUPLING_ADDITIONS
from tools.native_aware_source import derive
from tools.native_aware_collector_source import derive as derive_collector
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.native_source_storage import render,publication_policy
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
DESIGN=ROOT/'research/NATIVE_AWARE_NATIVE_DESIGN_20261103_v29.json'
PREFLIGHT=BASE/'native_aware_K3_capsule_preflight_02/preflight.json'


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(s):
    if bind(s['path'])!=s:raise ValueError('Immutable native coupling input changed')
    return read(s['path'])


def packages(previous,parent,pre):
    if sha(previous['bundle_path'])!=previous['bundle_sha256']:raise ValueError('Reviewed H source changed')
    with zipfile.ZipFile(previous['bundle_path']) as z:
        old=read_zip_manifest(z);sizes={i.filename:i.file_size for i in z.infolist()}
    with zipfile.ZipFile(parent['bundle_path']) as z:logical=read_zip_manifest(z)
    if old['retained_runtime_sha256']!=logical['files'] or old['verified_parent_bundle_sha256']!=parent['bundle_sha256']:
        raise ValueError('Logical neuronal/reference lineage differs from immediate H assembly source')
    private=Path(previous['pilot_base_bundle_path'])
    if sha(private)!=previous['pilot_base_bundle_sha256']:raise ValueError('Original private source changed')
    with zipfile.ZipFile(private) as z:base=read_zip_manifest(z)
    for kind in ('gpu','validation'):
        if derive((ROOT/('behavioral/research/incumbent_wang_'+kind+'.py')).read_bytes())!=(ROOT/('behavioral/research/native_aware_'+kind+'.py')).read_bytes():
            raise ValueError('Native physical statements changed')
    if derive_collector(ROOT)!=(ROOT/'tools/collect_native_aware_coupling.py').read_bytes():raise ValueError('Independent native checks changed')
    for name,d in pre['source_sha256'].items():
        if sha(ROOT/name)!=d:raise ValueError('Verified capsule/plan/worker changed')
    extra={n:(ROOT/n).read_bytes() for n in CODE_ADDITIONS if n not in old['files']}
    capsule_root=Path(pre['capsule_root'])
    for n in COUPLING_ADDITIONS:extra[n]=(capsule_root/n).read_bytes()
    if set(extra)&set(old['files']):raise ValueError('An old source member would be replaced')
    files=dict(old['files'],**{n:hashlib.sha256(v).hexdigest() for n,v in extra.items()})
    if set(files)!=set(logical['files'])|set(ADDITIONS)|{'input_anchor/activity.npz'}:
        raise ValueError('Exact old/new source whitelist differs')
    source=dict(old,files=files,immediate_reviewed_H_bundle_sha256=previous['bundle_sha256'],
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
        raw_human_records_included=False,human_response_targets_included=False,human_supervision_used=True,
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=True,
        runtime_circuit_parameter_search=False,bounded_input_coupling_controls=True,new_coupling_proposals_human_blind=True,
        extra_coupling_manifest_sha256=EXTRA_MANIFEST_SHA256,
        overlay_scope='Exact protected human-TRAIN source0 head plus two opposed six-parameter Sobol coupling controls. Fixed full Wang; no raw human rows/targets or classifier-probability input.')
    with zipfile.ZipFile(previous['bundle_path']) as z:delta={n:z.read(n) for n,d in old['files'].items() if base['files'].get(n)!=d}
    delta.update(extra)
    pm=dict(schema='qualified_private_code_head_patch_v1',package_role='qualified_code_and_human_heads_overlay_v1',
        files={n:hashlib.sha256(v).hexdigest() for n,v in delta.items()},contains_human_data=False,
        human_outcomes_included=False,contains_vision_weights=False,raw_human_records_included=False,
        human_response_targets_included=False,human_supervision_used=True)
    patch=stored(dict(delta,**{'source_manifest.json':json.dumps(pm,sort_keys=True,separators=(',',':')).encode()}))
    raw=json.dumps(source,sort_keys=True,separators=(',',':')).encode();sizes.update({n:len(v) for n,v in extra.items()});sizes['source_manifest.json']=len(raw)
    source_size=sum(v+76+2*len(n.encode()) for n,v in sizes.items())+22
    portable_size=sum(v for n,v in sizes.items() if not n.startswith('wheelhouse/'))
    return patch,dict(source_manifest=source,replacements_base64={}),private,source_size,portable_size,hashlib.sha256(raw).hexdigest()


def build(stamp,quota):
    tick,cpu=time.monotonic(),time.process_time()
    if DESIGN.exists():raise FileExistsError('Never overwrite the native coupling design')
    pre=read(PREFLIGHT)
    if pre['status']!='capsule_and_all_input_programs_verified_not_native_submitted':raise ValueError('All input programs must be checked before packaging')
    registration=ROOT/'research/NATIVE_AWARE_K3_DIRECTIONS_20261103_v29.json';reg=read(registration)
    independently=bound(pre['independent_data_review'])
    if independently['status']!='verified_inputs_ready_native_packaging_not_submitted' or independently['registration']!=bind(registration):raise ValueError('Independent frozen new-head evidence required')
    previous=bound(reg['protected_parent_jobs'])['jobs'][0]
    parent,_,_,policy,anchor,sizes,lock=checked_reference('3class')
    caproot=Path(pre['capsule_root']);capsule=EvidenceCapsule(caproot/'human_evidence',reg['base_human_capsule']['sha256'],'3class',parent['expected_checkpoint_sha256']['3class'])
    specs=[]
    assignments=(('yasharrs','yasharrs'),('yshahir','yshahir'))
    for item,(account,profile) in zip(pre['plans'],assignments):
        plan=make_plan(capsule,parent['native_plan']['candidates'][0],item['candidate'],item['owner'],item['image_indices'])
        if plan!=bound(item['plan']):raise ValueError('Canonical prepared/native plan changed')
        spec=dict(task='3class',account=account,profile=profile,canonical_batches=len(plan['batches']))
        specs.append(dict(spec,plan=plan,input=item,quote=quote_required_seconds(spec)))
    quota=Path(quota).resolve();quotas=read(quota)
    for spec in specs:
        q=quotas[spec['account']]
        if (q['profile']!=spec['profile'] or q['status']!='available' or q.get('remaining_hours') is None
                or q['remaining_hours']*3600<2*spec['quote']
                or not 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()<1800):
            raise ValueError('Fresh exact-account quota must cover both-device conservative quote')
    patch_bytes,overlay,private,source_size,portable_size,source_sha=packages(previous,parent,pre)
    published=int(sum(sizes['fixed']+2.5*len(x['plan']['batches'])*sizes['max_batch'] for x in specs))
    collectors=2*portable_size+16*1024**2;weights=2*18*1024**2
    required=len(patch_bytes)+source_size+portable_size+published+collectors+weights+512*1024**2+64*1024**2
    free=shutil.disk_usage(ROOT.anchor).free
    if free<required:raise OSError('Combined source/output/collector/checkpoint/save forecast exceeds free space')
    run=PHASE+'-bounded-coupling-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite a prepared or ambiguous run')
    target.mkdir(parents=True);work.mkdir(parents=True)
    patch=target/'wang_patch.bin';bundle=target/'source_3class.zip';patch.write_bytes(patch_bytes)
    with_heads_file(private,sha(private),overlay,patch,sha(patch),bundle)
    if bundle.stat().st_size!=source_size:raise ValueError('Streaming assembled size differs from forecast')
    portable=work/'portable';portable.mkdir()
    with zipfile.ZipFile(bundle) as z:
        for name in z.namelist():
            if name.startswith('wheelhouse/'):continue
            path=(portable/name).resolve()
            if not path.is_relative_to(portable.resolve()):raise ValueError('Portable source escaped its root')
            path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
            if name!='source_manifest.json' and sha(path)!=overlay['source_manifest']['files'][name]:raise ValueError('Extracted portable source differs')
    check="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('bridge.native_aware_capsule','behavioral.research.native_aware_plan','behavioral.research.native_aware_gpu','behavioral.research.native_aware_validation')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('COUPLING_PORTABLE_PASS')"
    answer=subprocess.run([sys.executable,'-I','-c',check,str(portable)],cwd=portable,capture_output=True,text=True,timeout=60)
    (work/'isolated_import.log').write_text(answer.stdout+answer.stderr,encoding='utf-8')
    if answer.returncode or 'COUPLING_PORTABLE_PASS' not in answer.stdout:raise RuntimeError('Isolated portable import failed; preserve before repair')
    prior_costs=BASE/'account_costs_after_incumbent_Wang_transfer_01.json';history=read(prior_costs)
    design=dict(schema='bounded_K3_link_actual_native_design_v29',registered_at=datetime.now(timezone.utc).isoformat(),status='registered_before_submission',
        directions_registration=bind(registration),independent_input_preflight=bind(PREFLIGHT),jobs={},
        fixed_Wang_parameters=True,neural_paths=810,extra_manifest_sha256=EXTRA_MANIFEST_SHA256,
        logical_reference_source_bundle_sha256=parent['bundle_sha256'],immediate_reviewed_H_source_bundle_sha256=previous['bundle_sha256'],
        source_bundle=bind(bundle),prior_GPU_costs=bind(prior_costs),prior_local_costs=bind(BASE/'native_aware_coupling_costs_01.json'),
        required_bytes=required,free_before_bytes=free,published_forecast_bytes=published,collector_forecast_bytes=collectors,weights_forecast_bytes=weights,
        human_fit_accepted=False,goal_complete=False)
    for spec in specs:
        item=spec['input'];design['jobs'][item['candidate']['id']]=dict(candidate=item['candidate'],owner=item['owner'],image_indices=item['image_indices'],
            directions_registration=bind(registration),account=spec['account'],profile=spec['profile'],conservative_expected_run_seconds=spec['quote'])
    names=('tools/build_native_aware_jobs.py','tools/native_aware_payload.py','tools/native_aware_inventory.py','tools/native_aware_collector_source.py',
        'tools/collect_native_aware_coupling.py','tools/native_aware_source.py','bridge/native_aware_capsule.py',
        'behavioral/research/native_aware_plan.py','behavioral/research/native_aware_gpu.py','behavioral/research/native_aware_validation.py',
        'tools/windows_artifact_inventory.py','tools/native_source_storage.py')
    design['source_sha256']={n:sha(ROOT/n) for n in names};write_json(DESIGN,design)
    jobs=[]
    for index,spec in enumerate(specs):
        account,profile=spec['account'],spec['profile'];plan=spec['plan'];case=plan['candidates'][0]
        name='wang-link3-'+('pos' if index==0 else 'neg');directory=target/name;directory.mkdir()
        source=owned_base_spec(spec,private)[0]
        patch_spec=dict(ref=account+'/wang-coupling-patch-'+sha(patch)[:12],file_name='wang_patch.bin',version=1,sha256=sha(patch),is_private=True)
        job=deepcopy(previous)
        for key in ('notebook_sha256','evaluation_shard_index','evaluation_shard_count','incumbent_native_registration','incumbent_native_design','human_bridge_registration'):job.pop(key,None)
        job.update(job=name,account=account,profile=profile,directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,run_id=run,
            stage='research_bounded_native_aware_coupling',comparison_stage=plan['stage'],pilot_stage=plan['stage'],
            family='Frozen R-STDP / bounded human-prior coupling / fixed full2000-neuron Wang',operation='bounded_native_aware_link_R3',
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=source,private_patch_path=str(patch),private_patch_input=patch_spec,
            bundle_assembly=dict(kind='private_base_plus_small_reviewed_human_head_patch_v1',base_sha256=sha(private),final_sha256=sha(bundle),patch_sha256=sha(patch),
                assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py'),patch_assembler_sha256=sha(ROOT/'tools/native_aware_payload.py')),
            source_publication_policy=publication_policy(),source_manifest_sha256=source_sha,
            evidence_capsule=dict(relative_directory='human_evidence',manifest_sha256=reg['base_human_capsule']['sha256']),
            evidence_origin_manifest=str(portable/'human_evidence/manifest.json'),evidence_origin_manifest_sha256=reg['base_human_capsule']['sha256'],
            coupling_capsule=dict(relative_directory='coupling_evidence',manifest_sha256=EXTRA_MANIFEST_SHA256,actual_head_sha256=case['mapping_sha256']),
            native_plan=plan,native_execution=BACKEND,required_GPU_workers=2,native_seed=2026110201,stimulus_envelope_ms=1050,
            native_aware_registration=bind(DESIGN),native_aware_design=design['jobs'][case['id']],
            reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
            baseline_anchor={k:v for k,v in anchor.items() if k!='local_path'},
            current_native_aware_coupling_v29=True,current_incumbent_Wang_transfer_v29=False,current_native_critic_Wang_GP_v29=False,
            current_Wang_BO_initial_v29=False,current_Wang_BO_adaptive_v29=False,recurrent_fitting=False,
            snn_training=False,human_data_uploaded=False,human_fitting=False,human_supervised_connector=True,raw_human_records_included=False,
            wall_seconds=43200,software_notebook_cap_seconds=None,prior_gpu_wall_seconds=history['accounts'][account]['used_seconds'],
            prior_gpu_attempts=deepcopy(history['accounts'][account]['attempts']),retained_cost_snapshot=bind(prior_costs),
            no_automatic_retry=False,no_automatic_next_stage=True,input_program_version=2,behavioral_parameter_supervision=True,
            expected_input_versions={s['ref'].split('/')[1]:dict(owner=s['ref'].split('/')[0],version=1) for s in (source,patch_spec)},
            decision_readout=policy,deployment_lock=str(lock),deployment_lock_sha256=sha(lock),evaluation_lock_sha256=sha(lock),
            hardware_quota=bind(quota),conservative_expected_run_seconds=spec['quote'],changed_parameters=['six_off_diagonal_preReLU_coupling_coefficients'])
        actual=EvidenceCapsule(portable/'human_evidence',reg['base_human_capsule']['sha256'],'3class',parent['expected_checkpoint_sha256']['3class'])
        if reconstruct_plan(job,actual)!=plan:raise ValueError('Assembled source/case/plan differs')
        boot,execute=render(*notebook_code())
        execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.native_aware_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
        notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Bounded K3 coupling: full Wang control\nFrozen human-TRAIN base head and one opposed Sobol coupling direction. SNN and Wang parameters fixed;20x2000neurons/device, pairedR3. No raw humans or classifier-probability input. Not a final R10 model.'),
            nbformat.v4.new_code_cell(header(job,overlay,private,patch)+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for cell in notebook.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        nb=directory/'native_aware.ipynb';nbformat.write(notebook,nb)
        if nb.stat().st_size>=950000:raise ValueError('Notebook source size limit exceeded')
        job['notebook_sha256']=sha(nb);write_json(directory/'job-spec.json',job)
        write_json(directory/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=nb.name,language='python',kernel_type='notebook',
            is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[source['ref'],patch_spec['ref']],kernel_sources=[],competition_sources=[],
            machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_bounded_native_aware_coupling',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),registration=bind(DESIGN),source_bundle=bind(bundle),
        canonical_batches=[len(x['plan']['batches']) for x in specs],planned_native_paths=810,required_bytes=required,free_before_bytes=free,published_forecast_bytes=published,
        collector_forecast_bytes=collectors,weights_forecast_bytes=weights,save_reserve_bytes=512*1024**2,isolated_imports=True,
        native_numeric_statements_preserved_with_truthful_scope_metadata=True,process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        new_jobs=0,new_human_fits=0,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.stamp,a.quota)))
