"""Prepare three private native notebooks; never upload, submit or fit humans."""
from pathlib import Path
from datetime import datetime,timezone
from copy import deepcopy
import argparse,ast,hashlib,json,shutil,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,sha
from behavioral.research.bounded_time_scale_plan import make_plan,reconstruct_plan,BACKEND,POINTS
from behavioral.research.bounded_time_scale_validation import checked_reference
from bridge.native_aware_capsule import EvidenceCapsule
from tools.native_aware_payload import with_heads_file,header
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.build_human_head_contrast_jobs import stored
from tools.wang_bo_adaptive_util import owned_base_spec,quote_required_seconds
from tools.bounded_time_scale_inventory import NEW_CODE,TIME_FILES,ADDITIONS
from tools.bounded_time_scale_source import derive_gpu,derive_validation
from tools.bounded_time_scale_collector_source import derive as derive_collector
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.native_source_storage import render,publication_policy
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
PREVIOUS=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-bounded-coupling-20261103t123456z/jobs_manifest.json'
PROPOSAL=ROOT/'research/BOUNDED_WANG_TIME_SCALE_SENSITIVITY_20261103_v29.json'
CPU_REFERENCE=BASE/'bounded_time_scale_CPU_combined_01'
DESIGN=ROOT/'research/BOUNDED_WANG_TIME_SCALE_NATIVE_DESIGN_20261103_v29.json'
ASSIGNMENTS=(('yasharrs',['E15','E30']),('yshahir',['N75']),('aahm18766',['N150']))


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def package(previous):
    if sha(previous['bundle_path'])!=previous['bundle_sha256']:raise ValueError('Qualified source changed')
    for name,derive in (('bounded_time_scale_gpu.py',derive_gpu),('bounded_time_scale_native_validation.py',derive_validation)):
        if (ROOT/'behavioral/research'/name).read_bytes()!=derive(ROOT):raise ValueError('Native numerical source derivation changed')
    if (ROOT/'tools/collect_bounded_time_scale.py').read_bytes()!=derive_collector(ROOT):raise ValueError('Collector check derivation changed')
    checked_reference(CPU_REFERENCE,3)
    with zipfile.ZipFile(previous['bundle_path']) as z:
        old=read_zip_manifest(z);sizes={v.filename:v.file_size for v in z.infolist()}
    private=Path(previous['pilot_base_bundle_path'])
    if sha(private)!=previous['pilot_base_bundle_sha256']:raise ValueError('Original private base changed')
    with zipfile.ZipFile(private) as z:base=read_zip_manifest(z)
    extra={n:(ROOT/n).read_bytes() for n in NEW_CODE}
    extra.update({n:(CPU_REFERENCE/Path(n).name).read_bytes() for n in TIME_FILES})
    if set(extra)&set(old['files']):raise ValueError('A retained immutable source would be replaced')
    with zipfile.ZipFile(previous['bundle_path']) as z:
        delta={n:z.read(n) for n,d in old['files'].items() if base['files'].get(n)!=d}
    delta.update(extra)
    files=dict(old['files'],**{n:hashlib.sha256(v).hexdigest() for n,v in extra.items()})
    source=dict(old,files=files,immediate_qualified_link_bundle_sha256=previous['bundle_sha256'],
        contains_human_data=False,human_outcomes_included=False,raw_human_records_included=False,
        human_response_targets_included=False,contains_vision_weights=False,human_supervision_used=True,
        new_stage_changes_evidence=False,new_stage_changes_circuit_values=True,
        source_overlay_changes_wang_equations=False,runtime_circuit_parameter_search=True,
        overlay_scope='Fixed qualified K3 human-TRAIN link; four prospective membrane/NMDA controls. Original five plus eight new-value CPU/CUDA gates; no raw human rows/targets.')
    pm=dict(schema='qualified_private_code_head_patch_v1',package_role='qualified_code_and_human_heads_overlay_v1',
        files={n:hashlib.sha256(v).hexdigest() for n,v in delta.items()},contains_human_data=False,
        human_outcomes_included=False,contains_vision_weights=False,raw_human_records_included=False,
        human_response_targets_included=False,human_supervision_used=True)
    patch=stored(dict(delta,**{'source_manifest.json':json.dumps(pm,sort_keys=True,separators=(',',':')).encode()}))
    raw=json.dumps(source,sort_keys=True,separators=(',',':')).encode()
    sizes.update({n:len(v) for n,v in extra.items()});sizes['source_manifest.json']=len(raw)
    source_size=sum(v+76+2*len(n.encode()) for n,v in sizes.items())+22
    portable_size=sum(v for n,v in sizes.items() if not n.startswith('wheelhouse/'))
    return patch,dict(source_manifest=source,replacements_base64={}),private,source_size,portable_size,hashlib.sha256(raw).hexdigest()


def build(stamp,quota):
    tick,cpu=time.monotonic(),time.process_time()
    if DESIGN.exists():raise FileExistsError('Never overwrite an immutable native design')
    proposal=read(PROPOSAL)
    if {p['id']:(p['excitatory_tau_ms'],p['tau_nmda_ms']) for p in proposal['points']}!=POINTS:
        raise ValueError('Prospective intrinsic points changed')
    review=read(BASE/'bounded_time_scale_CPU_review_01.json')
    if review['status']!='verified_saved_CPU_arrays_CUDA_pending':raise ValueError('New-value CPU review required')
    previous=next(j for j in read(PREVIOUS)['jobs'] if j['native_plan']['candidates'][0]['evidence_case']=='coupling_positive')
    source_review=read(ROOT/'research/NATIVE_AWARE_NATIVE_REVIEW_20261103_v29.json')
    if source_review.get('goal_complete') is not False:raise ValueError('Qualified pilot is not a final accepted model')
    caproot=Path(previous['evidence_origin_manifest']).parent
    capsule=EvidenceCapsule(caproot,previous['evidence_capsule']['manifest_sha256'],'3class',previous['expected_checkpoint_sha256']['3class'])
    prior=previous['native_aware_design'];base=previous['native_plan']['candidates'][0]
    specs=[]
    for account,points in ASSIGNMENTS:
        plan=make_plan(capsule,previous['native_plan']['reference_candidate'],base,prior['owner'],prior['image_indices'],points)
        spec=dict(task='3class',account=account,profile=account,canonical_batches=len(plan['batches']))
        specs.append(dict(spec,plan=plan,point_ids=points,quote=quote_required_seconds(spec)+120.))
    quota=Path(quota).resolve();quotas=read(quota)
    for spec in specs:
        q=quotas[spec['account']]
        if (q['profile']!=spec['profile'] or q['status']!='available' or q.get('remaining_hours') is None
                or q['remaining_hours']*3600<2*spec['quote']
                or not 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()<1800):
            raise ValueError('Fresh official quota must cover conservative two-device quote')
    patch_bytes,overlay,private,source_size,portable_size,source_sha=package(previous)
    # Measured last run scientific-output sizes, plus conservative data/fixture multiplier.
    oldroot=Path(previous['evidence_origin_manifest']).parents[1]
    inv=read(oldroot/'artifact_inventory'/(previous['job']+'.json')) if (oldroot/'artifact_inventory').exists() else None
    # The previous source root is portable; the actual deployed inventory is one parent above.
    if inv is None:inv=read(oldroot.parent/'artifact_inventory'/(previous['job']+'.json'))
    max_batch=max(f.get('downloaded_bytes',f.get('size',0)) for f in inv['files'] if '/batches/' in f['name'])
    published=int(sum(32*1024**2+3*len(s['plan']['batches'])*max_batch for s in specs))
    collectors=3*portable_size+32*1024**2;weights=3*18*1024**2
    required=len(patch_bytes)+source_size+portable_size+published+collectors+weights+512*1024**2+64*1024**2
    free=shutil.disk_usage(ROOT.anchor).free
    if free<required:raise OSError('All source/scientific output/checkpoint/save forecast exceeds free storage')
    run='20261031t201300z-wang-time-scale-'+stamp
    target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Preserve every prepared or ambiguous run')
    target.mkdir(parents=True);work.mkdir(parents=True)
    patch=target/'wang_patch.bin';patch.write_bytes(patch_bytes)
    bundle=target/'source_3class.zip'
    with_heads_file(private,sha(private),overlay,patch,sha(patch),bundle)
    if bundle.stat().st_size!=source_size:raise ValueError('Exact source size forecast differs')
    portable=work/'portable';portable.mkdir()
    with zipfile.ZipFile(bundle) as z:
        for name in z.namelist():
            if name.startswith('wheelhouse/'):continue
            path=(portable/name).resolve()
            if not path.is_relative_to(portable.resolve()):raise ValueError('Source member escaped portable root')
            path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
            if name!='source_manifest.json' and sha(path)!=overlay['source_manifest']['files'][name]:raise ValueError('Source extraction differs')
    check="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('bridge.native_aware_capsule','behavioral.research.bounded_time_scale_plan','behavioral.research.bounded_time_scale_gpu','behavioral.research.bounded_time_scale_native_validation','behavioral.research.bounded_time_scale_validation')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('TIME_SCALE_PORTABLE_PASS')"
    answer=subprocess.run([sys.executable,'-I','-c',check,str(portable)],cwd=portable,capture_output=True,text=True,timeout=60)
    (work/'isolated_import.log').write_text(answer.stdout+answer.stderr,encoding='utf-8')
    if answer.returncode or 'TIME_SCALE_PORTABLE_PASS' not in answer.stdout:raise RuntimeError('Portable source import failed before submission')
    prior_costs=BASE/'account_costs_after_bounded_coupling_01.json';history=read(prior_costs)
    design=dict(schema='qualified_fixed_head_intrinsic_time_scale_native_design_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        status='registered_before_submission',proposal=bind(PROPOSAL),qualified_native_jobs=bind(PREVIOUS),
        qualified_native_review=bind(ROOT/'research/NATIVE_AWARE_NATIVE_REVIEW_20261103_v29.json'),
        CPU_reference=bind(CPU_REFERENCE/'report.json'),CPU_review=bind(BASE/'bounded_time_scale_CPU_review_01.json'),
        jobs={},source_bundle=bind(bundle),prior_GPU_costs=bind(prior_costs),prior_local_costs=bind(BASE/'bounded_time_scale_CPU_costs_01.json'),
        planned_actual_native_paths=1620,required_bytes=required,free_before_bytes=free,
        human_fit_accepted=False,goal_complete=False)
    for index,s in enumerate(specs):
        name='wang-time3-'+str(index)
        design['jobs'][name]=dict(point_ids=s['point_ids'],fixed_link_candidate=base,owner=prior['owner'],image_indices=prior['image_indices'],
            account=s['account'],profile=s['profile'],conservative_expected_run_seconds=s['quote'])
    names=('tools/build_bounded_time_scale_jobs.py','tools/bounded_time_scale_inventory.py','tools/bounded_time_scale_source.py',
        'tools/bounded_time_scale_collector_source.py','tools/collect_bounded_time_scale.py',*NEW_CODE,
        'bridge/native_aware_capsule.py','tools/native_aware_payload.py','tools/windows_artifact_inventory.py')
    design['source_sha256']={n:sha(ROOT/n) for n in names};write_json(DESIGN,design)
    jobs=[]
    for index,s in enumerate(specs):
        name='wang-time3-'+str(index);account=s['account'];directory=target/name;directory.mkdir()
        source=owned_base_spec(s,private)[0]
        patch_spec=dict(ref=account+'/wang-timescale-patch-'+sha(patch)[:12],file_name='wang_patch.bin',version=1,sha256=sha(patch),is_private=True)
        job=deepcopy(previous)
        for n in ('notebook_sha256','native_aware_registration','native_aware_design'):job.pop(n,None)
        job.update(job=name,account=account,profile=s['profile'],directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,run_id=run,
            stage='research_qualified_head_Wang_time_scale',comparison_stage=s['plan']['stage'],pilot_stage=s['plan']['stage'],
            family='Fixed qualified K3 R-STDP human-TRAIN link / full Wang intrinsic time-scale controls',operation='intrinsic_time_scale_paired_R3',
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=source,private_patch_path=str(patch),private_patch_input=patch_spec,
            bundle_assembly=dict(kind='private_base_plus_small_reviewed_human_head_patch_v1',base_sha256=sha(private),final_sha256=sha(bundle),patch_sha256=sha(patch),
                assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py'),patch_assembler_sha256=sha(ROOT/'tools/native_aware_payload.py')),
            source_publication_policy=publication_policy(),source_manifest_sha256=source_sha,
            evidence_origin_manifest=str(portable/'human_evidence/manifest.json'),qualified_parent_input_design=prior,
            time_scale_registration=bind(DESIGN),time_scale_design=design['jobs'][name],
            time_scale_CPU_reference=dict(relative_directory='validation_evidence/time_scale',manifest_sha256=sha(CPU_REFERENCE/'report.json')),
            native_plan=s['plan'],native_execution=BACKEND,required_GPU_workers=2,
            current_Wang_time_scale_v29=True,current_native_aware_coupling_v29=False,recurrent_fitting=True,
            snn_training=False,human_data_uploaded=False,human_fitting=False,human_supervised_connector=True,
            wall_seconds=43200,software_notebook_cap_seconds=None,
            prior_gpu_wall_seconds=history['accounts'][account]['used_seconds'],prior_gpu_attempts=deepcopy(history['accounts'][account]['attempts']),retained_cost_snapshot=bind(prior_costs),
            no_automatic_retry=False,no_automatic_next_stage=True,
            expected_input_versions={t['ref'].split('/')[1]:dict(owner=t['ref'].split('/')[0],version=1) for t in (source,patch_spec)},
            hardware_quota=bind(quota),conservative_expected_run_seconds=s['quote'],changed_parameters=['excitatory_tau_ms','tau_nmda_ms'])
        actual=EvidenceCapsule(portable/'human_evidence',job['evidence_capsule']['manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
        if reconstruct_plan(job,actual)!=s['plan']:raise ValueError('Registered source/point plan differs')
        boot,execute=render(*notebook_code())
        execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.bounded_time_scale_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/time_scale"'))
        notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Full Wang time-scale sensitivity\nFixed qualified human-TRAIN K3 input connector; paired R3, all 2000 neurons/replica and 20 replicas/device. Original plus new-value CPU/CUDA gates on both physical GPUs; no new link/SNN training or raw human uploads. Not a final R10 model.'),
            nbformat.v4.new_code_cell(header(job,overlay,private,patch)+boot),nbformat.v4.new_code_cell(execute)],
            metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for cell in notebook.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        nb=directory/'time_scale.ipynb';nbformat.write(notebook,nb)
        if nb.stat().st_size>=950000:raise ValueError('Notebook source exceeds platform size')
        job['notebook_sha256']=sha(nb);write_json(directory/'job-spec.json',job)
        write_json(directory/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=nb.name,language='python',kernel_type='notebook',
            is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[source['ref'],patch_spec['ref']],kernel_sources=[],competition_sources=[],
            machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',stage='research_qualified_head_Wang_time_scale',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),registration=bind(DESIGN),source_bundle=bind(bundle),
        canonical_batches=[len(s['plan']['batches']) for s in specs],planned_native_paths=1620,required_bytes=required,free_before_bytes=free,
        published_forecast_bytes=published,collector_forecast_bytes=collectors,weights_forecast_bytes=weights,save_reserve_bytes=512*1024**2,
        isolated_imports=True,new_jobs=0,new_human_fits=0,goal_complete=False,process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.stamp,a.quota)))
