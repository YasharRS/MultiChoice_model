"""Prepare six private frozen-W0 native variance jobs; never submit."""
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
from tools.build_native_precision_jobs import owned_base_spec,quote_required_seconds
from tools.background_variance_construction_payload import with_code_file,header
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.native_source_storage import render,publication_policy
from tools.background_variance_construction_inventory import ADDITIONS,fixture_members
from tools.background_variance_source import derive_worker
from tools.background_variance_construction_source import verify_source
from behavioral.research.background_variance_plan import reconstruct_plan,BACKEND
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def packages(parent,anchor):
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Frozen source changed')
    with zipfile.ZipFile(parent['bundle_path']) as z:
        old=read_zip_manifest(z);sizes={i.filename:i.file_size for i in z.infolist()}
    private=Path(parent['pilot_base_bundle_path'])
    if sha(private)!=parent['pilot_base_bundle_sha256']:raise ValueError('Private base changed')
    with zipfile.ZipFile(private) as z:base=read_zip_manifest(z)
    if derive_worker((ROOT/'behavioral/research/wang_bo_gpu_v2.py').read_bytes())!=(ROOT/'behavioral/research/background_variance_gpu.py').read_bytes():
        raise ValueError('Protected physical model hooks changed')
    extra={n:(ROOT/n).read_bytes() for n in ADDITIONS}
    extra.update({n:p.read_bytes() for n,p in fixture_members().items()})
    if set(extra)&set(old['files']):raise ValueError('Do not overwrite retained code/evidence')
    extra['input_anchor/activity.npz']=Path(anchor['local_path']).read_bytes()
    if hashlib.sha256(extra['input_anchor/activity.npz']).hexdigest()!=anchor['sha256']:raise ValueError('Old actual-input anchor changed')
    with zipfile.ZipFile(parent['bundle_path']) as z:delta={n:z.read(n) for n,d in old['files'].items() if base['files'].get(n)!=d}
    delta.update(extra);files=dict(old['files'],**{n:hashlib.sha256(v).hexdigest() for n,v in extra.items()})
    source=dict(old,files=files,retained_runtime_sha256=old['files'],
        retained_neuronal_sha256={n:d for n,d in old['files'].items() if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in old['files'].items() if n.startswith('evidence_inputs/')},
        verified_parent_bundle_sha256=parent['bundle_sha256'],overlay_base_sha256=sha(private),
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
        raw_human_records_included=False,human_response_targets_included=False,human_supervision_used=False,
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=False,
        new_native_physical_variant='Background external AMPA jumps eta and rates/eta; original differential/recurrent equations retained; new physical variant explicitly tested.',
        overlay_scope='Frozen visual W0 and input; only mean-preserving E/I background fluctuation. No raw human rows, targets or new SNN extraction.')
    patch_manifest=dict(schema='qualified_private_code_head_patch_v1',package_role='native_background_variance_overlay_v1',
        files={n:hashlib.sha256(v).hexdigest() for n,v in delta.items()},contains_human_data=False,
        human_outcomes_included=False,contains_vision_weights=False,human_supervision_used=False,
        raw_human_records_included=False,human_response_targets_included=False)
    patch=stored(dict(delta,**{'source_manifest.json':json.dumps(patch_manifest,sort_keys=True,separators=(',',':')).encode()}))
    raw=json.dumps(source,sort_keys=True,separators=(',',':')).encode()
    sizes.update({n:len(v) for n,v in extra.items()});sizes['source_manifest.json']=len(raw)
    return patch,dict(source_manifest=source,replacements_base64={}),private,sum(v+76+2*len(n.encode()) for n,v in sizes.items())+22,sum(v for n,v in sizes.items() if not n.startswith('wheelhouse/')),hashlib.sha256(raw).hexdigest()


def build(stamp,quota):
    verify_source()
    if len(stamp)!=16 or any(c not in '0123456789tz' for c in stamp):raise ValueError('Explicit fresh UTC stamp required')
    local=ROOT.parent/'work/pooled_human_fit_20261103_v29'
    prepath=local/'background_variance_inputs_01/preparation.json';pre=read(prepath)
    regpath=ROOT/'research/WANG_BACKGROUND_VARIANCE_NATIVE_DESIGN_20261103_v29.json';reg=read(regpath)
    if pre['status']!='prepared_not_uploaded_not_submitted' or bind(regpath)!=pre['design']:raise ValueError('Prospective prepared plans required')
    for name,digest in reg['source_hashes'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered input/runtime source changed')
    plans=copy.deepcopy(pre['plans']);qs=read(quota)
    if len(plans)!=6 or len({p['account'] for p in plans})!=6:raise ValueError('Six exact source-disjoint account shards required')
    initial=read(local/'initial_inputs_01/preparation.json')
    for p in plans:
        q=qs[p['account']]
        if (q['profile']!=p['profile'] or q['status']!='available' or q.get('remaining_hours') is None
                or q['remaining_hours']*3600<quote_required_seconds(p)
                or not 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()<1800):
            raise ValueError('Fresh actual quota must cover conservative measured prior timings')
        if bind(p['plan']['path'])!=p['plan']:raise ValueError('Registered source-shard plan changed')
        p['publication_max_batch_bytes']=initial['tasks'][p['task']]['publication_max_batch_bytes']+64*1024
    parents={t:checked_reference(t) for t in pre['tasks']};packs={};fixed={}
    for task,(parent,_,_,_,anchor,_,_) in parents.items():
        packs[task]=packages(parent,anchor)
        inv=read(ROOT.parent/'work/kaggle_parallel_vision'/REFERENCE/'artifact_inventory'/(parent['job']+'.json'))
        fixed[task]=sum(x['downloaded_bytes'] for x in inv['files'] if '/batches/' not in x['name'] and x['name']!='human_pilot_outputs.zip' and not x['name'].startswith('wang_code/'))
    published=int(sum(fixed[p['task']]+2.5*p['canonical_batches']*p['publication_max_batch_bytes']+3*1024**2 for p in plans))
    prepared=sum(len(p[0])+p[3]+p[4] for p in packs.values())+8*1024**2
    review=sum(p[4] for p in packs.values())+100*1024**2;reserve=512*1024**2;weights=2*18*1024**2
    needed=prepared+published+review+reserve+weights;free=shutil.disk_usage(ROOT.anchor).free
    if free<needed:raise OSError(f'Complete outputs/source/review/save forecast requires {needed} bytes, available {free}')
    repairpath=ROOT/'research/WANG_BACKGROUND_VARIANCE_CONSTRUCTION_REVIEW_20261103_v29.json';repair=read(repairpath)
    if repair['status']!='verified_same_physics_ready_for_CUDA_canaries':raise ValueError('Verified lifetime-only repair required')
    cost_binding=repair['failed_GPU_costs'];ledger=read(cost_binding['path'])
    if bind(cost_binding['path'])!=cost_binding or ledger['account_cap_seconds'] is not None:raise ValueError('All historical GPU costs and removed cap must remain')
    run=PHASE+'-wang-bgvar-construction-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite a preparation or ambiguous submission')
    target.mkdir(parents=True);work.mkdir(parents=True);compiled={};proofs={}
    for task,pack in packs.items():
        patch,overlay,private,forecast,_,manifest_sha=pack
        patch_path=target/('patch_'+task+'.bin');patch_path.write_bytes(patch);bundle=target/('source_'+task+'.zip')
        with_code_file(private,sha(private),overlay,patch_path,sha(patch_path),bundle)
        if bundle.stat().st_size!=forecast:raise ValueError('Stored immutable source size differs from forecast')
        portable=work/('portable_'+task);portable.mkdir()
        with zipfile.ZipFile(bundle) as z:
            for name in z.namelist():
                if name.startswith('wheelhouse/'):continue
                path=(portable/name).resolve()
                if not path.is_relative_to(portable.resolve()):raise ValueError('Unsafe immutable source path')
                path.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
        code="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('behavioral.research.background_variance_gpu','behavioral.research.background_variance_plan','bridge.background_variance_capsule')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('VARIANCE_ISOLATED_PASS')"
        checked=subprocess.run([sys.executable,'-I','-c',code,str(portable)],cwd=portable,capture_output=True,text=True,timeout=60)
        (work/(task+'_isolated_import.log')).write_text(checked.stdout+checked.stderr,encoding='utf-8')
        if checked.returncode or 'VARIANCE_ISOLATED_PASS' not in checked.stdout:raise RuntimeError(checked.stderr)
        compiled[task]=bundle,patch_path,overlay,private,manifest_sha
        proofs[task]=dict(bundle=bind(bundle),manifest_sha256=manifest_sha,isolated_imports=True,old_neuronal_sensory_bytes_preserved=True,new_background_physics_explicit=True)
    jobs=[]
    for p in plans:
        task,account,profile=p['task'],p['account'],p['profile'];parent,_,_,policy,anchor,_,lock=parents[task]
        bundle,patch,overlay,private,manifest_sha=compiled[task];plan=read(p['plan']['path'])
        name='wang-bgvar-'+task[0]+'c-s'+str(p['shard_index'])+'-'+account;folder=target/name;folder.mkdir();j=copy.deepcopy(parent)
        for key in ('notebook_sha256','evaluation_shard_index','evaluation_shard_count'):j.pop(key,None)
        base,clone=owned_base_spec(p,private)
        patch_spec=dict(ref=account+'/wang-bgvar-patch-'+task[0]+'c-'+sha(patch)[:12],file_name='wang_patch.bin',version=1,sha256=sha(patch),is_private=True)
        history=ledger['accounts'][account]
        j.update(job=name,account=account,profile=profile,directory=str(folder),kernel_slug=account+'/'+name+'-'+stamp,run_id=run,
            stage='research_native_background_variance_R3',comparison_stage=plan['stage'],pilot_stage=plan['stage'],operation='native_background_variance_R3',
            family='Frozen R-STDP/visual W0 / full2000 Wang mean-preserving background variance',
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=base,private_patch_path=str(patch),private_patch_input=patch_spec,
            bundle_assembly=dict(kind='private_base_plus_small_reviewed_patch_v1',base_sha256=sha(private),final_sha256=sha(bundle),patch_sha256=sha(patch),assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py'),patch_assembler_sha256=sha(ROOT/'tools/background_variance_construction_payload.py')),
            source_publication_policy=publication_policy(),source_manifest_sha256=manifest_sha,
            native_plan=plan,native_execution=BACKEND,required_GPU_workers=2,native_seed=2026110201,stimulus_envelope_ms=1050,
            circuit_variant='background_variance_runtime_v1',reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
            baseline_anchor={k:v for k,v in anchor.items() if k!='local_path'},variance_registration=bind(regpath),variance_design=reg,
            current_trained_R10=False,current_background_variance_v29=True,current_Wang_BO_initial_v29=False,
            base_input_clone_required=clone,recurrent_fitting=True,snn_training=False,human_data_uploaded=False,human_fitting=False,human_supervised_connector=False,raw_human_records_included=False,
            varied_intrinsic_dimensions=['background_jump_scale'],varied_sensory_dimensions=[],
            wall_seconds=43200,platform_notebook_limit_seconds=43200,prior_gpu_wall_seconds=history['used_seconds'],prior_gpu_attempts=history['attempts'],retained_cost_snapshot=cost_binding,technical_repair=bind(repairpath),
            no_automatic_retry=False,no_automatic_next_stage=True,software_notebook_cap_seconds=None,
            expected_input_versions={s['ref'].split('/')[1]:dict(owner=s['ref'].split('/')[0],version=1) for s in (base,patch_spec)},
            decision_readout=policy,deployment_lock=str(lock),deployment_lock_sha256=sha(lock),evaluation_lock_sha256=sha(lock))
        capref=pre['tasks'][task]['capsule_manifest'];cap=FrozenCaseEvidenceCapsule(Path(capref['path']).parent,capref['sha256'],task,parent['expected_checkpoint_sha256'][task])
        if reconstruct_plan(j,cap)!=plan:raise ValueError('Assembled plan changed')
        boot,execute=notebook_code();boot,execute=render(boot,execute)
        execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.background_variance_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/background_variance"'))
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Full Wang: mean-preserving background variance\nFrozen SNN/visual TRAIN-only connector. Change AMPA jump and native rate inversely; full2000 neurons/20replicas/device. Actual CPU-CUDA/old-anchor/two-device gates; paired R3 on original balanced noisy-image pilot. No human rows/targets or behavioral-fit claim.'),nbformat.v4.new_code_cell(header(j,overlay,private,patch)+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for cell in nb.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        path=folder/'background_variance.ipynb';nbformat.write(nb,path)
        if path.stat().st_size>=950000:raise ValueError('Notebook source size exceeds API limit')
        j['notebook_sha256']=sha(path);write_json(folder/'job-spec.json',j)
        write_json(folder/'kernel-metadata.json',dict(id=j['kernel_slug'],title=j['kernel_slug'].split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[base['ref'],patch_spec['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'));jobs.append(j)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_native_background_variance_R3',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),native_data_paths=2520,canonical_batches=[p['canonical_batches'] for p in plans],source_proofs=proofs,registration=bind(regpath),input_preparation=bind(prepath),publication_policy=publication_policy(),prepared_forecast_bytes=prepared,published_forecast_bytes=published,collector_forecast_bytes=review,weights_forecast_bytes=weights,save_reserve_bytes=reserve,required_bytes=needed,free_before_bytes=free,new_fits=0,raw_human_data_uploaded=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();r=build(a.stamp,a.quota);print(json.dumps({k:r[k] for k in ('status','run_id','jobs','state','required_bytes','free_before_bytes')}))
