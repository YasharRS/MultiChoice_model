"""Prepare six private fixed-head input-gain controls; never submit or fit."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,copy,hashlib,json,math,shutil,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json
from tools.build_shared_variability_jobs import checked_reference,REFERENCE,PHASE
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.build_human_head_contrast_jobs import stored,header
from tools.human_head_payload import with_heads_file
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.native_source_storage import render,publication_policy
from tools.native_precision_inventory import ADDITIONS
from tools.native_precision_source import derive_gpu
from bridge.drive_time_capsule import DriveTimeEvidenceCapsule
from behavioral.research.native_precision_plan import reconstruct_plan,BACKEND


def binding(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


COMPLETED_RUN='20261031t201300z-drive-matched-20261102t200229z'


def previous_same_account(spec):
    path=ROOT/'dist/kaggle_parallel_vision'/COMPLETED_RUN/'jobs_manifest.json'
    jobs=read(path)['jobs']
    old=next((j for j in jobs if j['account']==spec['account'] and j['tasks']==[spec['task']]),None)
    if old is None:return None
    if old['profile']!=spec['profile']:raise ValueError('Isolated account profile changed')
    return old


def owned_base_spec(spec,private):
    digest=sha(private)
    jobs=read(ROOT/'dist/kaggle_parallel_vision'/COMPLETED_RUN/'jobs_manifest.json')['jobs']
    for old in jobs:
        source=old['bundle_input']
        if (old['account']==spec['account'] and old['profile']==spec['profile']
                and source['sha256']==digest and source['ref'].split('/')[0]==spec['account']):
            return copy.deepcopy(source),False
    return dict(ref=spec['account']+'/wang-precision-base-'+spec['task'][0]+'c-'+digest[:12],
                file_name='wang_source.bin',version=1,sha256=digest,is_private=True),True


def quote_required_seconds(spec):
    old=previous_same_account(spec)
    if old is None:
        choices=[j for j in read(ROOT/'dist/kaggle_parallel_vision'/COMPLETED_RUN/'jobs_manifest.json')['jobs'] if j['tasks']==[spec['task']]]
        old=max(choices,key=lambda j:len(j['native_plan']['batches']))
    inv=read(ROOT.parent/'work/kaggle_parallel_vision'/COMPLETED_RUN/'artifact_inventory'/(old['job']+'.json'))
    row=next(f for f in inv['files'] if f['name']=='human_outputs/report.json')
    if sha(row['local_path'])!=row['sha256']:raise ValueError('Actual prior timing evidence changed')
    seconds=read(row['local_path'])['wall_seconds']
    # Same compilation/validation, no more integration steps per batch.
    factor=max(1.,spec['canonical_batches']/len(old['native_plan']['batches']))
    return seconds*factor+300.


def actual_history(account):
    seal=read(ROOT/'research/DRIVE_MATCHED_NATIVE_REVIEW_20261102.json');ref=seal['account_costs']
    if binding(ref['path'])!=ref:raise ValueError('Retained account ledger changed')
    ledger=read(ref['path'])
    if ledger['account_cap_seconds'] is not None:raise ValueError('Removed contractual cap must not be reintroduced')
    return ledger['accounts'][account],ref


def packages(parent,anchor,human):
    with zipfile.ZipFile(parent['bundle_path']) as z:old=read_zip_manifest(z);sizes={i.filename:i.file_size for i in z.infolist()}
    private=Path(parent['pilot_base_bundle_path'])
    if sha(private)!=parent['pilot_base_bundle_sha256']:raise ValueError('Immutable private base changed')
    with zipfile.ZipFile(private) as z:base=read_zip_manifest(z)
    if derive_gpu((ROOT/'behavioral/research/human_bridge_gpu.py').read_bytes())!=(ROOT/'behavioral/research/native_precision_gpu.py').read_bytes():raise ValueError('Neuronal native functions changed')
    extra={n:(ROOT/n).read_bytes() for n in ADDITIONS}
    if set(extra)&set(old['files']):raise ValueError('Do not replace original runtime source')
    extra['input_anchor/activity.npz']=Path(anchor['local_path']).read_bytes()
    for p in sorted(human.rglob('*')):
        if p.is_file():extra['human_evidence/'+p.relative_to(human).as_posix()]=p.read_bytes()
    with zipfile.ZipFile(parent['bundle_path']) as z:delta={n:z.read(n) for n,d in old['files'].items() if base['files'].get(n)!=d}
    delta.update(extra)
    files=dict(old['files'],**{n:hashlib.sha256(v).hexdigest() for n,v in extra.items()})
    source=dict(old,files=files,retained_runtime_sha256=old['files'],
        retained_neuronal_sha256={n:d for n,d in old['files'].items() if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in old['files'].items() if n.startswith('evidence_inputs/')},
        verified_parent_bundle_sha256=parent['bundle_sha256'],overlay_base_sha256=sha(private),
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
        raw_human_records_included=False,human_response_targets_included=False,human_supervision_used=True,
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=True,
        overlay_scope='Fixed-parameter source TRAIN precision extension; exact frozen heads/gains/q95/SNN/Wang/readout and old actual anchor. Only two additional rotated reference streams, no raw human rows or targets.')
    pm=dict(schema='qualified_private_code_head_patch_v1',package_role='qualified_code_and_human_heads_overlay_v1',
        files={n:hashlib.sha256(v).hexdigest() for n,v in delta.items()},contains_human_data=False,
        human_outcomes_included=False,contains_vision_weights=False,human_supervision_used=True,
        raw_human_records_included=False,human_response_targets_included=False)
    patch=stored(dict(delta,**{'source_manifest.json':json.dumps(pm,sort_keys=True,separators=(',',':')).encode()}))
    rawmanifest=json.dumps(source,sort_keys=True,separators=(',',':')).encode()
    sizes.update({n:len(v) for n,v in extra.items()});sizes['source_manifest.json']=len(rawmanifest)
    source_bytes=sum(v+76+2*len(n.encode()) for n,v in sizes.items())+22
    portable_bytes=sum(v for n,v in sizes.items() if not n.startswith('wheelhouse/'))
    return patch,dict(source_manifest=source,replacements_base64={}),private,source_bytes,portable_bytes,hashlib.sha256(rawmanifest).hexdigest()


def build(stamp,quota):
    if len(stamp)!=16 or any(c not in '0123456789tz' for c in stamp):raise ValueError('Explicit fresh UTC stamp required')
    local=ROOT.parent/'work/pooled_human_fit_20261101';prepath=local/'native_precision_inputs_01/preparation.json';pre=read(prepath)
    regpath=ROOT/'research/NATIVE_PRECISION_R3_DESIGN_20261103.json';reg=read(regpath)
    resolution=ROOT/'research/BIOLOGICAL_MODEL_SCOPE_RESOLUTION_20261102.json'
    if read(resolution)['status']!='resolved_external_numerical_fit_allowed_vision_RSTDP_retained':raise ValueError('Current external fitting scope unresolved')
    if pre['status']!='verified_not_uploaded_not_submitted' or binding(pre['design']['path'])!=pre['design']:raise ValueError('Exact prepared input proof required')
    quota=Path(quota).resolve();qs=read(quota);plans=pre['plans']
    if len(plans)!=6 or len({x['account'] for x in plans})!=6:raise ValueError('Exact six-account plan required')
    for p in plans:
        q=qs[p['account']]
        if q['profile']!=p['profile'] or q['status']!='available' or q.get('remaining_hours') is None or q['remaining_hours']*3600<quote_required_seconds(p) or not 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()<1800:raise ValueError('Fresh actual GPU allowance must cover conservative expected run plus save reserve')
        if binding(p['plan']['path'])!=p['plan']:raise ValueError('Registered source/slot plan changed')
    parents={t:checked_reference(t) for t in ('3class','4class')};packs={};fixed={}
    for task,(parent,_,_,_,anchor,_,_) in parents.items():
        packs[task]=packages(parent,anchor,Path(pre['tasks'][task]['capsule_manifest']['path']).parent)
        inv=read(ROOT.parent/'work/kaggle_parallel_vision'/REFERENCE/'artifact_inventory'/(parent['job']+'.json'))
        fixed[task]=sum(x['downloaded_bytes'] for x in inv['files'] if '/batches/' not in x['name'] and x['name']!='human_pilot_outputs.zip' and not x['name'].startswith('wang_code/'))
    # Published code inputs are no longer duplicated per account; actual
    # scientific artifacts/ZIP/telemetry still use the conservative2.5 multiplier.
    published=int(sum(fixed[p['task']]+2.5*p['canonical_batches']*p['publication_max_batch_bytes']+1024**2 for p in plans))
    prepared=sum(len(p[0])+p[3]+p[4] for p in packs.values())+8*1024**2
    local_review=sum(p[4] for p in packs.values())+40*1024**2
    reserve=512*1024**2;weights=2*18*1024**2;needed=prepared+published+local_review+weights+reserve
    free=shutil.disk_usage(ROOT.anchor).free
    if free<needed:raise OSError(f'All six inputs/scientific outputs/collection/frozenweights/save reserve need{needed}bytes; available{free}')
    run=PHASE+'-native-precision-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite an immutable preparation/submission')
    target.mkdir(parents=True);work.mkdir(parents=True);compiled={};sourceproofs={}
    for task,pack in packs.items():
        patch,overlay,private,forecast,_,manifest_sha=pack;patch_path=target/('patch_'+task+'.bin');patch_path.write_bytes(patch);bundle=target/('source_'+task+'.zip')
        with_heads_file(private,sha(private),overlay,patch_path,sha(patch_path),bundle)
        if bundle.stat().st_size!=forecast:raise ValueError('Exact stored-source size forecast differs')
        portable=work/('portable_'+task);portable.mkdir()
        with zipfile.ZipFile(bundle) as z:
            for name in z.namelist():
                if name.startswith('wheelhouse/'):continue
                path=(portable/name).resolve()
                if not path.is_relative_to(portable.resolve()):raise ValueError('Unsafe portable source member')
                path.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
                if name!='source_manifest.json' and sha(path)!=overlay['source_manifest']['files'][name]:raise ValueError('Portable source differs')
        code="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('behavioral.research.native_precision_gpu','behavioral.research.native_precision_plan','bridge.drive_time_capsule')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('NATIVE_PRECISION_ISOLATED_PASS')"
        result=subprocess.run([sys.executable,'-I','-c',code,str(portable)],capture_output=True,text=True,timeout=60,cwd=portable);(work/(task+'_isolated_import.log')).write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode or 'NATIVE_PRECISION_ISOLATED_PASS' not in result.stdout:raise RuntimeError(result.stderr)
        sourceproofs[task]=dict(bundle=binding(bundle),manifest_sha256=manifest_sha,parent_neuronal_files_preserved=True,isolated_imports=True,local_portable_wheels_not_extracted=True)
        compiled[task]=bundle,patch_path,overlay,private,manifest_sha
    jobs=[]
    for spec in plans:
        task,account,profile=spec['task'],spec['account'],spec['profile'];parent,_,_,policy,anchor,_,lock=parents[task]
        plan=read(spec['plan']['path']);bundle,patch,overlay,private,manifest_sha=compiled[task]
        caproot=Path(pre['tasks'][task]['capsule_manifest']['path']).parent;cap=DriveTimeEvidenceCapsule(caproot,sha(caproot/'manifest.json'),task,parent['expected_checkpoint_sha256'][task])
        name='wang-pr-'+task[0]+'c-'+spec['gain_rule'].replace('mean_matched','m').replace('original','o')+'-r'+str(spec['repeat'])+'-'+account;folder=target/name;folder.mkdir();j=copy.deepcopy(parent)
        for key in ('notebook_sha256','evaluation_shard_index','evaluation_shard_count'):j.pop(key,None)
        base_spec,clone_base=owned_base_spec(spec,private)
        history,cost_snapshot=actual_history(account)
        if base_spec['sha256']!=sha(private):raise ValueError('Existing shared private base identity differs')
        patch_spec=dict(ref=account+'/wang-precision-patch-'+task[0]+'c-'+sha(patch)[:12],file_name='wang_patch.bin',version=1,sha256=sha(patch),is_private=True)
        j.update(job=name,account=account,profile=profile,directory=str(folder),kernel_slug=account+'/'+name+'-'+stamp,run_id=run,
            stage='research_fixed_parameter_native_precision',comparison_stage=plan['stage'],pilot_stage=plan['stage'],family='Fixed R-STDP vision / human-TRAIN connector / full2000-neuron Wang',operation='ownTRAIN_fixed_parameter_R3_precision',
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=base_spec,private_patch_path=str(patch),private_patch_input=patch_spec,
            bundle_assembly=dict(kind='private_base_plus_small_reviewed_patch_v1',base_sha256=sha(private),final_sha256=sha(bundle),patch_sha256=sha(patch),assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py'),patch_assembler_sha256=sha(ROOT/'tools/human_head_payload.py')),
            source_publication_policy=publication_policy(),source_manifest_sha256=manifest_sha,
            evidence_capsule=dict(relative_directory='human_evidence',manifest_sha256=sha(caproot/'manifest.json')),evidence_origin_manifest=str(caproot/'manifest.json'),evidence_origin_manifest_sha256=sha(caproot/'manifest.json'),
            native_plan=plan,native_execution=BACKEND,required_GPU_workers=2,native_seed=2026110201,stimulus_envelope_ms=1050,
            reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
            baseline_anchor={k:v for k,v in anchor.items() if k!='local_path'},human_bridge_registration=binding(regpath),human_bridge_design=reg,
            current_trained_R10=False,current_human_bridge_R1=False,current_drive_time_connector_TRAIN_pilot=False,current_drive_matched_input_control=False,current_native_precision_R3=True,precision_repeat=spec['repeat'],precision_gain_rule=spec['gain_rule'],base_input_clone_required=clone_base,
            recurrent_fitting=False,snn_training=False,human_data_uploaded=False,human_fitting=False,human_supervised_connector=True,
            raw_human_records_included=False,wall_seconds=43200,prior_gpu_wall_seconds=history['used_seconds'],prior_gpu_attempts=copy.deepcopy(history['attempts']),retained_cost_snapshot=cost_snapshot,no_automatic_retry=False,no_automatic_next_stage=True,software_notebook_cap_seconds=None,
            expected_input_versions={s['ref'].split('/')[1]:dict(owner=s['ref'].split('/')[0],version=1) for s in (base_spec,patch_spec)},
            decision_readout=policy,deployment_lock=str(lock),deployment_lock_sha256=sha(lock),evaluation_lock_sha256=sha(lock),hardware_quota=binding(quota),conservative_expected_run_seconds=quote_required_seconds(spec),precision_input_preparation=binding(prepath),
            changed_parameters=[],fixed_gain_by_context=plan['calibrated_gain_by_context'],varied_intrinsic_dimensions=[],varied_sensory_dimensions=[],new_unique_intrinsic_parameter_points=0)
        if reconstruct_plan(j,cap)!=plan:raise ValueError('Head/image/noise/slot plan differs')
        boot,execute=notebook_code();boot,execute=render(boot,execute)
        execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.native_precision_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Fixed-parameter TRAIN native sampling precision\nFrozen R-STDP SNN, human connector and full2000-neuron Wang. Generate ONLY cached-reference repeat1/2 streams; reuse R1 unchanged. No new parameter point, human rows/targets or R10 claim. Actual CPU-CUDA/raw-anchor/two-device gates and full preservation required.'),nbformat.v4.new_code_cell(header(j,overlay,private,patch)+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for c in nb.cells:
            if c.cell_type=='code':ast.parse(c.source)
        path=folder/'native_precision.ipynb';nbformat.write(nb,path)
        if path.stat().st_size>=950000:raise ValueError('Notebook source size cap')
        j['notebook_sha256']=sha(path);write_json(folder/'job-spec.json',j)
        write_json(folder/'kernel-metadata.json',dict(id=j['kernel_slug'],title=j['kernel_slug'].split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[base_spec['ref'],patch_spec['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'));jobs.append(j)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_fixed_parameter_native_precision',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),native_data_paths=1500,canonical_batches=[p['canonical_batches'] for p in plans],source_proofs=sourceproofs,registration=binding(regpath),input_preflight=binding(prepath),biological_scope=binding(resolution),publication_policy=publication_policy(),prepared_forecast_bytes=prepared,published_forecast_bytes=published,collector_forecast_bytes=local_review,weights_forecast_bytes=weights,save_reserve_bytes=reserve,required_bytes=needed,free_before_bytes=free,new_fits=0,raw_human_data_uploaded=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.stamp,a.quota)))
