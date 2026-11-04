"""Prepare one qualified N120 image pilot with the exact protected K3 head."""
from pathlib import Path
from datetime import datetime,timezone
from copy import deepcopy
import argparse,ast,base64,json,lzma,os,shutil,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.protected_kinetic_api import BASE,REG,read,bind,sha
from tools.kaggle_parallel_vision import write_json
from tools.build_protected_kinetic_jobs import portable_fixtures
from tools.build_nmda_charge_image_jobs import BOOT
from tools.prepare_protected_kinetic_image_scope import OLD3
from tools.protected_kinetic_image_source import derive,derive_validation,derive_collector
from behavioral.research.protected_kinetic_image_plan import make_plan,load_capsule,BACKEND,POINT
from bridge.synaptic_image_capsule import batch_input
from decision.config import WangConfig

DESIGN=ROOT/'research/PROTECTED_KINETIC_IMAGE_DESIGN_20261104_v30.json'
NOMINAL=ROOT.parent/'work/kaggle_parallel_vision/goal30-protected-kinetics-20261104t170500z/verified_nominal_01.json'


def build(stamp,quota):
    tick,cpu=time.monotonic(),time.process_time();nominal=read(NOMINAL)
    if nominal['status']!='verified' or nominal['new_native_control_paths']!=160:
        raise ValueError('Complete independently verified nominal bank required')
    from decision.synaptic_precision import SynapticCircuit
    qualified=[c for j in nominal['jobs'] if j['task']=='3class' for c in j['cases'] if c['nominal_control_eligible']]
    if len(qualified)!=1 or qualified[0]['parameters']!=SynapticCircuit(**POINT['changed']).to_dict():
        raise ValueError('Only independently qualified N120 may advance')
    scope_path=BASE/'protected_kinetic_paired_image_scope_01.json';scope=read(scope_path)['tasks']['3class']
    parent=read(ROOT/'dist/kaggle_parallel_vision'/OLD3/'jobs_manifest.json')['jobs'][0]
    if bind(parent['evidence_origin_manifest'])!=scope['original_capsule']:
        raise ValueError('Exact protected-head source changed')
    for spec in (scope['cached_native_bank'],scope['cached_reference_endpoints']):
        if bind(spec['path'])!=spec:raise ValueError('Paired cached reference changed')
    q=read(quota)['yshahir'];age=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()
    if q['status']!='available' or q['profile']!='yshahir' or q['remaining_hours']<1.5 or not 0<=age<600:
        raise ValueError('Fresh exact account quota with conservative90minute allowance required')
    for name,fn in [('behavioral/research/protected_kinetic_image_gpu.py',derive),
                    ('behavioral/research/protected_kinetic_image_validation.py',derive_validation),
                    ('tools/collect_protected_kinetic_images.py',derive_collector)]:
        if (ROOT/name).read_bytes()!=fn(ROOT):raise ValueError('Retained native implementation/verifier derivation differs')
    run='goal30-protected-N120-images-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists() or DESIGN.exists():raise FileExistsError('Preserve every prospective native preparation')
    target.mkdir(parents=True);work.mkdir(parents=True);source=work/'source_portable';source.mkdir()
    for folder in ('decision','bridge','behavioral'):
        for p in (ROOT/folder).rglob('*.py'):
            dest=source/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    portable=Path(parent['evidence_origin_manifest']).parent.parent
    for folder in ('human_evidence','evidence_inputs'):
        for p in (portable/folder).rglob('*'):
            if p.is_file():
                if p.suffix not in ('.json','.npy','.npz'):raise ValueError('Only frozen model/evidence files may upload')
                dest=source/p.relative_to(portable);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    c=read(source/'human_evidence/manifest.json')
    if c['raw_human_records_included'] or c['human_response_targets_included']:
        raise ValueError('Raw human rows/targets must remain local')
    cpu_path,review_path,index_path=portable_fixtures(source/'validation_evidence/protected_kinetics')
    anchor=parent['baseline_anchor'];pa=portable/anchor['relative_path']
    if sha(pa)!=anchor['sha256']:raise ValueError('Preserved default actual-image anchor differs')
    dest=source/anchor['relative_path'];dest.parent.mkdir(parents=True);shutil.copyfile(pa,dest)
    origin=source/'human_evidence/manifest.json'
    cap=load_capsule(origin.parent,sha(origin),'3class',parent['expected_checkpoint_sha256']['3class'])
    plan=make_plan(parent['native_plan'],scope['paired_paths']);cfg=WangConfig(3,batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
    for b in plan['batches']:
        e,g,slots,p,s,a=batch_input(cap,b,cfg)
        if b['index']>=3 and a['spec']['mapping_sha256']!=scope['actual_output_head_sha256']:
            raise ValueError('Wrong human-trained output head in candidate path')
        if b['index']>=3 and p.to_dict()!=SynapticCircuit(**POINT['changed']).to_dict():raise ValueError('Wrong native physical point')
    files={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}
    write_json(source/'source_manifest.json',dict(schema='private_exact_protected_kinetic_image_source_v30',files=files,
        contains_human_data=False,human_outcomes_included=False,human_response_targets_included=False,contains_vision_weights=False,
        raw_human_records_included=False,contains_frozen_human_trained_heads=True,fixed_SNN_and_connector=True))
    bundle=target/'source.zip'
    with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(source.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(source).as_posix())
    required=4*bundle.stat().st_size+(len(plan['batches'])+8)*4*1024**2+512*1024**2
    free=shutil.disk_usage(work).free
    if free<required:raise OSError('Full code/rawmodels/trajectories/readbacks andsaveforecast do notfit')
    account='yshahir';name='wang-N120-3c';directory=target/name;directory.mkdir();job=deepcopy(parent)
    for n in list(job):
        if n.startswith('current_') or n in ('notebook_sha256','private_patch_input','private_patch_path','bundle_assembly','pilot_base_bundle_path','pilot_base_bundle_sha256'):
            job.pop(n,None)
    spec=dict(parent_plan=parent['native_plan'],paired_paths=scope['paired_paths'])
    job.update(job=name,account=account,profile=account,directory=str(directory),kernel_slug=account+'/'+name.lower()+'-'+stamp,
        run_id=run,round_id='20261031t201300z',stage='research_exact_protected_kinetic_image_v30',
        family='K3 exact protectedhead9506: NMDA120 vs cached100; paired actualR3, full2000 neurons',
        operation='qualified_exact_protected_kinetic_image_pilot',bundle_path=str(bundle),bundle_sha256=sha(bundle),
        bundle_input=dict(ref=account+'/wang-n120-src-'+sha(bundle)[:12],file_name='kinetic_image_source.bin',sha256=sha(bundle),is_private=True,version=1),
        gpu_required=True,requested_machine_shape='NvidiaTeslaT4',required_GPU_workers=2,current_protected_kinetic_image_v30=True,
        native_execution=BACKEND,native_plan=plan,native_seed=2026110201,recurrent_fitting=True,circuit_variant='exact_protected_kinetic_runtime_v30',
        changed_parameters={'tau_nmda_ms':120.},snn_training=False,human_fitting=False,human_data_uploaded=False,human_supervised_connector=True,
        protected_kinetic_image_design=spec,independent_nominal_bank=bind(NOMINAL),paired_scope=bind(scope_path),
        evidence_origin_manifest=parent['evidence_origin_manifest'],evidence_capsule=dict(relative_directory='human_evidence',manifest_sha256=sha(origin)),
        synaptic_CPU_reference=dict(relative_directory='validation_evidence/protected_kinetics',manifest_sha256=sha(cpu_path)),
        CPU_portable_index_sha256=sha(index_path),stimulus_envelope_ms=1050.,wall_seconds=43200,software_notebook_cap_seconds=None,
        no_automatic_retry=False,no_automatic_next_stage=True,expected_version_number=1)
    job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
    boot=BOOT.replace('behavioral.research.nmda_charge_image_gpu','behavioral.research.protected_kinetic_image_gpu').replace('validation_evidence/nmda_charge','validation_evidence/protected_kinetics')
    encoded=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
    body=boot.replace('JOB_LITERAL',repr(encoded));ast.parse(body)
    nb=directory/'native_images.ipynb'
    write_json(nb,dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
        cells=[dict(cell_type='markdown',metadata={},source='# Qualified NMDA120: exact protected three-choice image pilot\nFrozen SNN/head9506/input/readout.405actual paired ownTRAIN paths; no rawhuman upload or fit claim.'),dict(cell_type='code',metadata={},source=body,execution_count=None,outputs=[])]))
    job['notebook_sha256']=sha(nb)
    meta=read(Path(parent['directory'])/'kernel-metadata.json')
    meta.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=nb.name,is_private=True,enable_gpu=True,enable_tpu=False,
                enable_internet=True,dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4')
    write_json(directory/'kernel-metadata.json',meta);write_json(directory/'job-spec.json',job)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',stage=job['stage'],jobs=[job]))
    design=dict(schema='prospective_qualified_exact_protected_kinetic_image_study_v30',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='registered_before_new_native_image_measurements',registration=bind(REG),nominal_bank=bind(NOMINAL),paired_scope=bind(scope_path),jobs={name:spec},
        primary='Only measured nominal-qualified K3N120 on exacthead9506. All405paired source0ownTRAIN paths; frozen input/q95/readout; no K4failedpoint promotion.',
        selection='Actual native choice/bias/tie/timeout guards before matched observers andoriginalJ. No heldresponses or thresholdrescue. Not a finalidentity/R10.',
        previous_reference_endpoints=scope['cached_reference_endpoints'],prior_GPU_costs=bind(BASE/'account_costs_after_protected_kinetic_nominal_01.json'),
        new_SNN_training=False,new_connector_training=False,raw_human_records_uploaded=False,human_targets_uploaded=False,planned_new_native_paths=405,
        source_sha256={n:sha(ROOT/n) for n in ['tools/build_protected_kinetic_image_job.py','tools/protected_kinetic_image_source.py','behavioral/research/protected_kinetic_image_plan.py','behavioral/research/protected_kinetic_image_gpu.py','tools/collect_protected_kinetic_images.py']},
        no_best_promotion=True,human_fit_accepted=False,goal_complete=False)
    write_json(DESIGN,design)
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),state=str(work/'deployment.json'),registration=bind(DESIGN),
        source_bundle=bind(bundle),portable_source=str(source),input_weight_backup_root=str(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'),
        planned_new_native_paths=405,canonical_batches=len(plan['batches']),storage_required_bytes=required,free_before_bytes=free,save_reserve_bytes=512*1024**2,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_human_fits=0,human_fit_accepted=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True);a=p.parse_args()
    print(json.dumps(build(a.stamp,Path(a.quota).resolve())))
