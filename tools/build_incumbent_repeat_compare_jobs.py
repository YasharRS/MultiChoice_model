"""Prepare the locked K4 a1/a1.5 paired R3 confirmation; never submit.

Check-only creates no directories. The complete forecast includes uncompressed
portable bytes, a conservative ZIP bound, both future native banks, a temporary
128 MiB archive, any still-live precision reservation, and 512 MiB save space.
"""
from pathlib import Path
from copy import deepcopy
from datetime import datetime, timezone
import argparse, ast, base64, hashlib, json, lzma, shutil, sys, time, zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.preflight_incumbent_precision_jobs import read,bind,bound,require
from tools.build_nmda_charge_image_jobs import BOOT as ORIGINAL_BOOT
from tools.build_incumbent_repeat_jobs import remaining_precision_reservation,LIVE_PRECISION_OUTPUT_BYTES
from tools.incumbent_repeat_compare_sources import verify
from tools.review_incumbent_repeat_compare_nominal import verify_prior_nominal
from behavioral.research.incumbent_repeat_compare_contract import SOURCE_CONTRACT
from behavioral.research.incumbent_repeat_compare_plan import load_capsule,make_plan,BACKEND
from decision.protected_kinetic_validation import load_index
WORK=ROOT.parent/'work'
SCHEMA='goal34_registered_K4_t5_paired_precision_R3_confirmation'
OUTPUT_BYTES=2*80*4*1024**2
ARCHIVE_TEMP_BYTES=128*1024**2
SAVE_RESERVE_BYTES=512*1024**2
REQUIRED_SOURCES=tuple(dict.fromkeys((*SOURCE_CONTRACT,
    'tools/build_incumbent_repeat_compare_jobs.py','tools/preflight_incumbent_repeat_compare_jobs.py',
    'tools/build_incumbent_repeat_jobs.py','tools/preflight_incumbent_precision_jobs.py',
    'tools/review_K4_reference_repeat_equivalence.py','tools/collect_current_noisy_r10.py',
    'behavioral/research/current_repeat_validation.py','bridge/frozen_case_capsule.py')))
BOOT=ORIGINAL_BOOT.replace('behavioral.research.nmda_charge_image_gpu','behavioral.research.incumbent_repeat_compare_gpu').replace(
    'validation_evidence/nmda_charge','validation_evidence/protected_kinetics')


def safe_member(name):
    require(isinstance(name,str) and name and not name.startswith('/') and '\\' not in name
        and ':' not in name and all(t not in ('','.', '..') for t in name.split('/')),
        'Unsafe canonical source member')
    return name


def zip_upper_bound(member_sizes):
    """ZIP32 local/central headers plus a conservative zlib compress bound."""
    require(member_sizes and all(type(n) is str and type(v) is int and 0<=v<2**32
        for n,v in member_sizes.items()),'Explicit canonical member lengths required')
    require(len(member_sizes)<65535,'ZIP64 source requires a new size audit')
    for name in member_sizes:safe_member(name)
    return 22+sum(v+(v>>12)+(v>>14)+(v>>25)+64+128+2*len(n.encode('utf-8'))
                  for n,v in member_sizes.items())


def forecast(member_sizes,free_bytes,live_bytes):
    require(type(free_bytes) is int and free_bytes>=0 and live_bytes in (0,LIVE_PRECISION_OUTPUT_BYTES),
        'Explicit complete free/live byte accounting required')
    payload=sum(member_sizes.values()); archive=zip_upper_bound(member_sizes)
    items=dict(canonical_uncompressed_payload_bytes=payload,portable_upper_bound=payload,
        source_archive_upper_bound=archive,new_native_output_upper_bound=OUTPUT_BYTES,
        temporary_backup_archive_reserve=ARCHIVE_TEMP_BYTES,still_live_precision_output_reserve=live_bytes,
        metadata_allowance=8*1024**2,save_reserve_bytes=SAVE_RESERVE_BYTES)
    keys=('portable_upper_bound','source_archive_upper_bound','new_native_output_upper_bound',
          'temporary_backup_archive_reserve','still_live_precision_output_reserve','metadata_allowance','save_reserve_bytes')
    items.update(required_bytes=sum(items[k] for k in keys),free_bytes=free_bytes,
        compression_ratio_assumed=False,source_member_count=len(member_sizes))
    items.update(fits=free_bytes>=items['required_bytes'],deficit_bytes=max(0,items['required_bytes']-free_bytes))
    return items


def checked_measurement(spec,*,variance):
    score=bound(spec)
    expected='goal34_incumbent_precision_actual_native_ownTRAIN_objective_v1' if variance else 'goal33_class_shared_actual_native_ownTRAIN_objective_v33'
    require(score.get('schema')==expected and score.get('status')=='valid' and score['task']=='4class'
        and score['context']=='source_0' and score['held_human_outcomes_read'] is False,
        'Exact independently qualified ownTRAIN measurement required')
    if variance:require(score['parameters']=={'sensory_event_scale':1.5},'Only the measured a1.5 condition')
    bank=bound(score['native_bank']);require(bank['status']=='verified','Complete verified native parent required')
    entry=next(e for e in bank['candidates'] if e['task']=='4class' and e['parameter_key']==score['parameter_key'])
    manifest=bound(bank['jobs_manifest']);job=next(j for j in manifest['jobs'] if j['job']==entry['job'])
    proof=next(p for p in bank['jobs'] if p['job']==job['job']);inv=bound(proof['inventory'])
    require(proof['status']=='verified' and inv['backup_complete'] and inv['version_number']==1
        and inv['ref']==job['kernel_slug'],'Full exact-parent published outputs required')
    phase='goal34_fixed_incumbent_precision_actual_R1' if variance else 'class_shared_coupling_actual_native_R1'
    batch=next(b for b in job['native_plan']['batches'] if b['phase']==phase)
    name=f"human_outputs/batches/batch_{batch['index']:04d}/activity.npz"
    item=next(f for f in inv['files'] if f['name']==name)
    require(bind(item['local_path'])['sha256']==item['sha256'],'Actual measured R0 raw fixture differs')
    relative='validation_evidence/incumbent_repeat_compare/4class_variance_R0.npz' if variance else 'validation_evidence/incumbent_repeat/4class_current_R0.npz'
    anchor=dict(relative_path=relative,sha256=item['sha256'],ref=job['kernel_slug'],version=1,batch=batch['index'])
    return score,job,entry,batch,anchor,Path(item['local_path'])


def inputs(registration,quota):
    reg=read(registration);q=read(quota);derived=verify(ROOT)
    require(derived.get('source_adapters_complete') is True,'Comparative source adapters are incomplete')
    require(reg['schema']==SCHEMA and reg['task']=='4class' and reg['context']=='source_0'
        and reg['repeats']==[1,2] and reg['amplitudes']==[1.,1.5]
        and reg['accounts']=={'1':'yasharrshahir','2':'yshahir'} and reg['observer_fitting'] is False
        and reg['held_human_outcomes_used'] is False,'Exact prospectively registered paired comparison required')
    require(set(REQUIRED_SOURCES).issubset(reg['source_sha256']) and reg['prior_costs'],
        'Complete source and prior-cost bindings required')
    for n,h in reg['source_sha256'].items():require(bind(ROOT/n)['sha256']==h,'Registered source changed: '+n)
    for spec in reg['prior_costs']:bound(spec)
    for account in reg['accounts'].values():
        value=q[account];profile='personal' if account=='yasharrshahir' else account
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(value['checked_at'])).total_seconds()
        require(value['status']=='available' and value['profile']==profile and 0<=age<600
            and value['remaining_hours']>1.,'Fresh official quota with the exact isolated account profile required')
    static=checked_measurement(reg['parent_measurement'],variance=False)
    variant=checked_measurement(reg['variance_parent_measurement'],variance=True)
    require(variant[0]['native_bank']==reg['variance_native_bank'],'Actual a1.5 bank identity differs')
    review=bound(reg['independent_variance_review'])
    require(review['status']=='verified' and review['native_bank']==reg['variance_native_bank']
        and review['held_human_outcomes_read'] is False,'Independent a1.5 review is required')
    nominal=verify_prior_nominal(reg,expected_setting=variant[2]['candidate'],policy=variant[1]['decision_readout'])
    return reg,static,variant,nominal


def build(registration,quota,stamp,check_only=False):
    cpu,tick=time.process_time(),time.monotonic();reg,static,variant,nominal=inputs(registration,quota)
    score,parent,entry,anchor_batch,anchor,anchor_path=static
    vscore,vjob,ventry,vbatch,vanchor,vpath=variant
    bundle_parent=Path(vjob['bundle_path']);require(bind(bundle_parent)['sha256']==vjob['bundle_sha256'],'Variance source changed')
    overrides={n:ROOT/n for n in SOURCE_CONTRACT}
    overrides.update({anchor['relative_path']:anchor_path,vanchor['relative_path']:vpath})
    with zipfile.ZipFile(bundle_parent) as oldzip:
        sm=json.loads(oldzip.read('source_manifest.json'))
        require(set(oldzip.namelist())==set(sm['files'])|{'source_manifest.json'}
            and len(oldzip.namelist())==len(set(oldzip.namelist())),'Canonical parent membership changed')
        require(not any(sm.get(n) for n in ('contains_human_data','human_outcomes_included','contains_vision_weights',
            'human_response_targets_included','raw_human_records_included')),'Forbidden parent payload')
        files={n:h for n,h in sm['files'].items() if not n.startswith('wheelhouse/')}
        for n,h in files.items():
            safe_member(n)
            with oldzip.open(n) as stream:require(hashlib.file_digest(stream,'sha256').hexdigest()==h,'Parent source member differs')
        files.update({n:bind(p)['sha256'] for n,p in overrides.items()})
        for n in files:safe_member(n)
        final=dict(schema='explicit_paired_K4t5_a1_a1p5_missing_repeat_capsule_v34',files=files,
            contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
            human_response_targets_included=False,raw_human_records_included=False,
            contains_human_TRAIN_learned_class_transfer=True,connector_weights_frozen=True,
            additional_native_repetitions_only=True,retained_variance_source_sha256=vjob['bundle_sha256'])
        literal=json.dumps(final,sort_keys=True,separators=(',',':')).encode()
        sizes={n:overrides[n].stat().st_size if n in overrides else oldzip.getinfo(n).file_size for n in files}
        sizes['source_manifest.json']=len(literal)
    storage=forecast(sizes,shutil.disk_usage(WORK).free,remaining_precision_reservation(reg['live_precision_reservation']))
    if check_only:return dict(status='storage_and_source_preflight_only' if storage['fits'] else 'waiting_for_joint_storage',
        execution_ready=storage['fits'],storage=storage,new_capsules_created=0,new_native_paths=0,new_remote_submissions=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    require(storage['fits'],'Complete source/output/temporary archive and512MiB save reservation does not fit; nothing materialized')
    run='goal34-incumbent-repeat-compare-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=WORK/'kaggle_parallel_vision'/run
    require(not target.exists() and not work.exists(),'Preserve previous immutable preparation')
    target.mkdir(parents=True);work.mkdir();portable=work/'source_portable/4class';portable.mkdir(parents=True)
    write_json(work/'preparation_started.json',dict(status='preparing_not_submitted',registration=bind(registration),storage=storage))
    bundle=target/'4class-source.zip'
    with zipfile.ZipFile(bundle_parent) as oldzip,zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for n,h in sorted(files.items()):
            dest=(portable/n).resolve();require(dest.is_relative_to(portable),'Canonical destination escaped portable root')
            dest.parent.mkdir(parents=True,exist_ok=True)
            if n in overrides:shutil.copyfile(overrides[n],dest)
            else:
                with oldzip.open(n) as src,dest.open('xb') as out:shutil.copyfileobj(src,out,1024**2)
            require(bind(dest)['sha256']==h,'Assembled source changed');z.write(dest,n)
        z.writestr('source_manifest.json',literal);(portable/'source_manifest.json').write_bytes(literal)
    require(bundle.stat().st_size<=storage['source_archive_upper_bound'],'Source ZIP exceeded audited bound')
    capfile=portable/'class_shared_evidence/manifest.json';digest=bind(bundle)['sha256']
    cap=load_capsule(capfile.parent,bind(capfile)['sha256'],'4class',parent['expected_checkpoint_sha256']['4class'])
    physics=portable/vjob['synaptic_CPU_reference']['relative_directory'];load_index(physics,4)
    require(bind(physics/'report.json')['sha256']==vjob['synaptic_CPU_reference']['manifest_sha256']
        and bind(physics/'index.json')['sha256']==vjob['CPU_portable_index_sha256'],'Exact current a1.5 CPU fixture index required')
    jobs=[];designs={}
    for repeat in (1,2):
        account=reg['accounts'][str(repeat)];name=f'wang-g34rc-4c-r{repeat}';directory=target/name;directory.mkdir()
        spec=dict(static_design=dict(base_design=deepcopy(parent['class_shared_coupling_design']),repeat=repeat,
            current_anchor=dict(batch=deepcopy(anchor_batch),mapping_sha256=cap.manifest['mapping_sha256'])),
            variance_anchor=dict(batch=deepcopy(vbatch),mapping_sha256=cap.manifest['mapping_sha256']))
        plan=make_plan(cap,'4class',spec)
        require(plan['candidates']==[entry['candidate'],ventry['candidate']] and len(plan['batches'])==80,
            'Both exact measured conditions/80 canonical batches required')
        job=deepcopy(vjob)
        for n in list(job):
            if n.startswith('Ax_') or n in ('notebook_sha256','objective_registration_sha256','class_shared_coupling_design','incumbent_precision_design','precision_input_anchor'):job.pop(n,None)
        job.update(job=name,run_id=run,account=account,profile='personal' if account=='yasharrshahir' else account,
            directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,bundle_path=str(bundle),bundle_sha256=digest,
            bundle_input=dict(ref=account+'/g34-rc-src-'+digest[:12],file_name='goal34_repeat_compare_source.bin',version=1,sha256=digest,is_private=True),
            stage='research_goal34_paired_incumbent_precision_R3_confirmation',family='Fixed K4t5 a1 versus a1.5 paired additional native repetitions1/2',
            class_shared_coupling_v33=False,incumbent_precision_v34=False,incumbent_repeat_v34=False,incumbent_repeat_compare_v34=True,
            incumbent_repeat_compare_design=spec,native_execution=BACKEND,native_plan=plan,required_GPU_workers=2,
            repeat_input_anchor=anchor,repeat_compare_variance_anchor=vanchor,
            prior_a1p5_nominal=dict(source_bank_sha256=reg['variance_native_bank']['sha256'],
                source_review_sha256=reg['independent_variance_review']['sha256'],reused_control_paths=40,new_independent_controls=0),
            circuit_variant='fixed_incumbent_paired_precision_repeat_v34',connector_weights_changed=False,
            coupling_fitting=False,recurrent_fitting=False,snn_training=False,human_fitting=False,human_data_uploaded=False,
            changed_parameters=[],gpu_required=True,requested_machine_shape='NvidiaTeslaT4',
            evidence_origin_manifest=str(capfile),evidence_origin_manifest_sha256=bind(capfile)['sha256'],
            evidence_capsule=dict(relative_directory='class_shared_evidence',manifest_sha256=bind(capfile)['sha256']),
            expected_version_number=1,wall_seconds=43200,software_notebook_cap_seconds=None,software_gpu_account_cap_seconds=None,
            no_automatic_retry=False,no_automatic_next_stage=True,new_native_image_paths=1440)
        job['source_manifest_sha256']=hashlib.sha256(literal).hexdigest()
        job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
        encoded=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
        code=BOOT.replace('JOB_LITERAL',repr(encoded));ast.parse(code);nb=directory/'native_repeat_comparison.ipynb'
        write_json(nb,dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
            cells=[dict(cell_type='markdown',metadata={},source='# Paired frozen K4 a1/a1.5 additional native repeats\nPrivate full2000-neuron circuit; choice-only R3 confirmation. No observer fitting or final acceptance.'),
                dict(cell_type='code',metadata={},source=code,execution_count=None,outputs=[])]))
        job['notebook_sha256']=bind(nb)['sha256'];write_json(directory/'job-spec.json',job)
        meta=read(Path(vjob['directory'])/'kernel-metadata.json');meta.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],
            code_file=nb.name,is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
            dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4')
        write_json(directory/'kernel-metadata.json',meta);jobs.append(job);designs[name]=spec
    designpath=work/'native_measurement_design.json'
    write_json(designpath,dict(schema='registered_paired_K4t5_a1_a1p5_missing_repeat_measurements_v34',registration=bind(registration),jobs=designs,
        retained_prior_costs=reg['prior_costs'],prior_a1p5_nominal=nominal,new_neural_paths_planned=2880,
        raw_human_upload=False,new_fits=0,human_fit_accepted=False,goal_complete=False))
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',
        stage=jobs[0]['stage'],native_measurement_design=bind(designpath),jobs=jobs))
    state=work/'deployment.json';write_json(state,dict(schema='parallel_vision_deployment_v1',run_id=run,jobs_manifest=str(manifest),jobs={}))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),state=str(state),native_design=bind(designpath),
        registration=bind(registration),storage=storage,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        input_weight_backup_root=str(WORK/'kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'),
        new_native_jobs=0,new_native_paths_planned=2880,new_fits=0,human_fit_accepted=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','quota'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--stamp',required=True);p.add_argument('--check-only',action='store_true')
    a=p.parse_args();print(json.dumps(build(a.registration,a.quota,a.stamp,a.check_only)))
