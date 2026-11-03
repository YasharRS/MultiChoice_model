"""Register complementary paired full-ownTRAIN runs, never duplicate pilot paths."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse,ast,base64,hashlib,json,lzma,shutil,time
import nbformat

from behavioral.research.nmda_train_confirmation_plan import load_capsule,make_plan,BACKEND
from tools.build_nmda_charge_image_jobs import payload,BOOT,GPU_IMAGE
from tools.nmda_train_confirmation_source import materialize,worker_source,validation_source
from tools.nmda_train_confirmation_api import ROOT,BASE,DESIGN,PROTOCOL,read,sha,bind
from tools.kaggle_parallel_vision import write_json

PARENT=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-nmda-images-20261103t163027z/jobs_manifest.json'
PILOT=ROOT/'research/NMDA_CHARGE_IMAGE_RESULT_20261103_v29.json'


def build(stamp):
    tick,cpu=time.monotonic(),time.process_time()
    if DESIGN.exists():raise FileExistsError('Never overwrite a registered confirmation')
    materialize(ROOT)
    if ((ROOT/'behavioral/research/nmda_train_confirmation_gpu.py').read_bytes()!=worker_source(ROOT)
            or (ROOT/'behavioral/research/nmda_train_confirmation_validation.py').read_bytes()!=validation_source(ROOT)):
        raise ValueError('Preserved execution/device-check derivation differs')
    pilot=read(PILOT)
    if pilot['status']!='verified_limited_K3_TRAIN_gain_confidence_worse':raise ValueError('Independently reviewed positive TRAIN pilot required')
    if bind(pilot['native_bank']['path'])!=pilot['native_bank']:raise ValueError('Pilot native provenance changed')
    parent=next(j for j in read(PARENT)['jobs'] if j['job']=='wang-nmda-h3-75')
    capsule=load_capsule(Path(parent['evidence_origin_manifest']).parent,parent['evidence_capsule']['manifest_sha256'],
                         '3class',parent['expected_checkpoint_sha256']['3class'])
    protocol=read(PROTOCOL);fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0)
    full=[i for i,r in enumerate(capsule.samples['test_noisy']) if r['source_id'] in set(fold['train_ids'])]
    cached=list(capsule.coupling_manifest['native_image_indices']);old=parent['nmda_image_design']
    if old['owner']['original_ownTRAIN_signature']!=fold['train_signature']:raise ValueError('Source0 training context changed')
    plans=[make_plan(capsule,old['reference'],old['base'],old['owner'],full,cached,s) for s in range(3)]
    run='20261031t201300z-nmda-fulltrain-'+stamp
    target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Reconcile existing or ambiguous confirmation')
    forecast=2*Path(parent['bundle_path']).stat().st_size+sum(len(p['batches'])*3*1024**2 for p in plans)+250*1024**2+512*1024**2
    free=shutil.disk_usage(ROOT.anchor).free
    if free<forecast:raise OSError('Insufficient whole-source, all-output and save-reserve space')
    target.mkdir(parents=True);work.mkdir(parents=True)
    bundle=target/'source_3class.zip';portable=work/'3class_portable'
    anchor=deepcopy(parent['baseline_anchor'])
    anchor_source=Path(parent['evidence_origin_manifest']).parent.parent/anchor['relative_path']
    if sha(anchor_source)!=anchor['sha256']:raise ValueError('Original actual-image anchor changed')
    source=payload(parent,bundle,portable,dict(local_path=str(anchor_source)))
    digest=sha(bundle)
    design=dict(schema='prospective_full_ownTRAIN_frozen_K3_NMDA_confirmation_v29',
        registered_at=datetime.now(timezone.utc).isoformat(),status='registered_before_new_remote_paths',
        protocol=bind(PROTOCOL),parent_jobs=bind(PARENT),pilot_result=bind(PILOT),
        cached_H75_bank=pilot['native_bank'],
        cached_H100_bank=bind(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-bounded-coupling-20261103t123456z/verified_02/comparison.json'),
        cached_original_R10_stream_bank=bind(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json'),
        all_full_TRAIN_image_indices=full,cached_pilot_image_indices=cached,
        original_source0_TRAIN_signature=fold['train_signature'],
        frozen_head_sha256=old['base']['mapping_sha256'],clean_visual_TRAIN_q95=capsule.cases['coupling_positive']['positive_scale95'],
        jobs={},new_native_paths=1710,reused_cached_paths=810,confirmed_union_paths=2520,
        full_TRAIN_images_per_point=420,full_TRAIN_sources=84,people=20,human_rows=8400,
        human_supervised_connector=True,new_connector_training=False,new_SNN_training=False,
        parameter_points=['tau100/gamma1','tau75/gamma1.3294215237444917'],
        unchanged='Fixed positive head/q95/gain16/contrast.25/1000ms/20Hz, original NMDA graph,dt.1ms,Euler,float64,2000neurons/20replicas/device',
        computation='Three95-image source-grouped shards, both points per single compiled graph, two distinct GPUs/job; all285 unmeasured images only',
        selection='Originalfive choice/bias/tie/timeout nonworse guards then originalJ with equal-freedom full420-image TRAIN reporters. No new thresholds, family selection or outcome deletion. Reject if no full-TRAIN benefit.',
        observer='M1 primary, M0/histogram secondary. Refit matched100/75 full420-image actualR3 support; 135-image pilot maps cannot substitute. Same original human-human scales and attempt validity.',
        scope='Source0 ownTRAIN coverage confirmation, not held validation, all10contexts or a single finalR10 model',
        held_human_outcomes_used=False,raw_humans_uploaded=False,
        recurrence_necessity_established=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        prior_local_costs=pilot['local_costs'],prior_GPU_costs=pilot['GPU_costs'],
        source_sha256={name:sha(ROOT/name) for name in (
            'behavioral/research/nmda_train_confirmation_plan.py','behavioral/research/nmda_train_confirmation_gpu.py',
            'behavioral/research/nmda_train_confirmation_validation.py','tools/nmda_train_confirmation_source.py',
            'bridge/nmda_charge_capsule.py','tools/build_nmda_train_confirmation_jobs.py')})
    jobs=[]
    accounts=[('yasharrs','yasharrs'),('yshahir','yshahir'),('aahm18766','aahm18766')]
    boot=BOOT.replace('behavioral.research.nmda_charge_image_gpu','behavioral.research.nmda_train_confirmation_gpu')
    if boot==BOOT:raise ValueError('Worker module was not changed explicitly')
    for shard,((account,profile),plan) in enumerate(zip(accounts,plans)):
        name='wang-nmda-fulltrain-3c-s'+str(shard);directory=target/name;directory.mkdir()
        spec=dict(reference=old['reference'],base=old['base'],owner=old['owner'],
            full_TRAIN_image_indices=full,cached_pilot_image_indices=cached,shard_index=shard)
        design['jobs'][name]=spec
        job=deepcopy(parent)
        for key in list(job):
            if key.startswith('current_'):job[key]=False
        for key in ('notebook_sha256','nmda_image_design','private_patch_input','private_patch_path','bundle_assembly',
                    'pilot_base_bundle_path','pilot_base_bundle_sha256','prior_gpu_attempts'):
            job.pop(key,None)
        job.update(job=name,account=account,profile=profile,directory=str(directory),
            kernel_slug=account+'/'+name+'-'+stamp,run_id=run,round_id='20261031t201300z',
            stage='research_NMDA_full_TRAIN_confirmation',family='Frozen K3 full-ownTRAIN paired NMDA confirmation',
            operation='complementary_paired_R3_full_ownTRAIN',bundle_path=str(bundle),bundle_sha256=digest,
            bundle_input=dict(ref=account+'/wang-nmda-fulltrain-3c-'+digest[:12],file_name='wang_nmda_fulltrain.bin',version=1,sha256=digest,is_private=True),
            source_manifest_sha256=hashlib.sha256(json.dumps(source,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            source_publication_policy=dict(skip_only_wheelhouse=True,canonical_complete_source_retained_locally=True),
            evidence_origin_manifest=str(portable/parent['evidence_capsule']['relative_directory']/'manifest.json'),
            native_plan=plan,native_execution=BACKEND,required_GPU_workers=2,
            current_NMDA_train_confirmation_v29=True,current_NMDA_area_image_v29=False,
            recurrent_fitting=True,human_supervised_connector=True,snn_training=False,human_data_uploaded=False,
            human_fitting=False,baseline_anchor=anchor,nmda_confirmation_design=spec,
            circuit_variant='nmda_conductance_runtime_v29',changed_parameters=['tau_nmda_ms','nmda_conductance_scale'],
            wall_seconds=43200,software_notebook_cap_seconds=None,no_automatic_retry=False,no_automatic_next_stage=True)
        job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
        literal=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
        code=boot.replace('JOB_LITERAL',repr(literal));ast.parse(code)
        notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
            '# Fixed K3 head: full-ownTRAIN NMDA confirmation\nComplementary actual R3; no human rows or targets, no new SNN/connector training. Both points share original streams/slots and one compiled graph. No held or final-fit claim.'),nbformat.v4.new_code_cell(code)],
            metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        path=directory/'nmda_fulltrain.ipynb';nbformat.write(notebook,path)
        if path.stat().st_size>950000:raise ValueError('Oversize notebook')
        job['notebook_sha256']=sha(path);write_json(directory/'job-spec.json',job)
        write_json(directory/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],
            code_file=path.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,
            enable_tpu=False,enable_internet=True,dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],
            machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    write_json(DESIGN,design)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',
        stage='research_NMDA_full_TRAIN_confirmation',jobs=jobs))
    result=dict(status='prepared_not_submitted',jobs_manifest=bind(manifest),state=str(work/'deployment.json'),
        registration=bind(DESIGN),canonical_batches=[len(p['batches']) for p in plans],new_native_paths=1710,
        reused_cached_paths=810,required_bytes=forecast,free_before_bytes=free,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_human_fits=0,goal_complete=False)
    write_json(work/'preparation.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True)
    print(json.dumps(build(p.parse_args().stamp)))
