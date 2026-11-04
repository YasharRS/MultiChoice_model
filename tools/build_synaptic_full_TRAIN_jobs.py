"""Reuse the exact verified private GPU source; simulate only unmeasured TRAIN.

No source dataset upload, SNN/head training, held data, or automatic submission.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from collections import defaultdict
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse
import ast
import base64
import hashlib
import json
import lzma
import shutil
import sys
import time
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import BASE,DESIGN,PILOT,PARENT,read,sha,bind,collector_source
from tools.build_nmda_charge_image_jobs import BOOT,GPU_IMAGE
from tools.kaggle_parallel_vision import write_json
from behavioral.research.synaptic_image_plan import load_capsule,make_plan


def complementary_shards(samples,train_sources,cached,shards=3):
    allowed=set(train_sources);full=[i for i,r in enumerate(samples) if r['source_id'] in allowed]
    cached=set(cached)
    if not cached or not cached<=set(full):raise ValueError('Cached pilot must be wholly inside original ownTRAIN')
    old_sources={samples[i]['source_id'] for i in cached}
    if cached!={i for i in full if samples[i]['source_id'] in old_sources}:
        raise ValueError('Never split the noise versions of a cached source')
    groups=defaultdict(set)
    for i in full:
        if samples[i]['source_id'] not in old_sources:groups[samples[i]['label']].add(samples[i]['source_id'])
    assigned=[set() for _ in range(shards)]
    for label,sources in groups.items():
        order=sorted(sources,key=lambda s:hashlib.sha256(('goal30-fullTRAIN-seed0|'+s).encode()).hexdigest())
        if len(order)%shards:raise ValueError('Exact balanced source shards required')
        for offset,source in enumerate(order):assigned[offset%shards].add(source)
    parts=[[i for i in full if samples[i]['source_id'] in sources] for sources in assigned]
    if any(set(a)&set(b) for j,a in enumerate(parts) for b in parts[j+1:]):raise ValueError('Complementary shards overlap')
    if set(full)!=cached|set().union(*map(set,parts)) or any(cached&set(p) for p in parts):
        raise ValueError('Only disjoint unmeasured original TRAIN images may run')
    return full,parts


def build(stamp,quota_path):
    cpu,tick=time.process_time(),time.monotonic()
    if DESIGN.exists():raise FileExistsError('Preserve the prospective confirmation definition')
    pilot=read(PILOT)
    if pilot['qualified_precision_cells']!=['K3_a2p5'] or not pilot['comparisons']:
        raise ValueError('Independently choice-qualified K3 native pilot required')
    for key in ('choices','choice_review','matched_observer_review','costs'):
        if bind(pilot[key]['path'])!=pilot[key]:raise ValueError('Closed pilot proof changed')
    parent=next(j for j in read(PARENT)['jobs'] if j['job']=='wang-prec2p5-3c')
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Reuse the exact verified private source ZIP')
    caproot=Path(parent['evidence_origin_manifest']).parent
    capsule=load_capsule(caproot,parent['evidence_capsule']['manifest_sha256'],'3class',parent['expected_checkpoint_sha256']['3class'])
    old=parent['synaptic_image_design'];protocol_spec=read(pilot['policy']['path'])['protocol'];protocol=read(protocol_spec['path'])
    if bind(protocol_spec['path'])!=protocol_spec:raise ValueError('Original protocol changed')
    fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0)
    if fold['train_signature']!=old['owner']['original_ownTRAIN_signature']:raise ValueError('Original source0 ownership changed')
    bank_spec=pilot['native_banks']['precision'];bank=read(bank_spec['path'])
    if bind(bank_spec['path'])!=bank_spec or bank['status']!='verified':raise ValueError('Complete preserved pilot bank required')
    cached=next(c for c in bank['candidates'] if c['task']=='3class' and c['sensory_event_scale']==2.5)
    full,parts=complementary_shards(capsule.samples['test_noisy'],fold['train_ids'],cached['image_indices'])
    if len(full)!=420 or len(cached['image_indices'])!=150 or [len(p) for p in parts]!=[90]*3:
        raise ValueError('Original420images, cached150 and three90-image complements required')
    accounts=[('yasharrs','yasharrs'),('yshahir','yshahir'),('aahm18766','aahm18766')]
    quotas=read(quota_path)
    for account,profile in accounts:
        q=quotas[account];age=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()
        if q['status']!='available' or q['profile']!=profile or q['remaining_hours']<1.5 or not 0<=age<600:
            raise ValueError('Fresh real quota must cover the conservative operational allowance')
    plans=[make_plan(capsule,'3class',old['reference'],old['base'],old['owner'],ids,2.5) for ids in parts]
    run='goal30-sensory-fulltrain-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Reconcile previous/ambiguous preparation first')
    forecast=sum(len(p['batches']) for p in plans)*3*1024**2+3*160*1024**2+512*1024**2
    free=shutil.disk_usage(ROOT.anchor).free
    if free<forecast:raise OSError('All-output, collection and save reserve exceed free storage')
    target.mkdir(parents=True);work.mkdir(parents=True)
    collector=ROOT/'tools/collect_synaptic_full_TRAIN.py';expected=collector_source()
    if collector.exists() and collector.read_bytes()!=expected:raise ValueError('Full collector derivation changed')
    if not collector.exists():collector.write_bytes(expected)
    with zipfile.ZipFile(parent['bundle_path']) as z:
        source=json.loads(z.read('source_manifest.json'))
        if sha(caproot.parent/'source_manifest.json')!=parent['source_manifest_sha256']:
            raise ValueError('Preserved portable source manifest changed')
        for name,digest in source['files'].items():
            with z.open(name) as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('Frozen source member changed')
    design=dict(schema='prospective_K3_sensory_a2p5_full_ownTRAIN_confirmation_v30',registered_at=datetime.now(timezone.utc).isoformat(),
        status='registered_before_new_remote_paths',goal=pilot['execution'],pilot_review=bind(PILOT),protocol=protocol_spec,
        cached_candidate_bank=bank_spec,cached_candidate_endpoint=dict(path=cached['endpoint_path'],sha256=cached['endpoint_sha256']),
        cached_reference_bank=read(read(pilot['execution']['path'])['scientific_registration']['path'])['cached_K3_ON_bank'],
        parent_jobs=bind(PARENT),all_full_TRAIN_image_indices=full,cached_pilot_image_indices=cached['image_indices'],jobs={},
        original_source0_TRAIN_signature=fold['train_signature'],frozen_candidate=cached['candidate'],
        unchanged_source_bundle=dict(path=parent['bundle_path'],sha256=parent['bundle_sha256']),
        new_actual_native_paths=810,reused_cached_candidate_paths=450,confirmed_candidate_paths=1260,
        cached_reference_paths=1260,full_TRAIN_images=420,full_TRAIN_sources=84,people=20,human_rows=8400,
        new_source_uploads=0,new_SNN_training=False,new_connector_training=False,human_supervision_declared=True,
        confirmation='Only new complementary sources; exact point/input/head/q95/readout and old native seed/slots. No new parameter proposal.',
        acceptance='Original five choice guards and original mean-based J with all endpoints reported separately. Matched full420 support; no150-image observer substitute or criteria relaxation.',
        pilot_limitation='Choice benefit with confidence worse and3.66percent lower joint error; not full human acceptance. This is a coverage confirmation, not an unchanged scientific-negative retry.',
        held_human_outcomes_used=False,best_replaced=False,full_presented_coverage=False,final_R10_confirmation=False,
        prior_GPU_costs=pilot['costs'],prior_local_observer_review=pilot['matched_observer_review'],human_fit_accepted=False,goal_complete=False)
    jobs=[]
    boot=BOOT.replace('behavioral.research.nmda_charge_image_gpu','behavioral.research.synaptic_image_gpu').replace('validation_evidence/nmda_charge','validation_evidence/synaptic_precision')
    for shard,((account,profile),plan) in enumerate(zip(accounts,plans)):
        name='wang-sensory-full3-s'+str(shard);directory=target/name;directory.mkdir()
        spec=dict(old,account=account,profile=profile,image_indices=parts[shard]);design['jobs'][name]=spec
        job=deepcopy(parent);job.pop('notebook_sha256',None)
        job.update(job=name,account=account,profile=profile,directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,
            run_id=run,round_id='20261031t201300z',stage='research_Goal30_sensory_full_TRAIN_confirmation',
            family='Locked K3 sensory-a2.5 full-ownTRAIN complementary confirmation',operation='complementary_actual_R3_same_point',
            native_plan=plan,synaptic_image_design=spec,current_synaptic_fulltrain_v30=True,
            confirmation_coverage=dict(all_full_TRAIN_image_indices=full,cached_pilot_image_indices=cached['image_indices'],shard_index=shard,shard_count=3,
                new_paths=270,full_candidate_union_paths=1260,held_human_outcomes_used=False),no_automatic_next_stage=True)
        job['bundle_input']=dict(job['bundle_input'],ref=account+'/'+job['bundle_input']['ref'].split('/')[1])
        job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
        literal=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode();code=boot.replace('JOB_LITERAL',repr(literal));ast.parse(code)
        import nbformat
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Locked K3 sensory point: complementary full-TRAIN confirmation\nExact frozen source reused; only previously unmeasured source0TRAIN images. Full2000neurons and actual pairedR3. No human rows/targets, new SNN/head training or final-fit claim.'),nbformat.v4.new_code_cell(code)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        path=directory/'sensory_fulltrain.ipynb';nbformat.write(nb,path);job['notebook_sha256']=sha(path);write_json(directory/'job-spec.json',job)
        write_json(directory/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    names=('tools/synaptic_fulltrain_api.py','tools/build_synaptic_full_TRAIN_jobs.py','tools/collect_synaptic_full_TRAIN.py',
           'behavioral/research/synaptic_image_plan.py','behavioral/research/synaptic_image_gpu.py','behavioral/research/synaptic_image_validation.py','bridge/synaptic_image_capsule.py')
    design['source_sha256']={n:sha(ROOT/n) for n in names};write_json(DESIGN,design)
    path=target/'jobs_manifest.json';write_json(path,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',stage='research_Goal30_sensory_full_TRAIN_confirmation',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(path),state=str(work/'deployment.json'),registration=bind(DESIGN),
        canonical_batches=[len(p['batches']) for p in plans],planned_new_actual_paths=810,reused_cached_paths=450,confirmed_candidate_paths=1260,
        storage_required_bytes=forecast,free_before_bytes=free,new_source_uploads=0,new_human_fits=0,raw_humans_uploaded=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.stamp,a.quota)))
