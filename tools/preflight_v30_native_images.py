"""Independent source closure, ownTRAIN/slot and actual sensory-program audit."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import json
import sys
import time
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.build_v30_native_image_jobs import read,sha,bind,DESIGN
from tools.kaggle_parallel_vision import prepare_job,write_json
from behavioral.research import recurrence_image_plan as rp,synaptic_image_plan as sp
from bridge.recurrence_image_capsule import batch_input as recurrence_input
from bridge.synaptic_image_capsule import batch_input as synaptic_input
from decision.config import WangConfig


def check(jobs,output):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every preflight and failed attempt')
    started,cpu=time.monotonic(),time.process_time();manifest=read(jobs);design=read(DESIGN)
    if len(manifest['jobs'])!=6 or len({j['account'] for j in manifest['jobs']})!=6:
        raise ValueError('Six unique explicitly assigned accounts required')
    for name,h in design['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Prospective scientific source changed')
    protocol=read(design['protocol']['path'])
    if bind(design['protocol']['path'])!=design['protocol']:raise ValueError('Original protocol changed')
    cache={};records=[]
    for job in manifest['jobs']:
        prepare_job(job);task=job['tasks'][0];kind='precision' if job['current_synaptic_image_v30'] else 'recurrence'
        if job['current_synaptic_image_v30']==job['current_recurrence_image_v30'] or job['human_data_uploaded'] or job['snn_training']:
            raise ValueError('One explicit no-training/no-human-upload model family required')
        spec=job['synaptic_image_design'] if kind=='precision' else job['recurrence_image_design']
        if spec!=design['jobs'][job['job']]:raise ValueError('Registered input/point/context differs')
        if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Actual source ZIP changed')
        if job['bundle_input']['ref'].split('/')[0]!=job['account'] or not job['bundle_input']['is_private']:
            raise ValueError('Only owned private source dataset')
        if job['bundle_sha256'] not in cache:
            with zipfile.ZipFile(job['bundle_path']) as z:
                raw=z.read('source_manifest.json');source=json.loads(raw)
                if hashlib.sha256(raw).hexdigest()!=job['source_manifest_sha256']:raise ValueError('New source-manifest hash differs or is an inherited parent hash')
                if any(source[n] for n in ('contains_human_data','human_outcomes_included','human_response_targets_included','contains_vision_weights')):
                    raise ValueError('Forbidden source payload')
                if set(z.namelist())!=set(source['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried source member')
                for name,h in source['files'].items():
                    with z.open(name) as stream:
                        if hashlib.file_digest(stream,'sha256').hexdigest()!=h:raise ValueError('Source payload member changed')
                for folder,root_prefix in [('synaptic_precision','decision/'),('recurrence','')]:
                    reference=json.loads(z.read('validation_evidence/'+folder+'/report.json'))
                    for name,h in reference['source_hashes'].items():
                        if source['files'].get(root_prefix+name)!=h:raise ValueError('CPU/CUDA gate source closure missing')
            caproot=Path(job['evidence_origin_manifest']).parent
            capsule=rp.load_capsule(caproot,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
            cache[job['bundle_sha256']]=(source,capsule)
        source,capsule=cache[job['bundle_sha256']]
        if source['contains_frozen_human_trained_heads']!=(task=='3class') or job['human_supervised_connector']!=(task=='3class'):
            raise ValueError('Human-supervised and visual-only scope must remain explicit')
        module=sp if kind=='precision' else rp
        plan=module.reconstruct_plan(job,capsule)
        fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        if spec['owner']['context']!='source_0' or spec['owner']['original_ownTRAIN_signature']!=fold['train_signature']:
            raise ValueError('Original ownTRAIN context ownership changed')
        samples=capsule.samples['test_noisy'];ids=spec['image_indices']
        if any(samples[i]['source_id'] not in set(fold['train_ids']) for i in ids):raise ValueError('Held source entered the pilot')
        cfg=WangConfig(job['n_choices'],batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
        callback=synaptic_input if kind=='precision' else recurrence_input
        rates_checked=0;max_rate=0.;source_ids=set()
        for batch in plan['batches']:
            e,gain,valid,physical,schedule,audit=callback(capsule,batch,cfg)
            if physical.to_dict()!=batch['setting']['circuit'] or schedule.shape!=(30000,20,job['n_choices']):
                raise ValueError('Actual full-circuit setting/program differs')
            if not np.isfinite(schedule).all() or np.any(schedule<0) or schedule.max()>.0001**-1:
                raise ValueError('Actual physical Hz domain invalid; never clip')
            if np.any(schedule[:500]) or np.any(schedule[10500:]):raise ValueError('Sensory onset/offset is not50--1050ms')
            for slot in valid:
                item=batch['items'][slot]
                if batch['phase']==module.DATA_PHASE:source_ids.add(item['source_id'])
            rates_checked+=1;max_rate=max(max_rate,float(schedule.max()))
        if len(source_ids)!=10*job['n_choices'] or len(ids)!=50*job['n_choices']:
            raise ValueError('All five noises of ten ownTRAIN sources/class required')
        records.append(dict(job=job['job'],account=job['account'],task=task,kind=kind,
            native_paths=plan['coverage']['native_data_paths'],canonical_batches=rates_checked,
            source_count=len(source_ids),noise_levels=5,source_manifest_sha256=job['source_manifest_sha256'],
            max_physical_rate_hz=max_rate,head_sha256=spec['base']['mapping_sha256'],
            original_ownTRAIN_signature=fold['train_signature'],source_schema=source['schema']))
    result=dict(schema='independent_v30_six_account_native_image_input_preflight',status='verified_not_submitted',
        checked_at=datetime.now(timezone.utc).isoformat(),jobs_manifest=bind(jobs),registration=bind(DESIGN),
        jobs=records,planned_actual_paths=sum(r['native_paths'] for r in records),
        new_human_fits=0,new_GPU_submissions=0,raw_human_outcomes_read=False,
        runtime_CUDA_and_old_native_anchor_still_mandatory=True,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=check(a.jobs,a.output)
    print(json.dumps(dict(status=r['status'],jobs=len(r['jobs']),actual_paths_planned=r['planned_actual_paths'])))
