"""Independent exact-source, complementary-support and actual Hz-program audit."""
from pathlib import Path
import argparse
import json
import sys
import time
import hashlib
import zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,bind,sha,DESIGN
from tools.kaggle_parallel_vision import prepare_job,write_json
from behavioral.research.synaptic_image_plan import load_capsule,reconstruct_plan,DATA_PHASE
from bridge.synaptic_image_capsule import batch_input
from decision.config import WangConfig


def rows(spec):
    if sha(spec['path'])!=spec['sha256']:raise ValueError('Cached endpoint identity changed')
    return [json.loads(line) for line in Path(spec['path']).read_text().splitlines() if line.strip()]


def preflight(jobs,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent preflight')
    cpu,tick=time.process_time(),time.monotonic();manifest,design=read(jobs),read(DESIGN)
    if len(manifest['jobs'])!=3 or len({j['account'] for j in manifest['jobs']})!=3:raise ValueError('Three unique complementary account jobs required')
    for n,h in design['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered source changed')
    if bind(design['protocol']['path'])!=design['protocol']:raise ValueError('Original protocol changed')
    fold=next(f for f in read(design['protocol']['path'])['tasks']['3class']['folds']['source'] if f['fold']==0)
    cached=rows(design['cached_candidate_endpoint']);old=read(design['cached_reference_bank']['path'])
    if bind(design['cached_reference_bank']['path'])!=design['cached_reference_bank'] or old['status']!='verified':raise ValueError('Full cached ON proof required')
    entry=next(c for c in old['candidates'] if c['point']=='100')
    reference=rows(dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']))
    reference={(r['index'],r['repeat']):r for r in reference};cached_keys={(r['index'],r['repeat']) for r in cached}
    if len(reference)!=1260 or len(cached_keys)!=450:raise ValueError('Original full/cached actual R3 support differs')
    source_done=False;capsule=None;newkeys=set();sources=set();records=[]
    for job in manifest['jobs']:
        prepare_job(job)
        if (job['synaptic_image_design']!=design['jobs'][job['job']] or job['tasks']!=['3class']
                or job['bundle_input']['ref'].split('/')[0]!=job['account'] or not job['bundle_input']['is_private']
                or job['human_data_uploaded'] or job['snn_training'] or not job['human_supervised_connector']):
            raise ValueError('Explicit frozen human-TRAIN K3 point and private owned source required')
        if sha(job['bundle_path'])!=job['bundle_sha256'] or job['bundle_sha256']!=design['unchanged_source_bundle']['sha256']:
            raise ValueError('Source ZIP is not the byte-exact already verified/uploaded source')
        if not source_done:
            with zipfile.ZipFile(job['bundle_path']) as z:
                raw=z.read('source_manifest.json');source=json.loads(raw)
                if hashlib.sha256(raw).hexdigest()!=job['source_manifest_sha256']:raise ValueError('Source manifest changed')
                if any(source[n] for n in ('contains_human_data','human_outcomes_included','contains_vision_weights','human_response_targets_included')):
                    raise ValueError('Forbidden remote payload')
                if set(z.namelist())!=set(source['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried source payload')
                for name,digest in source['files'].items():
                    with z.open(name) as f:
                        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('Source member hash differs')
                for name in ('behavioral/research/synaptic_image_plan.py','behavioral/research/synaptic_image_gpu.py','bridge/synaptic_image_capsule.py'):
                    if sha(ROOT/name)!=source['files'][name]:raise ValueError('Local/remote execution code differs')
            caproot=Path(job['evidence_origin_manifest']).parent
            capsule=load_capsule(caproot,job['evidence_capsule']['manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
            source_done=True
        plan=reconstruct_plan(job,capsule);cfg=WangConfig(3,batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
        seen=set();maxrate=0.
        for batch in plan['batches']:
            e,gain,valid,p,schedule,audit=batch_input(capsule,batch,cfg)
            if p.to_dict()!=batch['setting']['circuit'] or schedule.shape!=(30000,20,3):raise ValueError('Actual runtime point/program shape changed')
            if not np.isfinite(schedule).all() or np.any(schedule<0) or schedule.max()>10000.:raise ValueError('Physical Hz domain invalid; never clip')
            if np.any(schedule[:500]) or np.any(schedule[10500:]):raise ValueError('Actual50--1050ms window differs')
            maxrate=max(maxrate,float(schedule.max()))
            if batch['phase']!=DATA_PHASE:continue
            if batch['setting']!=design['frozen_candidate']:raise ValueError('A new parameter point entered confirmation')
            for slot in valid:
                item=batch['items'][slot];key=item['index'],item['repeat']
                if key in cached_keys or key in newkeys or key not in reference:raise ValueError('Duplicate pilot path or foreign/held image')
                r=reference[key]
                if (slot!=r['slot'] or item['source_id'] not in fold['train_ids']
                        or any(item[n]!=r[n] for n in ('source_id','label','noise_level'))):
                    raise ValueError('Actual original source/noise/class/slot pairing differs')
                newkeys.add(key);seen.add(key);sources.add(item['source_id'])
        if len(seen)!=270:raise ValueError('Every complementary shard needs270 actual paths')
        records.append(dict(job=job['job'],account=job['account'],actual_paths=len(seen),canonical_batches=len(plan['batches']),max_physical_rate_hz=maxrate))
    if len(newkeys)!=810 or newkeys|cached_keys!=set(reference) or newkeys&cached_keys or len(sources)!=54:
        raise ValueError('Exact450cached+810new=1260full420-image native union required')
    result=dict(schema='independent_complementary_K3_sensory_full_TRAIN_input_preflight_v30',status='verified_not_submitted',
        jobs_manifest=bind(jobs),registration=bind(DESIGN),jobs=records,new_actual_paths=810,reused_cached_paths=450,
        full_confirmed_paths=1260,new_source_uploads=0,raw_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=preflight(a.jobs,a.output);print(json.dumps(dict(status=r['status'],new_actual_paths=810)))
