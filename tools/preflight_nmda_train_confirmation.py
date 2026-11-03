"""Independently audit all new complementary native input programs and streams."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from copy import deepcopy
from pathlib import Path
import argparse,hashlib,json,re,subprocess,sys,time,zipfile
import nbformat
import numpy as np
from behavioral.research.nmda_train_confirmation_plan import load_capsule,reconstruct_plan,DATA_PHASE
from bridge.nmda_charge_capsule import batch_input,input_backend
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from tools.nmda_train_confirmation_api import ROOT,DESIGN,read,sha,bind
from tools.nmda_train_confirmation_source import worker_source,validation_source
from tools.kaggle_parallel_vision import write_json


def reference_streams(design):
    spec=design['cached_original_R10_stream_bank']
    if bind(spec['path'])!=spec:raise ValueError('Original independently verified native stream bank changed')
    bank=read(spec['path'])
    if bank['status']!='verified':raise ValueError('Original complete R10 bank required')
    row=next(j for j in bank['jobs'] if j['task']=='3class')
    if sha(row['endpoint_path'])!=row['endpoint_sha256']:raise ValueError('Original stream metadata changed')
    result={}
    with Path(row['endpoint_path']).open() as stream:
        for line in stream:
            r=json.loads(line)
            if r.get('split')!='test_noisy' or r.get('repeat') not in range(3) or 'control' in r:continue
            key=r['index'],r['repeat']
            if key in result:raise ValueError('Duplicate original physical stream')
            # Only source metadata/physical random-stream fields, never a held human response.
            result[key]=(r['slot'],r['source_id'],r['label'],r['noise_level'],r['native_seed'])
    if len(result)!=540*3:raise ValueError('All original image/repeat stream assignments required')
    return result


def preflight(jobs,output):
    tick,cpu=time.monotonic(),time.process_time();jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent preflight')
    manifest,design=read(jobs),read(DESIGN)
    for name,digest in design['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered producer source changed: '+name)
    if ((ROOT/'behavioral/research/nmda_train_confirmation_gpu.py').read_bytes()!=worker_source(ROOT)
            or (ROOT/'behavioral/research/nmda_train_confirmation_validation.py').read_bytes()!=validation_source(ROOT)):
        raise ValueError('Retained stepping/device verification derivation changed')
    if bind(design['protocol']['path'])!=design['protocol']:raise ValueError('Original protocol changed')
    protocol=read(design['protocol']['path']);fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0)
    if (len(manifest['jobs'])!=3 or {j['account'] for j in manifest['jobs']}!={'yasharrs','yshahir','aahm18766'}
            or {j['nmda_confirmation_design']['shard_index'] for j in manifest['jobs']}!={0,1,2}):
        raise ValueError('Three exact registered shard owners required')
    streams=reference_streams(design);records=[];seen_sources=set();all_paths=set()
    for job in manifest['jobs']:
        spec=job['nmda_confirmation_design'];directory=Path(job['directory'])
        caproot=Path(job['evidence_origin_manifest']).parent;portable=caproot.parent
        if spec!=design['jobs'][job['job']]:raise ValueError('Registered shard ownership differs')
        if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Immutable source changed')
        if job['bundle_sha256'] not in seen_sources:
            with zipfile.ZipFile(job['bundle_path']) as archive:
                sm=json.loads(archive.read('source_manifest.json'))
                if (set(archive.namelist())!=set(sm['files'])|{'source_manifest.json'}
                        or len(archive.namelist())!=len(set(archive.namelist()))
                        or any(sm[k] for k in ('contains_human_data','human_outcomes_included','contains_vision_weights','human_response_targets_included'))):
                    raise ValueError('Uninventoried source or forbidden upload')
                for name,digest in sm['files'].items():
                    with archive.open(name) as stream:
                        if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:raise ValueError('Source member changed')
                    if not name.startswith('wheelhouse/') and sha(portable/name)!=digest:raise ValueError('Portable input/source differs')
                    if name.endswith('.py') and re.search(rb'KGAT_[0-9a-fA-F]{32}',archive.read(name)):
                        raise ValueError('Credential-shaped text in code')
                cpu_ref=json.loads(archive.read('validation_evidence/nmda_charge/report.json'))
                if not cpu_ref['passed']:raise ValueError('Full-neuron CPU proof required')
                for name,digest in cpu_ref['source_hashes'].items():
                    if sm['files']['decision/'+name]!=digest:raise ValueError('Physical source differs from original CPU proof')
            code="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('bridge.nmda_charge_capsule','behavioral.research.nmda_train_confirmation_gpu','decision.nmda_charge_validation')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('bridge','behavioral','decision') and getattr(m,'__file__',None));print('ISOLATED_FULLTRAIN_IMPORT_PASS')"
            result=subprocess.run([sys.executable,'-I','-c',code,str(portable)],cwd=portable,capture_output=True,text=True,timeout=60)
            (output.parent/'3class_isolated_import.log').write_text(result.stdout+result.stderr,encoding='utf-8')
            if result.returncode or 'ISOLATED_FULLTRAIN_IMPORT_PASS' not in result.stdout:raise RuntimeError('Isolated full-TRAIN source import failed')
            seen_sources.add(job['bundle_sha256'])
        meta=read(directory/'kernel-metadata.json')
        if (not meta['is_private'] or not meta['enable_gpu'] or meta['machine_shape']!='NvidiaTeslaT4'
                or meta['dataset_sources']!=[job['bundle_input']['ref']] or meta['kernel_sources'] or meta['competition_sources']
                or job['bundle_input']['ref'].split('/')[0]!=job['account'] or job['bundle_input']['version']!=1):
            raise ValueError('Private exact owned source/GPU request required')
        notebook=directory/meta['code_file']
        if sha(notebook)!=job['notebook_sha256']:raise ValueError('Notebook source changed')
        cells=nbformat.read(notebook,as_version=4).cells
        for cell in cells:
            if cell.cell_type=='code':compile(cell.source,str(notebook),'exec')
        ns={};exec(compile(cells[1].source.split("root=Path('/kaggle/working')")[0],'independent_literal','exec'),ns)
        if ns['JOB']!={n:v for n,v in job.items() if n!='notebook_sha256'}:raise ValueError('Embedded job differs')
        capsule=load_capsule(caproot,job['evidence_capsule']['manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
        plan=reconstruct_plan(job,capsule);cfg=WangConfig(3,seed=job['native_seed'],stim_off_ms=1050.)
        all_train=[i for i,r in enumerate(capsule.samples['test_noisy']) if r['source_id'] in set(fold['train_ids'])]
        if (spec['full_TRAIN_image_indices']!=all_train or spec['owner']['original_ownTRAIN_signature']!=fold['train_signature']
                or set(plan['coverage']['image_indices']) & set(design['cached_pilot_image_indices'])):
            raise ValueError('Held source or measured pilot path entered the complementary runs')
        helper,_=input_backend(capsule);programs=[];local_paths=set();paired={};maximum=0.
        for batch in plan['batches']:
            neutral=deepcopy(batch);neutral['setting']['circuit']=ExtendedCircuit().to_dict()
            old=helper(capsule,neutral,cfg);e,g,slots,p,schedule,audit=batch_input(capsule,batch,cfg)
            if (not np.array_equal(e,old[0]) or g!=old[1] or slots!=old[2]
                    or not np.array_equal(schedule,old[4]) or p.to_dict()!=batch['setting']['circuit']):
                raise ValueError('Circuit change altered frozen sensory input')
            if (np.any(schedule[:500]) or np.any(schedule[10500:]) or np.any(schedule<0)
                    or not np.isfinite(schedule).all() or schedule.max()*.0001>1
                    or (not np.any(e) and np.any(schedule))):raise ValueError('Input zero/Hz/window contract failed')
            maximum=max(maximum,float(schedule.max()))
            if batch['index']==2:
                with np.load(portable/job['baseline_anchor']['relative_path'],allow_pickle=False) as old_raw:
                    if not np.array_equal(old_raw['input_evidence'],e) or float(old_raw['gain_hz'])!=g:raise ValueError('Exact old actual-image input anchor differs')
            record=dict(batch=batch['index'],candidate=batch['setting']['id'],evidence_sha256=hashlib.sha256(np.ascontiguousarray(e).tobytes()).hexdigest(),
                schedule_sha256=hashlib.sha256(np.ascontiguousarray(schedule).tobytes()).hexdigest(),slots=slots)
            if batch['phase']==DATA_PHASE:
                for slot,item in enumerate(batch['items']):
                    if item is None:continue
                    key=batch['setting']['id'],item['index'],item['repeat'];streamkey=item['index'],item['repeat']
                    if (key in local_paths or key in all_paths
                            or (slot,item['source_id'],item['label'],item['noise_level'],job['native_seed'])!=streams[streamkey]):
                        raise ValueError('Duplicate or unpaired source/noise/slot stream')
                    local_paths.add(key);all_paths.add(key)
                pairing=tuple(None if i is None else (i['index'],i['repeat'],i['expected_slot']) for i in batch['items'])
                point=batch['setting']['circuit']['tau_nmda_ms']
                pair=paired.setdefault(pairing,{})
                if point in pair:raise ValueError('Duplicated candidate data program')
                pair[point]=(record['evidence_sha256'],record['schedule_sha256'],g)
            programs.append(record)
        if len(local_paths)!=570 or any(set(v)!={100.,75.} or v[100.]!=v[75.] for v in paired.values()):
            raise ValueError('Complete paired identical-input confirmation required')
        records.append(dict(job=job['job'],native_paths=570,programs=programs,max_Hz=maximum,
                            actual_sensory_training_scope='bounded_human_TRAIN'))
    expected={(p,i,r) for p in manifest['jobs'][0]['native_plan']['coverage']['candidate_ids']
              for i in set(design['all_full_TRAIN_image_indices'])-set(design['cached_pilot_image_indices']) for r in range(3)}
    if all_paths!=expected or len(all_paths)!=1710:raise ValueError('Complementary union coverage differs')
    result=dict(status='verified_not_submitted',jobs_manifest=bind(jobs),registration=bind(DESIGN),jobs=records,
        planned_native_image_paths=1710,reused_pilot_paths=810,all_images_in_original_source0_TRAIN=True,
        same_point_inputs_and_physical_streams_verified=True,actual_GPU_utilization_unverified=True,
        new_human_fits=0,held_human_outcomes_read=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=preflight(a.jobs,a.output);print(json.dumps(dict(status=r['status'],paths=r['planned_native_image_paths'])))
