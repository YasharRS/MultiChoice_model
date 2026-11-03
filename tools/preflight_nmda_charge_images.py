"""Audit immutable actual-input programs, cached stream pairing and privacy."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
import numpy as np
from bridge.nmda_charge_capsule import batch_input,input_backend
from behavioral.research.nmda_charge_image_plan import load_capsule,reconstruct_plan,DATA_PHASE
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from tools.build_nmda_charge_image_jobs import read,bind,sha,DESIGN
from tools.nmda_charge_image_source import derive
from tools.nmda_charge_image_validation_source import derive as validation_source
from tools.kaggle_parallel_vision import write_json


def endpoint_streams(design,task):
    spec=design['cached_K3_positive_R3_bank' if task=='3class' else 'cached_K4_reference_R10_bank']
    if bind(spec['path'])!=spec:raise ValueError('Independently verified cached native bank changed')
    bank=read(spec['path'])
    if bank['status']!='verified':raise ValueError('Only independently verified actual native references')
    if task=='3class':
        row=next(c for c in bank['candidates'] if c['candidate']['evidence_case']=='coupling_positive')
    else:row=next(c for c in bank['jobs'] if c['task']=='4class')
    if sha(row['endpoint_path'])!=row['endpoint_sha256']:raise ValueError('Actual cached endpoint changed')
    result={}
    with Path(row['endpoint_path']).open() as f:
        for line in f:
            r=json.loads(line)
            if r.get('split')!='test_noisy' or r.get('repeat') not in (0,1,2) or r.get('phase') in ('background_control','rotating_control'):continue
            key=r['index'],r['repeat']
            if key in result:raise ValueError('Duplicated actual reference stream')
            result[key]=tuple(r[n] for n in ('slot','source_id','label','noise_level','native_seed'))
    return result


def preflight(jobs,output):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each independent actual-program review')
    cpu,tick=time.process_time(),time.monotonic();manifest=read(jobs);design=read(DESIGN);work=output.parent
    if bind(design['protocol']['path'])!=design['protocol']:raise ValueError('Original behavioral protocol changed')
    protocol=read(design['protocol']['path'])
    for name,digest in design['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered producer source changed: '+name)
    if (ROOT/'behavioral/research/nmda_charge_image_gpu.py').read_bytes()!=derive(ROOT):raise ValueError('Retained native stepping source changed')
    if (ROOT/'behavioral/research/nmda_charge_image_validation.py').read_bytes()!=validation_source(ROOT):raise ValueError('Independent retained device checks changed')
    expected={('3class','coupling_positive','75'),('3class','causal-kernel','75'),('3class','causal-kernel','100'),('4class','causal-kernel','75')}
    actual={(j['tasks'][0],j['nmda_image_design']['base']['evidence_case'],j['nmda_image_design']['point']) for j in manifest['jobs']}
    if actual!=expected or len(manifest['jobs'])!=4 or len({j['account'] for j in manifest['jobs']})!=4:raise ValueError('Registered four arms/accounts required')
    streams={t:endpoint_streams(design,t) for t in ('3class','4class')};records=[];seen_sources=set()
    for job in manifest['jobs']:
        task=job['tasks'][0];directory=Path(job['directory']);caproot=Path(job['evidence_origin_manifest']).parent;portable=caproot.parent
        if job['nmda_image_design']!=design['jobs'][job['job']]:raise ValueError('Registered arm ownership changed')
        if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Immutable source changed')
        if job['bundle_sha256'] not in seen_sources:
            with zipfile.ZipFile(job['bundle_path']) as archive:
                source=json.loads(archive.read('source_manifest.json'))
                if set(archive.namelist())!=set(source['files'])|{'source_manifest.json'} or len(archive.namelist())!=len(set(archive.namelist())):raise ValueError('Uninventoried or duplicate private source')
                if any(source[k] for k in ('contains_human_data','human_outcomes_included','contains_vision_weights','human_response_targets_included')):raise ValueError('Forbidden data payload')
                for n,digest in source['files'].items():
                    with archive.open(n) as stream:
                        if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:raise ValueError('Source member changed')
                    if not n.startswith('wheelhouse/'):
                        if sha(portable/n)!=digest:raise ValueError('Portable source/cache differs')
                    if n.endswith('.py'):
                        if re.search(rb'KGAT_[0-9a-fA-F]{32}',archive.read(n)):raise ValueError('Credential-shaped text in code')
                cpu_ref=json.loads(archive.read('validation_evidence/nmda_charge/report.json'))
                if not cpu_ref['passed']:raise ValueError('Full-neuron CPU proof required')
                for n,digest in cpu_ref['source_hashes'].items():
                    if source['files']['decision/'+n]!=digest:raise ValueError('Exact CPU-validated neuronal source required')
            # A separate process must import only the assembled scientific tree.
            code="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('bridge.nmda_charge_capsule','behavioral.research.nmda_charge_image_gpu','decision.nmda_charge_validation')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('bridge','behavioral','decision') and getattr(m,'__file__',None));print('ISOLATED_NMDA_IMAGE_IMPORT_PASS')"
            answer=subprocess.run([sys.executable,'-I','-c',code,str(portable)],cwd=portable,capture_output=True,text=True,timeout=60)
            (work/(task+'_isolated_import.log')).write_text(answer.stdout+answer.stderr,encoding='utf-8')
            if answer.returncode or 'ISOLATED_NMDA_IMAGE_IMPORT_PASS' not in answer.stdout:raise RuntimeError('Assembled isolated import failed')
            seen_sources.add(job['bundle_sha256'])
        meta=read(directory/'kernel-metadata.json')
        if (not meta['is_private'] or not meta['enable_gpu'] or meta['machine_shape']!='NvidiaTeslaT4'
                or meta['dataset_sources']!=[job['bundle_input']['ref']] or meta['kernel_sources'] or meta['competition_sources']
                or job['bundle_input']['ref'].split('/')[0]!=job['account'] or job['bundle_input']['version']!=1):raise ValueError('Private exact owned GPU source required')
        nb=directory/meta['code_file']
        if sha(nb)!=job['notebook_sha256']:raise ValueError('Submitted source changed')
        cells=nbformat.read(nb,as_version=4).cells
        for cell in cells:
            if cell.cell_type=='code':compile(cell.source,str(nb),'exec')
        namespace={};exec(compile(cells[1].source.split("root=Path('/kaggle/working')")[0],'independent_job_literal','exec'),namespace)
        if namespace['JOB']!={n:v for n,v in job.items() if n!='notebook_sha256'}:raise ValueError('Embedded scientific job differs')
        capsule=load_capsule(caproot,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        plan=reconstruct_plan(job,capsule);cfg=WangConfig(int(task[0]),seed=job['native_seed'],stim_off_ms=1050.)
        fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        if (plan['owner']['original_ownTRAIN_signature']!=fold['train_signature']
                or any(capsule.samples['test_noisy'][i]['source_id'] not in set(fold['train_ids'])
                       for i in plan['coverage']['image_indices'])):raise ValueError('Foreign context or held source entered the pilot')
        helper,_=input_backend(capsule);programs=[];pathset=set();maximum=0.
        for batch in plan['batches']:
            original=deepcopy(batch);original['setting']['circuit']=ExtendedCircuit().to_dict()
            expected_input=helper(capsule,original,cfg);e,g,slots,p,schedule,audit=batch_input(capsule,batch,cfg)
            if (not np.array_equal(e,expected_input[0]) or g!=expected_input[1] or slots!=expected_input[2]
                    or not np.array_equal(schedule,expected_input[4]) or p.to_dict()!=batch['setting']['circuit']):raise ValueError('Changing circuit altered frozen input')
            if np.any(schedule[:500]) or np.any(schedule[10500:]) or np.any(schedule<0) or not np.isfinite(schedule).all() or schedule.max()*.0001>1:raise ValueError('Input Hz/domain/window invalid')
            if not np.any(e) and np.any(schedule):raise ValueError('Zero evidence created additional sensory input')
            maximum=max(maximum,float(schedule.max()))
            if batch['index']==2:
                with np.load(portable/job['baseline_anchor']['relative_path'],allow_pickle=False) as old:
                    if not np.array_equal(old['input_evidence'],e) or float(old['gain_hz'])!=g:raise ValueError('Original actual-image raw anchor input differs')
            if batch['phase']==DATA_PHASE:
                for slot,item in enumerate(batch['items']):
                    if item is None:continue
                    key=item['index'],item['repeat'];sample=capsule.samples['test_noisy'][item['index']]
                    if key in pathset or tuple([slot,item['source_id'],item['label'],item['noise_level'],job['native_seed']])!=streams[task][key]:raise ValueError('Actual cached R3 stream/label/noise/slot changed')
                    if any(item[n]!=sample[n] for n in ('source_id','label','noise_level')):raise ValueError('Image cache alignment differs')
                    pathset.add(key)
            programs.append(dict(batch=batch['index'],evidence_sha256=hashlib.sha256(np.ascontiguousarray(e).tobytes()).hexdigest(),schedule_sha256=hashlib.sha256(np.ascontiguousarray(schedule).tobytes()).hexdigest(),slots=slots))
        if len(pathset)!=plan['coverage']['native_data_paths']:raise ValueError('Incomplete actual R3 image support')
        records.append(dict(job=job['job'],task=task,point=plan['point'],actual_sensory_training_scope=plan['sensory_training_scope'],native_paths=len(pathset),max_Hz=maximum,programs=programs))
    visual3=[r for r in records if r['task']=='3class' and r['actual_sensory_training_scope']=='visual_TRAIN_only']
    if len(visual3)!=2 or visual3[0]['programs']!=visual3[1]['programs']:raise ValueError('Matched visual factorial inputs differ across neuronal settings')
    result=dict(status='verified_not_submitted',jobs_manifest=bind(jobs),registration=bind(DESIGN),jobs=records,
        planned_native_image_paths=sum(r['native_paths'] for r in records),all_images_in_original_source0_TRAIN=True,
        actual_GPU_utilization_unverified=True,new_human_fits=0,held_human_outcomes_read=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=preflight(args.jobs,args.output)
    print(json.dumps(dict(status=result['status'],paths=result['planned_native_image_paths'])))
