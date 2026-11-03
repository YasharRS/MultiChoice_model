"""Independently audit every assembled source and exact paired input program."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.native_aware_capsule import EvidenceCapsule,batch_input
from behavioral.research.bounded_time_scale_plan import reconstruct_plan,DATA_PHASE
from behavioral.research.bounded_time_scale_validation import checked_reference
from decision.config import WangConfig
from tools.verify_bounded_time_scale_submission import stage_jobs
from tools.collect_bounded_time_scale import controlled_coupling_scope,parent_job
from tools.bounded_time_scale_inventory import ADDITIONS,CODE_ADDITIONS,verify_evidence
from tools.kaggle_parallel_vision import write_json


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def signature(batch):
    return (batch['phase'] if batch['phase'] in ('background_control','rotating_control') else 'data',
        tuple(None if i is None else tuple(i.get(k) for k in ('control','preferred','index','repeat','expected_slot','source_id','noise_level','label')) for i in batch['items']))


def preflight(jobs,output):
    tick,cpu=time.monotonic(),time.process_time();jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent source/input audit')
    manifest=read(jobs);entries=stage_jobs(manifest);checked=[];total=0
    for job in entries:
        controlled_coupling_scope(job)
        spec=job['time_scale_registration']
        if sha(spec['path'])!=spec['sha256']:raise ValueError('Immutable intrinsic design changed')
        design=read(spec['path'])
        for n,d in design['source_sha256'].items():
            if sha(ROOT/n)!=d:raise ValueError('Bound producer/collector source changed: '+n)
        old_jobs=design['qualified_native_jobs']
        if sha(old_jobs['path'])!=old_jobs['sha256']:raise ValueError('Qualified parent manifest changed')
        old=next(j for j in read(old_jobs['path'])['jobs'] if j['native_plan']['candidates'][0]['evidence_case']=='coupling_positive')
        if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Assembled private source changed')
        with zipfile.ZipFile(job['bundle_path']) as archive:
            raw=archive.read('source_manifest.json');source=json.loads(raw)
            if hashlib.sha256(raw).hexdigest()!=job['source_manifest_sha256']:raise ValueError('Source manifest changed')
            if len(archive.namelist())!=len(set(archive.namelist())) or set(archive.namelist())!=set(source['files'])|{'source_manifest.json'}:
                raise ValueError('Uninventoried or duplicate source member')
            for n,d in source['files'].items():
                with archive.open(n) as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()!=d:raise ValueError('Source member changed')
            with zipfile.ZipFile(parent_job(job)['bundle_path']) as original:
                original_manifest=json.loads(original.read('source_manifest.json'))
            if (source['retained_runtime_sha256']!=original_manifest['files']
                    or set(source['files'])!=set(original_manifest['files'])|set(ADDITIONS)|{'input_anchor/activity.npz'}):
                raise ValueError('Retained original runtime or explicit addition whitelist differs')
            for n in ADDITIONS:
                path=ROOT/n if n in CODE_ADDITIONS else Path(job['evidence_origin_manifest']).parent.parent/n
                if source['files'][n]!=sha(path):raise ValueError('Added source/data member differs')
        metadata=read(Path(job['directory'])/'kernel-metadata.json')
        if (metadata['is_private'] is not True or metadata['enable_gpu'] is not True
                or metadata['machine_shape']!='NvidiaTeslaT4'
                or metadata['dataset_sources']!=[job['bundle_input']['ref'],job['private_patch_input']['ref']]):
            raise ValueError('Private exact-input GPU settings differ')
        nb=Path(job['directory'])/metadata['code_file']
        if sha(nb)!=job['notebook_sha256']:raise ValueError('Notebook source changed')
        cells=nbformat.read(nb,as_version=4).cells
        for cell in cells:
            if cell.cell_type=='code':compile(cell.source,str(nb),'exec')
        initial=cells[1].source.split("_base=[p for p in Path('/kaggle/input')")[0]
        scope={};exec(compile(initial,'independent_notebook_literals','exec'),scope)
        expected=dict(job);expected.pop('notebook_sha256',None)
        if scope['JOB']!=expected or scope['OVERLAY']['source_manifest']!=source:raise ValueError('Embedded job/source differs')
        temporary=output.parent/(job['job']+'_assembly_proof.zip')
        if temporary.exists():raise FileExistsError('Preserve an earlier assembly attempt')
        digest=scope['with_heads_file'](job['pilot_base_bundle_path'],job['pilot_base_bundle_sha256'],scope['OVERLAY'],job['private_patch_path'],job['private_patch_input']['sha256'],temporary)
        if digest!=job['bundle_sha256']:raise ValueError('Notebook literal source assembly differs')
        temporary.unlink()  # Exact byte-verified duplicate; canonical immutable ZIP retained.
        caproot=Path(job['evidence_origin_manifest']).parent
        capsule=EvidenceCapsule(caproot,job['evidence_capsule']['manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
        reconstruction=verify_evidence(job,capsule)
        reference=caproot.parent/job['time_scale_CPU_reference']['relative_directory']
        proof,_,_,_=checked_reference(reference,3)
        if sha(reference/'report.json')!=job['time_scale_CPU_reference']['manifest_sha256']:raise ValueError('Combined CPU proof changed')
        plan=reconstruct_plan(job,capsule)
        old_by_signature={signature(b):b for b in old['native_plan']['batches'][3:]}
        cfg=WangConfig(3,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        paths=set();max_hz=0.;programs=[]
        for batch in plan['batches']:
            previous=old['native_plan']['batches'][batch['index']] if batch['index']<3 else old_by_signature[signature(batch)]
            e,g,valid,params,schedule,audit=batch_input(capsule,batch,cfg)
            old_e,old_g,old_valid,old_params,old_schedule,old_audit=batch_input(capsule,previous,cfg)
            if (params.to_dict()!=batch['setting']['circuit'] or g!=old_g or valid!=old_valid
                    or not np.array_equal(e,old_e) or not np.array_equal(schedule,old_schedule)):
                raise ValueError('Evidence, physical streams or sensory input changed with time constants')
            if (np.any(schedule[:500]) or np.any(schedule[10500:]) or np.any(schedule<0)
                    or not np.isfinite(schedule).all() or schedule.max()*.0001>1):
                raise ValueError('Input Hz/Bernoulli domain or physical window invalid')
            max_hz=max(max_hz,float(schedule.max()))
            programs.append(dict(batch=batch['index'],candidate=batch['setting']['id'],phase=batch['phase'],valid_slots=valid,
                input_schedule_sha256=hashlib.sha256(schedule.tobytes()).hexdigest(),same_qualified_reference_input=True,
                circuit_parameters=params.to_dict()))
            if batch['phase']==DATA_PHASE:
                for slot in valid:
                    item=batch['items'][slot];key=batch['setting']['id'],item['index'],item['repeat'],slot
                    if key in paths or item['expected_slot']!=slot:raise ValueError('Repeated/misaligned native path')
                    paths.add(key)
        if len(paths)!=405*len(plan['candidates']):raise ValueError('Incomplete actual input/slot coverage')
        total+=len(paths)
        checked.append(dict(ref=job['kernel_slug'],point_ids=plan['time_scale_point_ids'],planned_native_paths=len(paths),
            all_canonical_batches_checked=len(programs),maximum_input_Hz=max_hz,programs=programs,
            model_evidence_reconstruction=reconstruction,new_case_hash=job['coupling_capsule']['actual_head_sha256'],
            original_plus_new_CPU_cases=13,native_simulation_performed=False))
    if total!=1620:raise ValueError('All four physical points required')
    result=dict(status='verified_not_submitted',recorded_at=datetime.now(timezone.utc).isoformat(),jobs_manifest=bind(jobs),
        all_canonical_input_programs_executed=True,native_data_paths=total,actual_new_native_paths=0,records=checked,
        source_manifest_and_notebook_literals_verified=True,private_model_only_payloads_verified=True,
        new_value_CUDA_and_actual_GPU_utilization_still_require_worker_gates=True,
        process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=preflight(a.jobs,a.output);print(json.dumps(dict(status=r['status'],planned_native_paths=r['native_data_paths'])))
