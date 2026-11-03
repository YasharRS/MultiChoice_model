"""Independent assembled source/input audit before any private upload/submit."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import nbformat
from behavioral.pilot.common import read,sha
from bridge.native_aware_capsule import EvidenceCapsule,batch_input,EXTRA_MANIFEST_SHA256
from behavioral.research.native_aware_plan import reconstruct_plan,DATA_PHASE
from decision.config import WangConfig
from tools.verify_native_aware_submission import stage_jobs
from tools.collect_native_aware_coupling import controlled_coupling_scope,parent_job
from tools.native_aware_inventory import ADDITIONS,CODE_ADDITIONS,DATA_ADDITIONS,verify_evidence
from tools.native_aware_payload import with_heads_file
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(s):
    if bind(s['path'])!=s:raise ValueError('Sealed assembled-input proof changed')
    return read(s['path'])


def preflight(jobs,output):
    tick,cpu=time.monotonic(),time.process_time();jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every assembled-source preflight')
    manifest=read(jobs);entries=stage_jobs(manifest);checked=[]
    for job in entries:
        controlled_coupling_scope(job)
        design=bound(job['native_aware_registration'])
        for n,d in design['source_sha256'].items():
            if sha(ROOT/n)!=d:raise ValueError('Frozen worker/verifier/assembler source changed: '+n)
        if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Assembled private ZIP changed')
        with zipfile.ZipFile(job['bundle_path']) as z:
            raw=z.read('source_manifest.json');source=json.loads(raw)
            if hashlib.sha256(raw).hexdigest()!=job['source_manifest_sha256']:raise ValueError('Source manifest bytes changed')
            if len(z.namelist())!=len(set(z.namelist())) or set(z.namelist())!=set(source['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried source member')
            for name,d in source['files'].items():
                with z.open(name) as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()!=d:raise ValueError('Source member changed')
            parent=parent_job(job)
            with zipfile.ZipFile(parent['bundle_path']) as old:original=json.loads(old.read('source_manifest.json'))
            if source['retained_runtime_sha256']!=original['files'] or source['verified_parent_bundle_sha256']!=parent['bundle_sha256']:raise ValueError('Logical reference lineage differs')
            if set(source['files'])!=set(original['files'])|set(ADDITIONS)|{'input_anchor/activity.npz'}:raise ValueError('Source addition whitelist differs')
            for n in ADDITIONS:
                p=ROOT/n if n in CODE_ADDITIONS else Path(job['evidence_origin_manifest']).parent.parent/n
                if source['files'][n]!=sha(p):raise ValueError('Added code/data source differs: '+n)
        metadata=read(Path(job['directory'])/'kernel-metadata.json')
        if (metadata['is_private'] is not True or metadata['enable_gpu'] is not True or metadata['machine_shape']!='NvidiaTeslaT4'
                or metadata['dataset_sources']!=[job['bundle_input']['ref'],job['private_patch_input']['ref']]):raise ValueError('Private exact-input GPU settings differ')
        nb=Path(job['directory'])/metadata['code_file']
        if sha(nb)!=job['notebook_sha256']:raise ValueError('Source notebook changed')
        cells=nbformat.read(nb,as_version=4).cells
        for cell in cells:
            if cell.cell_type=='code':compile(cell.source,str(nb),'exec')
        # The literal assembler is executed, without any Kaggle bootstrap or GPU.
        initial=cells[1].source.split("_base=[p for p in Path('/kaggle/input')")[0]
        scope={};exec(compile(initial,'independent_frozen_notebook_literals','exec'),scope)
        expected=dict(job);expected.pop('notebook_sha256',None)
        if scope['JOB']!=expected or scope['OVERLAY']['source_manifest']!=source:raise ValueError('Notebook job literals differ')
        temporary=output.parent/(job['job']+'_independent_assembly.zip')
        if temporary.exists():raise FileExistsError('Do not overwrite an earlier assembly proof')
        digest=scope['with_heads_file'](job['pilot_base_bundle_path'],job['pilot_base_bundle_sha256'],scope['OVERLAY'],job['private_patch_path'],job['private_patch_input']['sha256'],temporary)
        if digest!=job['bundle_sha256']:raise ValueError('Notebook literal source assembly differs')
        temporary.unlink()  # Byte-verified duplicate; retained canonical ZIP remains.
        cap=EvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
        reconstruction=verify_evidence(job,cap)
        plan=reconstruct_plan(job,cap);cfg=WangConfig(3,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        prior=bound(design['independent_input_preflight']);prepared=bound(prior['preparation'])
        point=next(p for p in prepared['points'] if p['point']['id']==plan['candidates'][0]['id'])
        expected_programs=iter(point['batches']);seen=set();count=0;maximum=0.
        for batch in plan['batches']:
            evidence,gain,valid,parameters,schedule,audit=batch_input(cap,batch,cfg)
            if parameters.to_dict()!=plan['reference_candidate']['circuit']:raise ValueError('Wang changed in a coupling-only study')
            if np.any(schedule[:500]) or np.any(schedule[10500:]) or np.any(schedule<0) or schedule.max()*.0001>1:raise ValueError('Sensory domain/clock violated')
            maximum=max(maximum,float(schedule.max()));count+=1
            if batch['phase']==DATA_PHASE:
                p=next(expected_programs)
                if hashlib.sha256(schedule.tobytes()).hexdigest()!=p['input_schedule_sha256'] or valid!=p['valid_slots']:raise ValueError('Reviewed paired schedule changed')
                for s in valid:
                    item=batch['items'][s];key=item['index'],item['repeat'],s
                    if key in seen or item['expected_slot']!=s:raise ValueError('Duplicate or shifted native stream')
                    seen.add(key)
        if next(expected_programs,None) is not None or len(seen)!=405:raise ValueError('Input coverage incomplete')
        checked.append(dict(ref=job['kernel_slug'],candidate=plan['candidates'][0]['id'],planned_native_paths=len(seen),
            all_canonical_batches_checked=count,maximum_input_Hz=maximum,model_evidence_reconstruction=reconstruction,
            new_case_hash=job['coupling_capsule']['actual_head_sha256'],native_simulation_performed=False))
    proof=dict(status='verified_not_submitted',recorded_at=datetime.now(timezone.utc).isoformat(),jobs_manifest=bind(jobs),
        all_canonical_input_programs_executed=True,native_data_paths=810,actual_new_native_paths=0,records=checked,
        source_manifest_and_notebook_literals_verified=True,private_model_only_payloads_verified=True,
        native_CPU_CUDA_and_actual_GPU_utilization_still_require_worker_gates=True,
        process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(output,proof);return proof


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=preflight(a.jobs,a.output);print(json.dumps(dict(status=result['status'],planned_native_paths=810)))
