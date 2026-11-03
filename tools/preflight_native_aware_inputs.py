"""Build an isolated new capsule and check both exact paired input plans."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
from copy import deepcopy
import argparse,json,sys,time,shutil,hashlib
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.native_aware_plan import make_plan,dispatch,DATA_PHASE,NATIVE_SEED
from bridge.native_aware_capsule import EvidenceCapsule,batch_input,EXTRA_MANIFEST_SHA256
from bridge.incumbent_wang_capsule import EvidenceCapsule as OldCapsule,batch_input as old_input
from decision.config import WangConfig
from tools.native_aware_source import derive
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(s):
    if bind(s['path'])!=s:raise ValueError('Frozen native-aware preflight input changed')
    return read(s['path'])


def preflight(preparation,review,output):
    cpu,tick=time.process_time(),time.monotonic();preparation,review,output=map(lambda p:Path(p).resolve(),(preparation,review,output))
    if output.exists() or not output.is_relative_to((ROOT.parent/'work').resolve()):raise ValueError('Fresh isolated work folder required')
    prep=read(preparation);seal=read(review);reg=bound(prep['registration'])
    if seal['status']!='verified_inputs_ready_native_packaging_not_submitted' or seal['preparation']!=bind(preparation):raise ValueError('Independent coupling input review required')
    for kind in ('gpu','validation'):
        old=ROOT/('behavioral/research/incumbent_wang_'+kind+'.py');new=ROOT/('behavioral/research/native_aware_'+kind+'.py')
        if derive(old.read_bytes())!=new.read_bytes():raise ValueError('A native numerical source function changed')
    job=bound(reg['protected_parent_jobs'])['jobs'][0];parent=Path(reg['base_human_capsule']['path']).parent
    output.mkdir(parents=True);capsule_root=output/'capsule';capsule_root.mkdir()
    for name in ('evidence_inputs','human_evidence'):
        source=parent.parent/name
        if not source.is_relative_to((ROOT.parent/'work').resolve()):raise ValueError('Declared parent source outside preserved work')
        shutil.copytree(source,capsule_root/name)
    extra=capsule_root/'coupling_evidence';extra.mkdir()
    mpath=preparation.parent/'portable_manifest.json'
    if sha(mpath)!=EXTRA_MANIFEST_SHA256:raise ValueError('Extra manifest changed from source-bound declaration')
    shutil.copyfile(mpath,extra/'manifest.json')
    for case in prep['points']:
        folder=extra/case['point']['evidence_case'];folder.mkdir()
        for name,spec in case['payload'].items():
            if sha(spec['path'])!=spec['sha256']:raise ValueError('Reviewed case payload changed')
            shutil.copyfile(spec['path'],folder/name)
    cap=EvidenceCapsule(capsule_root/'human_evidence',reg['base_human_capsule']['sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
    old=OldCapsule(parent,reg['base_human_capsule']['sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
    cfg=WangConfig(3,batch_size=20,seed=NATIVE_SEED,stim_on_ms=50,stim_off_ms=1050)
    reference=job['native_plan']['reference_candidate'];plans=[]
    for point in prep['points']:
        case=point['point']['evidence_case'];candidate=deepcopy(reference)
        candidate.update(id=point['point']['id'],evidence_case=case,contrast=.25,mapping_sha256=point['payload']['head.npy']['sha256'])
        owner=dict(reg['original_pilot_owner'],logical_candidate_id=candidate['id'])
        plan=make_plan(cap,reference,candidate,owner,reg['native_image_indices']);dispatch(plan)
        before=batch_input(cap,plan['batches'][2],cfg);prior=old_input(old,job['native_plan']['batches'][2],cfg)
        if any(not np.array_equal(before[i],prior[i]) for i in (0,4)) or before[1:4]!=prior[1:4]:raise ValueError('Old raw replay input changed')
        records=[];lookup={(x['parent_batch']):x for x in point['batches']};data=[b for b in plan['batches'] if b['phase']==DATA_PHASE]
        if len(data)!=len(point['batches']):raise ValueError('Canonical input batch count changed')
        for batch,expected in zip(data,point['batches']):
            e,g,valid,parameters,schedule,audit=batch_input(cap,batch,cfg)
            if hashlib.sha256(schedule.tobytes()).hexdigest()!=expected['input_schedule_sha256'] or valid!=expected['valid_slots']:
                raise ValueError('New capsule/plan changed the independently reviewed input schedule')
            if parameters.to_dict()!=reference['circuit']:raise ValueError('Wang circuit changed while testing the link')
            records.append(dict(index=batch['index'],maximum_input_Hz=float(schedule.max()),actual_mapping_sha256=audit['spec']['mapping_sha256']))
        ppath=output/(case+'_plan.json');write_json(ppath,plan)
        plans.append(dict(candidate=candidate,owner=owner,image_indices=reg['native_image_indices'],plan=bind(ppath),
                          canonical_batches=len(plan['batches']),data_programs_checked=405,inputs=records))
    files=[]
    for p in sorted(capsule_root.rglob('*')):
        if p.is_file():files.append(dict(relative=p.relative_to(capsule_root).as_posix(),**bind(p),bytes=p.stat().st_size))
    source_names=('tools/preflight_native_aware_inputs.py','tools/native_aware_source.py','bridge/native_aware_capsule.py',
        'behavioral/research/native_aware_plan.py','behavioral/research/native_aware_gpu.py','behavioral/research/native_aware_validation.py')
    result=dict(schema='native_aware_K3_capsule_plan_preflight_v29',status='capsule_and_all_input_programs_verified_not_native_submitted',
        recorded_at=datetime.now(timezone.utc).isoformat(),preparation=bind(preparation),independent_data_review=bind(review),
        extra_manifest_sha256=EXTRA_MANIFEST_SHA256,capsule_root=str(capsule_root),files=files,plans=plans,
        source_sha256={n:sha(ROOT/n) for n in source_names},native_numerical_statements_preserved_with_declared_scope_metadata_changes=True,exact_old_raw_anchor_input_reproduced=True,
        planned_actual_R3_paths=810,new_actual_native_paths=0,new_human_fits=0,
        actual_CPU_CUDA_source_both_GPU_and_quota_still_required=True,human_fit_accepted=False,goal_complete=False,
        process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'preflight.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preparation',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=preflight(a.preparation,a.review,a.output);print(json.dumps(dict(status=result['status'],planned_R3_paths=810)))
