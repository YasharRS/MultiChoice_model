"""Independently check assembled fixed-parameter precision inputs before upload."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import argparse,ast,hashlib,io,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.drive_time_capsule import DriveTimeEvidenceCapsule,batch_input
from behavioral.research.native_precision_plan import reconstruct_plan,DATA_PHASE,NATIVE_SEED
from tools.collect_native_precision import controlled_coupling_scope,parent_job
from tools.native_precision_inventory import ADDITIONS,verify_evidence,executed_cases,transported_cases,source_patch_job
from tools.upload_private_wang_bundles import validate
from tools.kaggle_parallel_vision import prepare_job,write_json
from tools.fit_pooled_observation import read_native
from decision.config import WangConfig


def require(value,message):
    if not value:raise ValueError(message)


def binding(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def bound(ref):
    require(binding(ref['path'])==ref,'Immutable input identity changed')
    return read(ref['path'])


def check(jobs,output):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent preflight')
    tick,cpu=time.monotonic(),time.process_time();manifest=read(jobs)
    require(len(manifest['jobs'])==6 and len({j['account'] for j in manifest['jobs']})==6,'Six isolated account shards required')
    reg=bound(manifest['jobs'][0]['human_bridge_registration'])
    executed,transported=executed_cases(reg),transported_cases(reg)
    original,matched,reference=map(bound,(reg['original_gain_bank'],reg['matched_gain_bank'],reg['reference_bank']))
    old={'original':{(c['task'],c['context']):c for c in original['candidates']},
         'mean_matched':{(c['task'],c['context']):c for c in matched['candidates']}}
    reference_rows={}
    for task in executed:
        entry=next(j for j in reference['jobs'] if j['task']==task)
        require(sha(entry['endpoint_path'])==entry['endpoint_sha256'] and entry['readout_eligible'],'Cached actual reference changed')
        rows=[r for r in read_native(entry['endpoint_path']) if r['split']=='test_noisy' and r['repeat'] in (0,1,2)]
        lookup={(r['index'],r['repeat']):r for r in rows}
        require(len(rows)==len(lookup)==3*{'3class':540,'4class':720}[task],'Actual reference R3 incomplete')
        reference_rows[task]=lookup
    seen=set();records=[];source_cache={}
    for job in manifest['jobs']:
        scope=controlled_coupling_scope(job);validate(source_patch_job(job));prepare_job(job)
        assembly,base,patch=job['bundle_assembly'],job['bundle_input'],job['private_patch_input']
        require(assembly['kind']=='private_base_plus_small_reviewed_patch_v1' and base['is_private'] is True
                and base['version']==1 and base['ref'].split('/')[0]==job['account'],'Explicit owned private base required')
        require(sha(job['pilot_base_bundle_path'])==base['sha256']==assembly['base_sha256']
                and patch['sha256']==assembly['patch_sha256'] and job['bundle_sha256']==assembly['final_sha256'],'Private parts/final identity differs')
        require(assembly['assembler_sha256']==sha(ROOT/'tools/wang_source_overlay.py')
                and assembly['patch_assembler_sha256']==sha(ROOT/'tools/human_head_payload.py'),'Qualified assembly interpretation changed')
        require(job['varied_sensory_dimensions']==job['varied_intrinsic_dimensions']==job['changed_parameters']==[]
                and not job['snn_training'] and job['new_unique_intrinsic_parameter_points']==0,'This stage must not add a model parameter point')
        task=job['tasks'][0];parent=parent_job(job);bundle=job['bundle_path']
        require(sha(bundle)==job['bundle_sha256'],'Assembled source changed')
        if bundle not in source_cache:
            with zipfile.ZipFile(bundle) as z:
                source=json.loads(z.read('source_manifest.json'))
                require(set(z.namelist())==set(source['files'])|{'source_manifest.json'}
                        and len(z.namelist())==len(set(z.namelist())),'Duplicate/undeclared source member')
                for name,digest in source['files'].items():
                    with z.open(name) as stream:require(hashlib.file_digest(stream,'sha256').hexdigest()==digest,'Source member differs: '+name)
                with zipfile.ZipFile(job['private_patch_path']) as p,zipfile.ZipFile(job['pilot_base_bundle_path']) as b:
                    pm=json.loads(p.read('source_manifest.json'));bm=json.loads(b.read('source_manifest.json'))
                    require(pm['schema']=='qualified_private_code_head_patch_v1','Wrong patch artifact type')
                    for name,digest in source['files'].items():require(pm['files'].get(name,bm['files'].get(name))==digest,'Assembled member not in private parts')
                with zipfile.ZipFile(parent['bundle_path']) as p:prior=json.loads(p.read('source_manifest.json'))
                require(source['retained_runtime_sha256']==prior['files'] and all(source['files'][n]==d for n,d in prior['files'].items()),'Protected original runtime changed')
                require(set(source['files'])==set(prior['files'])|set(ADDITIONS)|{'input_anchor/activity.npz'}|
                        {n for n in source['files'] if n.startswith('human_evidence/')},'Undeclared extension')
                require(source['human_supervision_used'] and not source['raw_human_records_included'] and not source['human_response_targets_included'],'Human transport scope differs')
                for name in ADDITIONS:require(source['files'][name]==sha(ROOT/name),'Added source changed: '+name)
                functions=lambda tree:{f.name:ast.dump(f,include_attributes=False) for f in tree.body if isinstance(f,ast.FunctionDef)}
                require(functions(ast.parse(z.read('behavioral/research/human_bridge_gpu.py')))==
                        functions(ast.parse(z.read('behavioral/research/native_precision_gpu.py'))),'Full-Wang numerical/process/save function changed')
            root=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']/('portable_'+task)
            cap=DriveTimeEvidenceCapsule(root/'human_evidence',job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
            source_cache[bundle]=cap,verify_evidence(job,cap)
        cap,proof=source_cache[bundle];plan=reconstruct_plan(job,cap)
        # Check gains independently for both frozen rules even when they share a source ZIP.
        proof=verify_evidence(job,cap)
        require(set(cap.human_contexts)==set(transported[task]) and plan['coverage']['contexts']==executed[task],'Transport and execution scopes differ')
        prepared=bound(job['precision_input_preparation'])
        registered=next(p for p in prepared['plans'] if p['account']==job['account'])
        require(bound(registered['plan'])==plan,'Static physical stream plan changed')
        cfg=WangConfig(int(task[0]),batch_size=20,seed=NATIVE_SEED,stim_on_ms=50,stim_off_ms=1050)
        maximum=0.;anchor=False;checked=0
        for batch in plan['batches']:
            e,g,valid,_,schedule,audit=batch_input(cap,batch,cfg)
            require(not schedule[:500].any() and not schedule[10500:].any(),'Sensory clock/window changed')
            require(not e[[s for s in range(20) if s not in valid]].any(),'Padding emitted evidence')
            require(audit['original_visual_scale95']==cap.manifest['fixed_visual_positive_scale95'] and not audit['image_normalization'],'Static scale/image normalization changed')
            maximum=max(maximum,float(e.max()*g))
            if batch['phase']=='baseline_anchor':
                with zipfile.ZipFile(bundle) as z,np.load(io.BytesIO(z.read('input_anchor/activity.npz')),allow_pickle=False) as a:
                    np.testing.assert_array_equal(a['input_evidence'],e);np.testing.assert_array_equal(a['gain_hz'],g)
                anchor=True
            if batch['phase']==DATA_PHASE:
                for slot,item in enumerate(batch['items']):
                    if item is None:continue
                    actual=reference_rows[task][item['index'],plan['reference_repeat']]
                    require(slot==actual['slot'] and actual['native_seed']==NATIVE_SEED and all(item[k]==actual[k] for k in ('index','repeat','source_id','label','noise_level','split')),'New stream differs from actual paired reference')
                    require(len({(reference_rows[task][item['index'],r]['native_seed'],reference_rows[task][item['index'],r]['slot']) for r in (0,1,2)})==3,'Duplicate same-image streams cannot create R3')
                    checked+=1
        for c in plan['candidates']:
            name=c['evidence_case'];key=task,plan['gain_rule'],plan['reference_repeat'],name
            require(key not in seen,'Duplicated extension');seen.add(key)
            previous=old[plan['gain_rule']][task,name]
            require(previous['image_indices']==plan['coverage']['image_indices_by_context'][name] and sha(previous['endpoint_path'])==previous['endpoint_sha256'],'Cached R1 scope/bytes changed')
            require({k:v for k,v in c.items() if k!='id'}=={k:v for k,v in previous['candidate'].items() if k!='id'},'A frozen model parameter changed')
        require(checked==plan['coverage']['native_data_paths'] and maximum*.0001<1 and anchor,'Physical path/input/anchor check failed')
        records.append(dict(ref=job['kernel_slug'],profile=job['profile'],scope=scope,source_bundle_sha256=job['bundle_sha256'],
            frozen_evidence_proof=proof,canonical_batches=len(plan['batches']),native_data_paths=checked,
            maximum_Poisson_step_probability=maximum*.0001,old_anchor_input_exact=True,
            actual_CUDA_still_requires_new_worker_gates=True))
    expected={(a['task'],a['gain_rule'],a['repeat'],n) for a in reg['allocation'] for n in executed[a['task']]}
    require(seen==expected and sum(r['native_data_paths'] for r in records)==1500,'Exact thirty entries/1500new paths required')
    result=dict(schema='independent_six_account_fixed_parameter_precision_preflight_v1',status='verified_not_submitted',
        jobs_manifest=binding(jobs),jobs=records,no_new_parameter_point=True,new_training=False,new_fits=0,new_native_paths=0,
        raw_human_rows_or_targets_included=False,source_sha256=sha(__file__),actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=check(a.jobs,a.output);print(dict(status=r['status'],jobs=len(r['jobs']),planned_new_paths=1500,actual_CUDA_verified=False))
