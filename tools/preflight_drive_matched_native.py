"""Independent assembled-source/input check before private gain-control runs."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import argparse,ast,hashlib,io,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.drive_time_capsule import DriveTimeEvidenceCapsule,batch_input
from behavioral.research.drive_matched_native_plan import reconstruct_plan,DATA_PHASE
from tools.collect_drive_matched_native import controlled_coupling_scope,parent_job
from tools.drive_matched_native_inventory import ADDITIONS,verify_evidence,selected_cases,source_patch_job
from tools.upload_private_wang_bundles import validate
from tools.kaggle_parallel_vision import prepare_job,write_json
from decision.config import WangConfig


def require(value,message):
    if not value:
        raise ValueError(message)


def binding(path):
    return dict(path=str(Path(path).resolve()),sha256=sha(path))


def check(jobs,output):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each independent assembled preflight')
    tick,cpu=time.monotonic(),time.process_time();manifest=read(jobs)
    require(len(manifest['jobs'])==6 and len({j['account'] for j in manifest['jobs']})==6,
            'Six isolated account shards required')
    reg=manifest['jobs'][0]['human_bridge_design'];expected=selected_cases(reg)
    require(sha(manifest['jobs'][0]['human_bridge_registration']['path'])==manifest['jobs'][0]['human_bridge_registration']['sha256'],
            'Control registration changed')
    previous=read(reg['native_TRAIN_review']['path'])
    require(previous['status']=='verified','Actual old-gain choice bank required')
    oldbank=read(previous['native_bank']['path'])
    old={(c['task'],c['context']):c for c in oldbank['candidates']}
    owners=read(ROOT/'dist/kaggle_parallel_vision/20261031t201300z-drive-time-native-20261102t182724z/jobs_manifest.json')
    owners={j['account']:j for j in owners['jobs']}
    seen=set();records=[];source_cache={}
    for job in manifest['jobs']:
        scope=controlled_coupling_scope(job);validate(source_patch_job(job));prepare_job(job)
        assembly=job['bundle_assembly'];base=job['bundle_input'];patch=job['private_patch_input']
        require(assembly['kind']=='private_base_plus_small_reviewed_patch_v1' and base['is_private'] is True and base['version']==1,
                'Explicit existing private base plus own private patch required')
        require(sha(job['pilot_base_bundle_path'])==base['sha256']==assembly['base_sha256'] and
                patch['sha256']==assembly['patch_sha256'] and job['bundle_sha256']==assembly['final_sha256'],
                'Private base/patch/final identity changed')
        require(assembly['assembler_sha256']==sha(ROOT/'tools/wang_source_overlay.py') and
                assembly['patch_assembler_sha256']==sha(ROOT/'tools/human_head_payload.py'),
                'Qualified immutable assembly interpretation changed')
        task=job['tasks'][0];parent=parent_job(job)
        require(job['profile']==owners[job['account']]['profile'] and job['bundle_input']==owners[job['account']]['bundle_input'],
                'Wrong isolated profile or private base owner/version')
        require(job['varied_sensory_dimensions']==['gain'] and job['varied_intrinsic_dimensions']==[] and not job['snn_training'],
                'Only the explicit global sensory gain may vary')
        bundle=job['bundle_path']
        require(sha(bundle)==job['bundle_sha256'],'Assembled source archive changed')
        if bundle not in source_cache:
            with zipfile.ZipFile(bundle) as z:
                source=json.loads(z.read('source_manifest.json'))
                require(set(z.namelist())==set(source['files'])|{'source_manifest.json'} and len(z.namelist())==len(set(z.namelist())),
                        'Duplicate or undeclared source member')
                for name,digest in source['files'].items():
                    with z.open(name) as stream:
                        require(hashlib.file_digest(stream,'sha256').hexdigest()==digest,'Source member changed: '+name)
                with zipfile.ZipFile(job['private_patch_path']) as patchzip,zipfile.ZipFile(job['pilot_base_bundle_path']) as basezip:
                    pm=json.loads(patchzip.read('source_manifest.json'));bm=json.loads(basezip.read('source_manifest.json'))
                    require(pm['schema']=='qualified_private_code_head_patch_v1' and
                            pm['package_role']=='qualified_code_and_human_heads_overlay_v1', 'Wrong patch artifact schema')
                    for name,digest in source['files'].items():
                        require(pm['files'].get(name,bm['files'].get(name))==digest,'Final member differs from private input parts')
                with zipfile.ZipFile(parent['bundle_path']) as p:
                    prior=json.loads(p.read('source_manifest.json'))
                require(source['retained_runtime_sha256']==prior['files'] and all(source['files'][n]==v for n,v in prior['files'].items()),
                        'Original neuronal/runtime source changed')
                require(set(source['files'])==set(prior['files'])|set(ADDITIONS)|{'input_anchor/activity.npz'}|
                        {n for n in source['files'] if n.startswith('human_evidence/')},'Undeclared runtime extension')
                require(source['human_supervision_used'] and not source['raw_human_records_included'] and not source['human_response_targets_included'],
                        'Human supervision/transport scope changed')
                for name in ADDITIONS:
                    require(source['files'][name]==sha(ROOT/name),'Added interpretation source changed')
                oldast=ast.parse(z.read('behavioral/research/human_bridge_gpu.py'))
                newast=ast.parse(z.read('behavioral/research/drive_matched_native_gpu.py'))
                functions=lambda tree:{f.name:ast.dump(f,include_attributes=False) for f in tree.body if isinstance(f,ast.FunctionDef)}
                require(functions(oldast)==functions(newast),'A full-Wang numerical/process/save function changed')
            root=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']/('portable_'+task)
            cap=DriveTimeEvidenceCapsule(root/'human_evidence',job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
            proof=verify_evidence(job,cap)
            source_cache[bundle]=(cap,proof)
        cap,proof=source_cache[bundle];plan=reconstruct_plan(job,cap)
        require(set(cap.human_contexts)==set(expected[task]),'Transported selected head bank changed')
        cfg=WangConfig(int(task[0]),batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        maximum=0.;anchor=False
        for batch in plan['batches']:
            e,g,valid,_,schedule,audit=batch_input(cap,batch,cfg)
            require(not schedule[:500].any() and not schedule[10500:].any(),'Sensory input clock/window changed')
            require(not e[[s for s in range(20) if s not in valid]].any(),'Padding emitted sensory evidence')
            require(audit['original_visual_scale95']==cap.manifest['fixed_visual_positive_scale95'] and not audit['image_normalization'],
                    'Visual scale replaced or an image normalized')
            maximum=max(maximum,float(e.max()*g))
            if batch['phase']=='baseline_anchor':
                with zipfile.ZipFile(bundle) as z,np.load(io.BytesIO(z.read('input_anchor/activity.npz')),allow_pickle=False) as a:
                    np.testing.assert_array_equal(a['input_evidence'],e)
                    np.testing.assert_array_equal(a['gain_hz'],g)
                anchor=True
        for candidate in plan['candidates']:
            name=candidate['evidence_case'];key=task,name
            require(key not in seen,'A frozen head was duplicated across account shards');seen.add(key)
            previous=old[key]
            require(previous['image_indices']==plan['coverage']['image_indices_by_context'][name] and
                    sha(previous['endpoint_path'])==previous['endpoint_sha256'],'Paired cached control changed')
            restored=dict(candidate,id=previous['candidate']['id'],gain=previous['candidate']['gain'])
            require(restored==previous['candidate'],'Something other than the global gain/head displayID changed')
        require(maximum*.0001<1 and anchor,'Physical source domain/old raw-input anchor invalid')
        records.append(dict(ref=job['kernel_slug'],profile=job['profile'],scope=scope,
                            source_bundle_sha256=job['bundle_sha256'],frozen_evidence_proof=proof,
                            canonical_batches=len(plan['batches']),native_data_paths=plan['coverage']['native_data_paths'],
                            maximum_Poisson_step_probability=maximum*.0001,old_anchor_input_exact=True,
                            actual_CUDA_still_requires_new_worker_gates=True))
    require(seen=={(t,n) for t,names in expected.items() for n in names} and sum(r['native_data_paths'] for r in records)==1005,
            'All19fixedheads/1005newnativepaths required')
    result=dict(schema='independent_six_account_drive_matched_input_preflight_v1',status='verified_not_submitted',
                jobs_manifest=binding(jobs),jobs=records,all19weights_unchanged=True,only_registered_TRAIN_global_gain_changed=True,
                raw_human_rows_or_targets_included=False,new_fits=0,new_native_paths=0,source_sha256=sha(__file__),
                actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
                human_fit_accepted=False,goal_complete=False)
    write_json(output,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=check(a.jobs,a.output);print(dict(status=r['status'],jobs=len(r['jobs']),paths=1005,actual_CUDA_verified=False))
