"""Preserve native verifier mathematics, explicitly change supervised scope."""
import ast
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.incumbent_wang_source import ROUTES

SCOPE='''def controlled_coupling_scope(job):
    require(job.get('current_incumbent_Wang_transfer_v29') is True
        and job.get('current_native_critic_Wang_GP_v29') is False
        and job.get('current_Wang_BO_initial_v29') is False and job.get('current_Wang_BO_adaptive_v29') is False
        and job.get('native_execution')==BACKEND and job.get('required_GPU_workers')==2
        and job.get('native_seed')==NATIVE_SEED and job.get('recurrent_fitting') is True
        and job.get('human_supervised_connector') is True and job.get('snn_training') is False
        and job.get('human_data_uploaded') is False,'Explicit separate incumbent human-TRAIN scope required')
    parent=parent_job(job)
    for name in ('expected_checkpoint_sha256','snn_case_identity','decision_readout'):
        require(job[name]==parent[name],'Frozen original identity changed: '+name)
    require(job['native_plan']['reference_candidate']==parent['native_plan']['candidates'][0],'Visual raw anchor changed')
    binding=job['incumbent_native_registration'];require(sha(binding['path'])==binding['sha256'],'Native incumbent design changed')
    design=read(binding['path']);require(design==job['incumbent_native_design'],'Native incumbent declaration differs')
    original=design['incumbent_registration'];require(sha(original['path'])==original['sha256'],'Registered incumbent proposal changed')
    registered=read(original['path'])
    require(design['settings']==registered['comparison'] and design['image_indices']==registered['native_image_indices']
        and design['owner']['context']=='source_0' and job['account']==design['account'] and job['profile']==design['profile'],
        'Model, input membership or registered account changed')
    require(job['human_bridge_registration']==binding and design['contexts']==['source_0']
        and job['evidence_capsule']['relative_directory']=='human_evidence','Explicit single supervised head required')
    require(sha(job['deployment_lock'])==job['deployment_lock_sha256']==job['evaluation_lock_sha256'],'Locked output policy changed')
    return dict(scope='One protected source_0 human-TRAIN head, paired baseline/relative-Wang perturbation, actual R3',
        human_supervised_connector=True,context='source_0',absolute_factorial_established=False,
        SNN_and_connector_weights_frozen=True,raw_human_targets_uploaded=False,goal_complete=False)
'''

COLLECT='''def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent incumbent native review')
    manifest,deployment=read(jobs),read(state)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==1
        and manifest['jobs'][0]['tasks']==['3class'],'One explicit two-arm K3 incumbent job required')
    output.mkdir(parents=True);job=manifest['jobs'][0]
    entry=verify(job,deployment['jobs'][job['job']],state.parent,output);candidates=[]
    if entry['status']=='verified':
        rows=[json.loads(s) for s in Path(entry['endpoint_path']).read_text().splitlines() if s.strip()]
        for candidate in job['native_plan']['candidates']:
            selected=sorted([r for r in rows if r['phase']==DATA_PHASE and r['candidate']==candidate['id']],key=lambda r:(r['index'],r['repeat']))
            ids=job['native_plan']['coverage']['image_indices']
            require(len(selected)==3*len(ids) and {(r['index'],r['repeat']) for r in selected}=={(i,r) for i in ids for r in (0,1,2)},'Each arm requires actual complete R3')
            path=output/(candidate['id']+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for row in selected:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\\n')
            h=str(job['decision_readout']['threshold_hz']);background=entry['background_crossings'][candidate['id']][h]
            preferred=entry['preferred_controls'][candidate['id']][h]
            candidates.append(dict(task='3class',context='source_0',candidate=candidate,endpoint_path=str(path.resolve()),endpoint_sha256=sha(path),
                readout_eligible=background<=1 and preferred['eligible'],background_crossings=background,preferred_control=preferred,
                native_paths=len(selected),image_indices=ids,native_repeats_per_image=3,human_supervised_connector=True,
                full_presented_stimulus_coverage=False,final_R10_confirmation=False))
    paths=sum(c['native_paths'] for c in candidates)
    result=dict(schema='protected_K3_incumbent_paired_Wang_R3_bank_v29',status='verified' if entry['status']=='verified' and paths==810 else 'incomplete_or_invalid',
        run_id=manifest['run_id'],jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),jobs=[entry],candidates=candidates,
        native_data_paths=paths,human_supervised_connector=True,absolute_factorial_established=False,physical_validation_is_not_human_fit=True,
        human_fit_accepted=False,goal_complete=False,full_presented_stimulus_coverage=False,final_R10_confirmation=False)
    write(output/'comparison.json',result);return result
'''


def derive(root):
    root=Path(root);raw=(root/'tools/collect_native_critic_wang.py').read_text()
    nodes={n.name:n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}
    parent=ast.get_source_segment(raw,nodes['parent_job'])
    original=ast.get_source_segment(raw,nodes['verify']);verify=original
    for a,b in ROUTES.items():verify=verify.replace(a,b).replace(a.replace('.','/')+'.py',b.replace('.','/')+'.py')
    old="capsule=EvidenceCapsule(_io_path(portable/'evidence_inputs')"
    new="capsule=EvidenceCapsule(_io_path(portable/'human_evidence')"
    if verify.count(old)!=1:raise ValueError('Unknown independent capsule construction')
    verify=verify.replace(old,new)
    recovered=verify.replace(new,old)
    for a,b in reversed(list(ROUTES.items())):recovered=recovered.replace(b,a).replace(b.replace('.','/')+'.py',a.replace('.','/')+'.py')
    if ast.dump(ast.parse(recovered),include_attributes=False)!=ast.dump(ast.parse(original),include_attributes=False):
        raise ValueError('A numerical, source-integrity, count, readout, replay or CUDA check changed')
    header='''"""Independent native verifier for the explicitly human-trained K3 incumbent."""
import argparse,hashlib,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.collect_locked_full_pilot import *
from tools.windows_artifact_inventory import Inventory
from tools.incumbent_wang_inventory import ADDITIONS,PrivateSourceInventory,verify_evidence
from behavioral.research.incumbent_wang_plan import reconstruct_plan,STAGE,DATA_PHASE,NATIVE_SEED,BACKEND
from behavioral.research.incumbent_wang_validation import validate_rows,verify_old_anchor
from bridge.incumbent_wang_capsule import EvidenceCapsule
from tools.vision_artifacts import _io_path
STAGES={STAGE:('Wang_context_GP_coverage',None)}
'''
    tail='''if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],native_data_paths=r['native_data_paths'],errors=r['jobs'][0]['errors'])))
    raise SystemExit(0 if r['status']=='verified' else 2)
'''
    result='\n\n'.join((header,parent,SCOPE,verify,COLLECT,tail))+'\n';ast.parse(result);return result.encode()


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];p=root/'tools/collect_incumbent_wang.py'
    if p.exists():raise FileExistsError('Preserve immutable generated collector')
    p.write_bytes(derive(root))
