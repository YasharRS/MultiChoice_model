"""Retain the native verifier math; give the pilot its own scope and schema."""
import ast
from pathlib import Path
from tools.native_critic_wang_source import ROUTES

SCOPE = '''def controlled_coupling_scope(job):
    require(job.get('current_native_critic_Wang_GP_v29') is True and job.get('current_Wang_BO_initial_v29') is False
        and job.get('current_Wang_BO_adaptive_v29') is False and job.get('native_execution')==BACKEND
        and job.get('required_GPU_workers')==2 and job.get('native_seed')==NATIVE_SEED
        and job.get('recurrent_fitting') is True and all(job.get(n) is False for n in
            ('snn_training','human_data_uploaded','human_supervised_connector')),'Explicit native-critic source pilot required')
    parent=parent_job(job)
    for name in ('expected_checkpoint_sha256','snn_case_identity','decision_readout'):
        require(job[name]==parent[name],'Frozen identity changed: '+name)
    require(job['native_plan']['reference_candidate']==parent['native_plan']['candidates'][0],'Original reference changed')
    spec=job['native_critic_registration']
    require(sha(spec['path'])==spec['sha256'] and read(spec['path'])==job['native_critic_design'],'Native pilot registration changed')
    design=job['native_critic_design'];source=design['proposals']
    require(sha(source['path'])==source['sha256'],'Owned proposal bank changed')
    proposal=next(r for r in read(source['path'])['proposals'] if r['task']==job['tasks'][0])
    task=design['tasks'][job['tasks'][0]];owner=task['owner']
    require(proposal['context']==owner['context']=='source_0' and proposal['proposal']['candidate']==task['candidate']
        and proposal['proposal']['original_ownTRAIN_signature']==owner['original_ownTRAIN_signature']
        and proposal['proposal']['pilot_TRAIN_signature']==owner['pilot_TRAIN_signature'],'Foreign adaptive owner or parameters')
    pre=design['input_preflight'];require(sha(pre['path'])==pre['sha256'],'Input preflight changed')
    entry=next(r for r in read(pre['path'])['records'] if r['task']==job['tasks'][0])
    require(entry['status']=='owned_input_preflight_passed_not_submitted' and entry['candidate']==task['candidate']
        and entry['required_native_image_indices']==task['image_indices'],'Input membership differs')
    require(job['account']==task['account'] and job['profile']==task['profile'],'Unregistered account allocation')
    require(sha(job['deployment_lock'])==job['deployment_lock_sha256']==job['evaluation_lock_sha256'],'Original readout/source lock changed')
    return dict(scope='One ownTRAIN source_0 actual full-Wang point/task; frozen visual SNN and connector',
        context='source_0',human_supervised_connector=False,local_behavioral_parameter_supervision=True,
        raw_human_or_surrogate_predictions_uploaded=False,goal_complete=False)
'''

COLLECT = '''def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent native pilot review')
    manifest,deployment=read(jobs),read(state)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==2
        and {tuple(j['tasks']) for j in manifest['jobs']}=={('3class',),('4class',)},'Two explicit task pilots required')
    output.mkdir(parents=True);entries=[];candidates=[]
    for job in manifest['jobs']:
        entry=verify(job,deployment['jobs'][job['job']],state.parent,output);entries.append(entry)
        if entry['status']!='verified':continue
        task=job['tasks'][0];plan=job['native_plan'];candidate=plan['candidates'][0]
        rows=[json.loads(s) for s in Path(entry['endpoint_path']).read_text().splitlines() if s.strip()]
        selected=sorted([r for r in rows if r['phase']==DATA_PHASE],key=lambda r:(r['index'],r['repeat']))
        ids=plan['coverage']['image_indices']
        require(len(selected)==3*len(ids) and {(r['index'],r['repeat']) for r in selected}=={(i,r) for i in ids for r in (0,1,2)},'Complete actual owned R3 required')
        path=output/(task+'_owned_endpoints.jsonl')
        with path.open('x',encoding='utf-8') as stream:
            for row in selected:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\\n')
        h=str(job['decision_readout']['threshold_hz']);background=entry['background_crossings'][candidate['id']][h]
        preferred=entry['preferred_controls'][candidate['id']][h]
        candidates.append(dict(task=task,context='source_0',candidate=candidate,endpoint_path=str(path.resolve()),
            endpoint_sha256=sha(path),readout_eligible=background<=1 and preferred['eligible'],
            background_crossings=background,preferred_control=preferred,native_paths=len(selected),
            image_indices=ids,native_repeats_per_image=3,owner=plan['coverage']['candidate_owners'][candidate['id']][0],
            full_presented_stimulus_coverage=False,final_R10_confirmation=False))
    expected=sum(j['native_plan']['coverage']['native_data_paths'] for j in manifest['jobs'])
    paths=sum(c['native_paths'] for c in candidates)
    valid=len(candidates)==2 and all(e['status']=='verified' for e in entries) and paths==expected
    result=dict(schema='native_Wang_critic_guided_source_pilot_bank_v29',status='verified' if valid else 'incomplete_or_invalid',
        run_id=manifest['run_id'],jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),
        jobs=entries,candidates=candidates,native_data_paths=paths,physical_validation_is_not_human_fit=True,
        human_fit_accepted=False,goal_complete=False,full_presented_stimulus_coverage=False,final_R10_confirmation=False)
    write(output/'comparison.json',result);return result
'''


def derive(root):
    root=Path(root)
    old=(root/'tools/collect_wang_bo_adaptive.py').read_text()
    nodes={n.name:n for n in ast.parse(old).body if isinstance(n,ast.FunctionDef)}
    parent=ast.get_source_segment(old,nodes['parent_job'])
    original=ast.get_source_segment(old,nodes['verify'])
    verify=original
    for before,after in ROUTES.items():
        verify=verify.replace(before,after).replace(before.replace('.','/')+'.py',after.replace('.','/')+'.py')
    recovered=verify
    for before,after in reversed(list(ROUTES.items())):
        recovered=recovered.replace(after,before).replace(after.replace('.','/')+'.py',before.replace('.','/')+'.py')
    if ast.dump(ast.parse(recovered),include_attributes=False)!=ast.dump(ast.parse(original),include_attributes=False):
        raise ValueError('A numerical/CPU-CUDA/spike/readout/native integrity check changed')
    head='''"""Independent two-task source-pilot collector; all native verifier mathematics retained."""
import argparse,hashlib,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.collect_locked_full_pilot import *
from tools.windows_artifact_inventory import Inventory
from tools.native_critic_wang_inventory import ADDITIONS,PrivateSourceInventory,verify_evidence
from behavioral.research.native_critic_wang_plan import reconstruct_plan,STAGE,DATA_PHASE,NATIVE_SEED,BACKEND
from behavioral.research.native_critic_wang_validation import validate_rows,verify_old_anchor
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule as EvidenceCapsule
from tools.vision_artifacts import _io_path
STAGES={STAGE:('Wang_context_GP_coverage',None)}
'''
    tail='''if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],native_data_paths=r['native_data_paths'],jobs=[dict(ref=e['ref'],status=e['status'],errors=e['errors']) for e in r['jobs']])))
    raise SystemExit(0 if r['status']=='verified' else 2)
'''
    raw='\n\n'.join((head,parent,SCOPE,verify,COLLECT,tail))+'\n'
    ast.parse(raw)
    return raw.encode()


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    target=root/'tools/collect_native_critic_wang.py'
    if target.exists():raise FileExistsError('Preserve generated native collector')
    target.write_bytes(derive(root))
