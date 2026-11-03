"""Independent explicit two-task native-critic source/input/stream preflight; no submission."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,hashlib,json,sys,zipfile,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.native_critic_wang_plan import reconstruct_plan,DATA_PHASE
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from bridge.wang_bo_capsule_v2 import batch_input
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from tools.wang_bo_adaptive_source import derive_gpu as derive_adaptive
from tools.native_critic_wang_source import derive
def derive_gpu(raw):return derive(derive_adaptive(raw))
from tools.native_critic_wang_inventory import ADDITIONS
from tools.kaggle_parallel_vision import write_json

def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def require(x,msg):
    if not x:raise ValueError(msg)

def check(jobs,output):
    cpu,tick=time.process_time(),time.monotonic();jobs,output=map(Path,(jobs,output))
    if output.exists():raise FileExistsError('Preserve independent preflight')
    manifest=read(jobs);require(len(manifest['jobs'])==2 and {tuple(j['tasks']) for j in manifest['jobs']}=={('3class',),('4class',)},'Two explicit task pilots required')
    bankpath=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json'
    bank=read(bankpath);require(bank['status']=='verified','Exact cached physical reference required')
    references={}
    for e in bank['jobs']:
        require(sha(e['endpoint_path'])==e['endpoint_sha256'],'Reference endpoints changed')
        references[e['task']]={(r['index'],r['repeat']):r for r in (json.loads(s) for s in Path(e['endpoint_path']).read_text().splitlines() if s.strip())}
    entries=[];allpoints=set();total=0
    for j in manifest['jobs']:
        design=j['native_critic_design'];binding=j['native_critic_registration']
        require(sha(binding['path'])==binding['sha256'] and read(binding['path'])==design,'Immutable pilot source design changed')
        for name,digest in design['source_sha256'].items():require(sha(ROOT/name)==digest,'Registered pilot source changed')
        require(j.get('current_native_critic_Wang_GP_v29') is True and j.get('current_Wang_BO_adaptive_v29') is False and j.get('current_Wang_BO_initial_v29') is False,'Pilot cannot masquerade as old full-context wave')
        task=j['tasks'][0];require(j['human_supervised_connector'] is False and j['recurrent_fitting'] is True and not j['snn_training'] and not j['human_data_uploaded'],'Truthful prospective scope required')
        require(j['bundle_input']['is_private'] and j['private_patch_input']['is_private'],'All owned inputs must stay private')
        require(sha(j['bundle_path'])==j['bundle_sha256'],'Immutable assembled source changed')
        with zipfile.ZipFile(j['bundle_path']) as z:
            raw=z.read('source_manifest.json');source=json.loads(raw)
            require(hashlib.sha256(raw).hexdigest()==j['source_manifest_sha256'] and set(z.namelist())==set(source['files'])|{'source_manifest.json'},'Inventoried source required')
            for n,d in source['files'].items():
                with z.open(n) as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
                require(actual==d,'Portable member changed')
            for name in ADDITIONS:require(source['files'][name]==sha(ROOT/name),'Actual packaged pilot module differs')
            require(not source['human_outcomes_included'] and not source['human_supervision_used'] and not any(n.startswith('human_evidence/') for n in source['files']),'No human targets or supervised heads in native input')
            require(all(source['files'][n]==d for n,d in source['retained_runtime_sha256'].items()),'Original evidence/physics/runtime changed')
            require(set(source['files'])==set(source['retained_runtime_sha256'])|set(ADDITIONS)|{'input_anchor/activity.npz'},'Undeclared source addition')
            require(derive_gpu(z.read('behavioral/research/wang_bo_gpu_v2.py'))==z.read('behavioral/research/native_critic_wang_gpu.py'),'Protected neural functions differ')
        capref=j['evidence_capsule'];portable=Path(j['bundle_path']).parent.parent.parent.parent # use preserved origin, independently bound to ZIP below
        origin=Path(j['evidence_origin_manifest']).parent
        require(sha(origin/'manifest.json')==capref['manifest_sha256']==source['files']['evidence_inputs/manifest.json'],'Same frozen capsule required')
        cap=FrozenCaseEvidenceCapsule(origin,capref['manifest_sha256'],task,j['expected_checkpoint_sha256'][task]);p=reconstruct_plan(j,cap)
        require(p==j['native_plan'],'Registered parameter/source/slot plan differs')
        cfg=WangConfig(j['n_choices'],batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
        e,gain,valid,params,schedule,audit=batch_input(cap,p['batches'][2],cfg)
        with zipfile.ZipFile(j['bundle_path']) as z,z.open('input_anchor/activity.npz') as stream:
            with np.load(stream,allow_pickle=False) as a:
                require(np.array_equal(a['input_evidence'],e) and np.array_equal(a['gain_hz'],gain),'Actual old input anchor differs')
        require(np.all(schedule[:500]==0) and np.all(schedule[10500:]==0),'Sensory clock truncated or shifted')
        zero=construct_schedule(np.zeros((20,30,j['n_choices'])),gain,offset_ms=1050);require(np.all(zero==0),'Zero input must remain zero')
        future=e.copy();future[:,20:]=0
        changed=construct_schedule(future,gain,offset_ms=1050)
        boundary=int(np.rint(np.linspace(500,10500,31)[20]));require(np.array_equal(changed[:boundary],schedule[:boundary]),'Future bins changed earlier input')
        maxima={};old=cap.arrays['causal-kernel']['test_noisy']
        for c in p['candidates']:
            key=task,c['id'];require(key not in allpoints,'Duplicate initial point across accounts');allpoints.add(key)
            transformed=np.mean(old,axis=-1,keepdims=True)+c['contrast']*(old-np.mean(old,axis=-1,keepdims=True))
            require(np.min(transformed)>=0 and np.allclose(transformed.sum(-1),old.sum(-1),rtol=1e-12,atol=1e-12),'Registered mean-preserving contrast violated')
            hz=cap.gain_hz(c['evidence_case'],c['gain']);maximum=float(np.max(transformed)*hz)
            require(maximum*.0001<=1,'Source probability outside native domain; never clip')
            maxima[c['id']]=maximum
        n=0
        for b in p['batches']:
            # Execute every actual packaged input program, including every
            # candidate/control/padded combination, not only the reference.
            ae,ag,av,ap,actual_schedule,aa=batch_input(cap,b,cfg)
            require(actual_schedule.shape==(30000,20,j['n_choices']) and np.all(actual_schedule[:500]==0) and np.all(actual_schedule[10500:]==0),'Actual candidate input clock/geometry differs')
            if b['phase']!=DATA_PHASE:continue
            expected_e=np.zeros_like(ae)
            for slot,item in enumerate(b['items']):
                if item is not None:expected_e[slot]=cap.evidence(b['setting']['evidence_case'],item)
            fraction=b['setting']['contrast']
            expected_e=fraction*expected_e+(1-fraction)*expected_e.mean(axis=2,keepdims=True)
            require(np.allclose(ae,expected_e,atol=1e-12,rtol=1e-12),'Actual candidate program differs from the registered mean-preserving formula')
            for slot,item in enumerate(b['items']):
                if item is None:continue
                sample=cap.samples['test_noisy'][item['index']];r=references[task][item['index'],item['repeat']]
                require(all(item[f]==sample[f]==r[f] for f in ('source_id','label','noise_level')) and r['slot']==slot==item['expected_slot'] and r['native_seed']==j['native_seed'],'Actual cached image/stream/slot alignment differs')
                n+=1
        require(n==p['coverage']['native_data_paths'],'Initial point path count changed');total+=n
        entries.append(dict(job=j['job'],task=task,account=j['account'],source_sha256=j['bundle_sha256'],plan_sha256=p['plan_sha256'],native_paths=n,canonical_batches=len(p['batches']),maximum_Hz_by_candidate=maxima,zero_clock_causality=True,exact_actual_reference_slot_pairing=True,neural_function_AST_preserved=True))
    design=manifest['jobs'][0]['native_critic_design'];expected={(task,spec['candidate']['id']) for task,spec in design['tasks'].items()}
    require(allpoints==expected and total==design['native_data_paths'],'Every registered physical group/path required')
    result=dict(status='verified_not_submitted',schema='independent_native_critic_Wang_source_pilot_preflight_v29',jobs_manifest=bind(jobs),source=bind(__file__),entries=entries,native_data_paths=total,point_count=len(allpoints),input_weights_changed=False,raw_human_targets_read=False,all_canonical_input_programs_executed=True,input_program_version=2,new_fit_scores=0,new_remote_jobs=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,recorded_at=datetime.now(timezone.utc).isoformat(),human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=check(a.jobs,a.output);print(json.dumps({k:r[k] for k in ('status','native_data_paths','point_count','raw_human_targets_read')}))

