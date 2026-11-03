"""Check actual packaged input programs, old anchor and paired R3 streams."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.native_residual_plan import reconstruct_plan,DATA_PHASE
from bridge.native_residual_capsule import NativeResidualEvidenceCapsule,batch_input
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from tools.native_residual_inventory import ADDITIONS,verify_evidence
from tools.native_residual_source import derive_gpu
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def require(value,message):
    if not value:raise ValueError(message)


def check(jobs,output):
    cpu,tick=time.process_time(),time.monotonic();jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent preflight attempts')
    manifest=read(jobs);entries=[];replayed={};refs={};seen=set();total=0
    require(len(manifest['jobs'])==6 and len({j['account'] for j in manifest['jobs']})==6,'Six distinct account jobs required')
    for j in manifest['jobs']:
        task=j['tasks'][0]
        require(j.get('current_rank1_native_residual_v29') and j['human_supervised_connector']
            and j['recurrent_fitting'] is False and not j['snn_training'] and not j['human_data_uploaded'],'Truthful fixed-Wang/numerical-head scope required')
        require(j['bundle_input']['is_private'] and j['private_patch_input']['is_private'],'Owned private inputs required')
        require(sha(j['bundle_path'])==j['bundle_sha256'],'Assembled source changed')
        with zipfile.ZipFile(j['bundle_path']) as z:
            raw=z.read('source_manifest.json');source=json.loads(raw)
            require(hashlib.sha256(raw).hexdigest()==j['source_manifest_sha256'] and set(z.namelist())==set(source['files'])|{'source_manifest.json'},'Exact inventoried input source required')
            for n,d in source['files'].items():
                with z.open(n) as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
                require(actual==d,'Private input member changed')
            require(source['human_supervision_used'] and not source['human_outcomes_included'] and not source['raw_human_records_included'] and not source['human_response_targets_included'],'Human learning and raw-data boundary differs')
            require(all(source['files'][n]==d for n,d in source['retained_runtime_sha256'].items()),'Parent physics/runtime/reference evidence changed')
            human={n for n in source['files'] if n.startswith('human_evidence/')}
            require(set(source['files'])==set(source['retained_runtime_sha256'])|set(ADDITIONS)|{'input_anchor/activity.npz'}|human,'Undeclared source addition')
            require(derive_gpu(z.read('behavioral/research/drive_time_native_gpu.py'))==z.read('behavioral/research/native_residual_gpu.py'),'Protected native functions changed')
            capref=j['evidence_capsule'];origin=Path(j['evidence_origin_manifest']).parent
            require(sha(origin/'manifest.json')==capref['manifest_sha256']==source['files']['human_evidence/manifest.json'],'Typed source capsule differs')
            cap=NativeResidualEvidenceCapsule(origin,capref['manifest_sha256'],task,j['expected_checkpoint_sha256'][task])
            p=reconstruct_plan(j,cap);cfg=WangConfig(j['n_choices'],batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
            e,g,_,_,schedule,_=batch_input(cap,p['batches'][2],cfg)
            with z.open('input_anchor/activity.npz') as stream:
                with np.load(stream,allow_pickle=False) as a:
                    require(np.array_equal(e,a['input_evidence']) and np.array_equal(g,a['gain_hz']),'Exact old input anchor changed')
        if task not in replayed:
            replayed[task]=verify_evidence(j,cap)
            endpoint=j['human_bridge_design']['tasks'][task]['reference_endpoint'];require(bind(endpoint['path'])==endpoint,'Actual reference paths changed')
            refs[task]={(r['index'],r['repeat']):r for r in (json.loads(line) for line in Path(endpoint['path']).read_text().splitlines() if line.strip()) if r['split']=='test_noisy' and r['repeat'] in (0,1,2)}
        zero=construct_schedule(np.zeros_like(e),g,offset_ms=1050);require(not zero.any(),'Zero evidence produced sensory activity')
        changed=e.copy();changed[:,20:]=0;future=construct_schedule(changed,g,offset_ms=1050)
        boundary=int(np.rint(np.linspace(500,10500,31)[20]));require(np.array_equal(future[:boundary],schedule[:boundary]),'Future bins changed past input')
        n=0;maximum=0.;local=set()
        for b in p['batches']:
            ae,ag,valid,parameters,actual,audit=batch_input(cap,b,cfg);maximum=max(maximum,float(ae.max()*ag))
            require(actual.shape==(30000,20,j['n_choices']) and not actual[:500].any() and not actual[10500:].any(),'Actual program clock/geometry changed')
            require(audit['image_normalization'] is False and audit['neural_equations_changed'] is False,'Hidden input or neural transformation')
            for slot,item in enumerate(b['items']):
                if item is None:
                    require(not ae[slot].any() and not actual[:,slot].any(),'Padding creates input');continue
                if b['phase']!=DATA_PHASE:continue
                name=b['setting']['evidence_case'];r=refs[task][item['index'],item['repeat']]
                require(slot==r['slot']==item['expected_slot'] and r['native_seed']==j['native_seed'] and all(item[key]==r[key] for key in ('source_id','label','noise_level')),'Actual reference R3 stream/source pairing differs')
                require(item['source_id'] in cap.human_contexts[name]['allowed_TRAIN_source_ids'],'Outer-held source entered training transfer')
                key=name,item['index'],item['repeat'];require(key not in local,'Repeated native transfer path');local.add(key);n+=1
        require(n==p['coverage']['native_data_paths'],'Registered native path coverage differs')
        for c in p['candidates']:
            key=task,c['evidence_case'];require(key not in seen,'Head duplicated between shards');seen.add(key)
        total+=n;entries.append(dict(job=j['job'],task=task,account=j['account'],plan_sha256=p['plan_sha256'],
            source_sha256=j['bundle_sha256'],canonical_batches=len(p['batches']),native_paths=n,maximum_Hz=maximum,
            actual_paired_R3_slots=True,ownTRAIN_only=True,zero_clock_causality=True,protected_neural_functions=True))
    design=manifest['jobs'][0]['human_bridge_design'];prep=read(design['capsule_preparation']['path'])
    require(total==design['native_data_paths']==5040 and seen=={(t,n) for t,s in prep['tasks'].items() for n in s['contexts']},'All10head/5040path scope required')
    result=dict(schema='independent_packaged_rank1_native_residual_preflight_v29',status='verified_not_submitted',
        jobs_manifest=bind(jobs),source=bind(__file__),entries=entries,evidence_replays=replayed,
        native_data_paths=total,actual_canonical_programs=sum(e['canonical_batches'] for e in entries),
        all_canonical_input_programs_executed=True,raw_human_targets_read=False,new_remote_jobs=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        recorded_at=datetime.now(timezone.utc).isoformat(),human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=check(a.jobs,a.output);print(json.dumps({k:r[k] for k in ('status','native_data_paths','actual_canonical_programs','actual_process_seconds')}))
