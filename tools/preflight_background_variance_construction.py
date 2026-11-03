"""Independently replay every packaged input and cached physical reference slot."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json
from tools.background_variance_source import derive_worker
from tools.background_variance_construction_inventory import ADDITIONS,fixture_members
from behavioral.research.background_variance_plan import reconstruct_plan,DATA_PHASE
from bridge.background_variance_capsule import batch_input
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from bridge.schedule import construct_schedule
from decision.config import WangConfig


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def require(x,msg):
    if not x:raise ValueError(msg)


def check(jobs,output):
    start,cpu=time.monotonic(),time.process_time();jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every assembled input review')
    manifest=read(jobs);require(len(manifest['jobs'])==6,'Six registered source/account shards required')
    refpath=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json'
    bank=read(refpath);require(bank['status']=='verified','Complete cached actual native reference required')
    refs={}
    for e in bank['jobs']:
        require(sha(e['endpoint_path'])==e['endpoint_sha256'],'Cached reference endpoints changed')
        refs[e['task']]={(r['index'],r['repeat']):r for r in map(json.loads,Path(e['endpoint_path']).read_text().splitlines())}
    original_worker=(ROOT/'behavioral/research/wang_bo_gpu_v2.py').read_bytes()
    require(derive_worker(original_worker)==(ROOT/'behavioral/research/background_variance_gpu.py').read_bytes(),'Protected worker hook derivation changed')
    seen=set();entries=[];total=0;sources={};packages_checked=set()
    for job in manifest['jobs']:
        task=job['tasks'][0]
        require(job['current_background_variance_v29'] and job['circuit_variant']=='background_variance_runtime_v1'
            and job['human_supervised_connector'] is False and job['recurrent_fitting'] is True
            and not job['snn_training'] and not job['human_data_uploaded'],'Truthful new physics scope required')
        require(job['bundle_input']['is_private'] and job['private_patch_input']['is_private'],'Both owned inputs must remain private')
        require(sha(job['bundle_path'])==job['bundle_sha256'],'Assembled immutable source changed')
        with zipfile.ZipFile(job['bundle_path']) as z:
            raw=z.read('source_manifest.json');sm=json.loads(raw)
            require(hashlib.sha256(raw).hexdigest()==job['source_manifest_sha256'] and set(z.namelist())==set(sm['files'])|{'source_manifest.json'},'Inventoried private source required')
            if job['bundle_sha256'] not in packages_checked:
                for name,digest in sm['files'].items():
                    with z.open(name) as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
                    require(actual==digest,'Private source member changed: '+name)
                for name in ADDITIONS:require(sm['files'][name]==sha(ROOT/name),'New runtime interpretation changed')
                for name,path in fixture_members().items():require(sm['files'][name]==sha(path),'New physical CPU fixture changed')
                proof=json.loads(z.read('validation_evidence/background_variance/report.json'))
                for name,digest in proof['source_hashes'].items():require(sm['files']['decision/'+name]==digest,'CUDA worker and CPU proof have different neuronal code')
                require(proof['passed'],'New physical CPU gate incomplete')
                packages_checked.add(job['bundle_sha256'])
            capref=job['evidence_capsule']
            # Local portable root is the exact byte-verified builder extraction.
            work=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']
            cap=FrozenCaseEvidenceCapsule(work/('portable_'+task)/capref['relative_directory'],capref['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
            plan=reconstruct_plan(job,cap)
            cfg=WangConfig(job['n_choices'],seed=job['native_seed'],stim_off_ms=1050)
            anchor=plan['batches'][2]
            e,gain,_,_,schedule,_=batch_input(cap,anchor,cfg)
            with z.open('input_anchor/activity.npz') as stream:
                with np.load(stream,allow_pickle=False) as a:
                    require(np.array_equal(a['input_evidence'],e) and np.array_equal(a['gain_hz'],gain),'Reference old actual-image sensory input differs')
        require(np.all(construct_schedule(np.zeros_like(e),gain,offset_ms=1050)==0),'Zero evidence became sensory spikes')
        future=e.copy();future[:,20:]=0
        altered=construct_schedule(future,gain,offset_ms=1050);boundary=int(np.rint(np.linspace(500,10500,31)[20]))
        require(np.array_equal(altered[:boundary],schedule[:boundary]),'Future bins changed earlier input')
        count=0;maximum=0.
        for b in plan['batches']:
            actual,g,valid,params,sched,audit=batch_input(cap,b,cfg)
            require(sched.shape==(30000,20,job['n_choices']) and not np.any(sched[:500]) and not np.any(sched[10500:]),'Sensory geometry/clock changed')
            maximum=max(maximum,float(sched.max()))
            require(params.background_scale==1. and params.background_jump_scale==b['setting']['background_variance']['eta'],'Mean-drive parameter changed')
            if b['phase']!=DATA_PHASE:continue
            expected=np.zeros_like(actual)
            for slot,item in enumerate(b['items']):
                if item is None:
                    require(not np.any(actual[slot]) and not np.any(sched[:,slot]),'Padding generated input');continue
                sample=cap.samples['test_noisy'][item['index']];r=refs[task][item['index'],item['repeat']]
                expected[slot]=cap.evidence('causal-kernel',item)
                require(all(item[n]==sample[n]==r[n] for n in ('source_id','label','noise_level'))
                    and slot==r['slot']==item['expected_slot'] and r['native_seed']==job['native_seed'],'Exact image/noise/stream/slot pairing differs')
                key=task,b['setting']['id'],item['index'],item['repeat']
                require(key not in seen,'Duplicated native path across source shards');seen.add(key);count+=1
            require(np.array_equal(actual,expected),'Background control changed frozen sensory evidence')
        require(count==plan['coverage']['native_data_paths'] and maximum*.0001<=1,'Native path scope or Hz domain differs')
        source_ids={cap.samples['test_noisy'][i]['source_id'] for i in plan['coverage']['image_indices']}
        owned=sources.setdefault(task,set());require(not owned&source_ids,'Source or its noise versions cross account shards');owned|=source_ids
        total+=count
        entries.append(dict(job=job['job'],task=task,account=job['account'],native_paths=count,
            canonical_batches=len(plan['batches']),source_sha256=job['bundle_sha256'],maximum_Hz=maximum,
            exact_reference_R3_slots=True,zero_clock_causality=True,background_mean_fixed=True))
    require(total==2520 and all(len(v)==12*int(t[0]) for t,v in sources.items()),'Original balanced task R3 coverage incomplete')
    result=dict(schema='independent_background_variance_assembled_preflight_v29',status='verified_not_submitted',
        jobs_manifest=bind(jobs),source=bind(__file__),entries=entries,native_data_paths=total,
        actual_source_shards=6,common_eta_points_per_task=2,all_canonical_input_programs_executed=True,
        raw_human_targets_read=False,input_weights_changed=False,new_remote_jobs=0,
        recorded_at=datetime.now(timezone.utc).isoformat(),actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-start,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=check(a.jobs,a.output);print(json.dumps(dict(status=r['status'],native_paths=r['native_data_paths'],source_shards=6)))
