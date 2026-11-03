"""Independent scoped-human-head/source/input/stream checks before submission."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.incumbent_wang_plan import reconstruct_plan,DATA_PHASE
from bridge.incumbent_wang_capsule import EvidenceCapsule,batch_input
from bridge.human_head_contrast_capsule import batch_input as old_incumbent_input
from decision.config import WangConfig
from tools.incumbent_wang_inventory import ADDITIONS,CODE_ADDITIONS,HEAD_ADDITIONS,verify_evidence
from tools.incumbent_wang_source import derive
from tools.kaggle_parallel_vision import write_json


def need(value,message):
    if not value:raise ValueError(message)


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def check(jobs,output):
    tick,cpu=time.monotonic(),time.process_time();jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent scoped input preflight')
    manifest=read(jobs);need(len(manifest['jobs'])==1 and manifest['jobs'][0]['tasks']==['3class'],'One separate incumbent pilot required')
    j=manifest['jobs'][0];design=j['incumbent_native_design'];binding=j['incumbent_native_registration']
    need(bind(binding['path'])==binding and read(binding['path'])==design,'Native design changed')
    for n,d in design['source_sha256'].items():need(sha(ROOT/n)==d,'Registered source changed: '+n)
    need(j['human_supervised_connector'] is True and j['current_incumbent_Wang_transfer_v29'] is True
        and j['current_native_critic_Wang_GP_v29'] is False and j['recurrent_fitting'] is True
        and not j['snn_training'] and not j['human_data_uploaded'],'Truthful model training scope required')
    need(j['bundle_input']['is_private'] and j['private_patch_input']['is_private'] and sha(j['bundle_path'])==j['bundle_sha256'],'Immutable owned private source required')
    with zipfile.ZipFile(j['bundle_path']) as archive:
        raw=archive.read('source_manifest.json');source=json.loads(raw)
        need(hashlib.sha256(raw).hexdigest()==j['source_manifest_sha256'] and set(archive.namelist())==set(source['files'])|{'source_manifest.json'},'Source inventory differs')
        for n,d in source['files'].items():
            with archive.open(n) as f:need(hashlib.file_digest(f,'sha256').hexdigest()==d,'Source member differs: '+n)
        need(source['human_supervision_used'] is True and source['human_outcomes_included'] is False
            and source['raw_human_records_included'] is False and source['human_response_targets_included'] is False,'Training scope cannot be disguised as visual-only')
        need(set(source['files'])==set(source['retained_runtime_sha256'])|set(ADDITIONS)|{'input_anchor/activity.npz'},'Undeclared payload')
        need(all(source['files'][n]==d for n,d in source['retained_runtime_sha256'].items()),'Original physics/fixtures/evidence changed')
        for n in CODE_ADDITIONS:need(source['files'][n]==sha(ROOT/n),'Uploaded code differs')
        for kind in ('gpu','validation'):
            need(derive((ROOT/('behavioral/research/native_critic_wang_'+kind+'.py')).read_bytes())==archive.read('behavioral/research/incumbent_wang_'+kind+'.py'),'Numerical native function changed')
        head=json.loads(archive.read('human_evidence/manifest.json'));old=read(design['original_human_capsule']['path'])
        need(set(head['contexts'])=={'source_0'} and head['contexts']['source_0']==old['contexts']['source_0'],'Exact qualified original human head, no retraining')
        for relative in ('source_0/head.npy','source_0/evidence.npz'):
            path=Path(design['original_human_capsule']['path']).parent/relative
            need(archive.read('human_evidence/'+relative)==path.read_bytes(),'Frozen human head/evidence changed')
        anchor=archive.read('input_anchor/activity.npz')
    origin=Path(j['evidence_origin_manifest']);need(sha(origin)==j['evidence_capsule']['manifest_sha256']==source['files']['human_evidence/manifest.json'],'Actual scoped capsule differs')
    cap=EvidenceCapsule(origin.parent,sha(origin),'3class',j['expected_checkpoint_sha256']['3class']);plan=reconstruct_plan(j,cap)
    evidence_proof=verify_evidence(j,cap)
    cfg=WangConfig(3,batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
    ae,ag,_,_,_,_=batch_input(cap,plan['batches'][2],cfg)
    import io
    with np.load(io.BytesIO(anchor),allow_pickle=False) as a:need(np.array_equal(a['input_evidence'],ae) and np.array_equal(a['gain_hz'],ag),'Exact actual old visual input anchor changed')
    bank=read(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json')
    reference=next(e for e in bank['jobs'] if e['task']=='3class');need(sha(reference['endpoint_path'])==reference['endpoint_sha256'],'Cached physical streams changed')
    rows={(r['index'],r['repeat']):r for r in (json.loads(s) for s in Path(reference['endpoint_path']).read_text().splitlines() if s.strip())}
    widths=np.diff(np.rint(500+np.arange(31)*10000/30).astype(int));paths=0;maxima={};records=[]
    baseline=plan['candidates'][0]
    for b in plan['batches']:
        e,g,valid,params,schedule,audit=batch_input(cap,b,cfg)
        need(schedule.shape==(30000,20,3) and not np.any(schedule[:500]) and not np.any(schedule[10500:]),'Evidence input clock changed')
        expected=np.zeros_like(e);control=all('control' in item for item in b['items'] if item is not None)
        for slot in valid:
            item=b['items'][slot]
            if control:
                hz=np.zeros(3) if item['control']=='background' else np.full(3,40.)
                if item['control']=='preferred':hz[:]=40*(1-.256/2);hz[item['preferred']]=40*(1+.256)
                expected[slot]=hz/g
            else:expected[slot]=cap.evidence(b['setting']['evidence_case'],item)
        if not control:
            c=b['setting']['contrast'];expected=c*expected+(1-c)*expected.mean(2,keepdims=True)
        manual=np.zeros((30000,20,3));manual[500:10500]=np.repeat((expected*g).transpose(1,0,2),widths,axis=0)
        need(np.array_equal(e,expected) and np.array_equal(schedule,manual),'Independently expanded image/Hz/tick program differs')
        if b['setting']['id']==baseline['id']:
            oldbatch=json.loads(json.dumps(b));oldbatch['setting']=json.loads(json.dumps(plan['reference_candidate']))
            oldbatch['setting'].update(evidence_case='source_0',input_compression=dict(gain_fraction=1.,contrast_fraction=.25))
            oe,og,ov,op,osched,_=old_incumbent_input(cap,oldbatch,cfg)
            need(np.array_equal(e,oe) and g==og and valid==ov and params==op and np.array_equal(schedule,osched),'Protected incumbent input not reproduced exactly')
        maxima[b['setting']['id']]=max(maxima.get(b['setting']['id'],0.),float(schedule.max()))
        records.append(dict(batch=b['index'],input_schedule_sha256=hashlib.sha256(schedule.tobytes()).hexdigest()))
        if b['phase']!=DATA_PHASE:continue
        for slot in valid:
            item=b['items'][slot];sample=cap.samples['test_noisy'][item['index']];r=rows[item['index'],item['repeat']]
            need(all(item[n]==sample[n]==r[n] for n in ('source_id','label','noise_level')) and item['expected_slot']==r['slot']==slot and r['native_seed']==2026110201,'Actual old R3 image/slot pairing differs')
            paths+=1
    need(paths==810 and all(hz*.0001<=1 for hz in maxima.values()),'Full owned count or native Poisson domain differs')
    # Strong zero/future checks on the actual new public interface.
    last=next(b for b in reversed(plan['batches']) if b['phase']==DATA_PHASE);backup=cap.arrays['source_0']['test_noisy'];zero=np.zeros_like(backup);zero.setflags(write=False)
    try:
        cap.arrays['source_0']['test_noisy']=zero
        ze,_,_,_,zs,_=batch_input(cap,last,cfg);need(not np.any(ze) and not np.any(zs),'Zero evidence generated artificial sensory input')
        future=backup.copy();future[:,20:]=0;future.setflags(write=False);cap.arrays['source_0']['test_noisy']=future
        _,_,_,_,fs,_=batch_input(cap,last,cfg)
    finally:cap.arrays['source_0']['test_noisy']=backup
    _,_,_,_,original_schedule,_=batch_input(cap,last,cfg)
    need(np.array_equal(fs[:int(np.rint(500+20*10000/30))],original_schedule[:int(np.rint(500+20*10000/30))]),'Future bins changed earlier drive')
    result=dict(status='verified_not_submitted',schema='independent_protected_incumbent_full_native_preflight_v29',jobs_manifest=bind(jobs),source=bind(__file__),
        native_data_paths=810,point_count=2,canonical_batches=len(plan['batches']),all_canonical_input_programs_executed=True,
        independent_ticked_programs=records,maximum_Hz_by_arm=maxima,exact_protected_incumbent_input=True,exact_old_visual_anchor=True,
        zero_clock_causality=True,input_program_version=2,human_supervised_connector=True,supervision_and_phi_head_reconstruction=evidence_proof,
        raw_human_targets_read=False,held_human_outcomes_used=False,new_fit_scores=0,new_remote_jobs=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,recorded_at=datetime.now(timezone.utc).isoformat(),human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=check(a.jobs,a.output);print(json.dumps({k:r[k] for k in ('status','native_data_paths','canonical_batches','human_supervised_connector')}))
