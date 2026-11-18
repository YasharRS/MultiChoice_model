"""Run the already tested independent review once after the existing finalizer.

No Kaggle calls, collection, fitting, parameter decisions or new submissions.
The reviewer owns its numerical slot; this waiting parent never nests a slot.
"""
import argparse, hashlib, importlib.util, json, os, time
from datetime import datetime, timezone
from pathlib import Path

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
I=Path(__file__).resolve().parent
SOURCE=I/'review_actual_shared_K3_half_R3_01.py'
SOURCE_SHA='b7150a5ea9b36037943180c539db366e84b074f9d218c561230aa492f960f41f'
LIFE=I/'cpu_terminal_stage_lifecycle_02.py'
LIFE_SHA='a86f3ae150e32691ea41200c6982294d3549063fddec2742ea43a7a85524598b'
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
FINAL=O/'K3_half_R3_finalizer_01'
ATTEMPT=O/'K3_half_R3_independent_followup_01'
DEST=I/'actual_shared_K3_half_R3_review_01'

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def save(p,v):
    p=Path(p);tmp=p.with_suffix('.pending.json')
    tmp.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8');os.replace(tmp,p)
def now():return datetime.now(timezone.utc).isoformat()
def validate():
    assert pin(SOURCE)['sha256']==SOURCE_SHA and pin(LIFE)['sha256']==LIFE_SHA
    assert pin(O/'K3_half_R3_finalization_plan_01.json')['sha256']=='a114a032bef99357c5fae83b20e43f2e00d446ad07fc73392d9b48d228cf6606'
    preparation=read(I/'K3_half_R3_independent_review_preparation_01.json')
    assert preparation['synthetic_tests_passed']==8
    assert read(FINAL/'runtime.json')['pid']==14344

def main():
    p=argparse.ArgumentParser();p.add_argument('--validate-only',action='store_true');a=p.parse_args()
    validate()
    if a.validate_only:
        print(json.dumps(dict(status='validated_no_review',no_API=True,no_fits=True)));return 0
    assert not DEST.exists(),'Preserve an existing independent attempt; do not duplicate'
    ATTEMPT.mkdir(exist_ok=False)
    state=dict(schema='exact_K3_half_R3_independent_followup_v1',pid=os.getpid(),status='waiting_for_original_terminal_finalizer',
        started_at=now(),reviewer=pin(SOURCE),lifecycle=pin(LIFE),review_output=str(DEST),stages=[],no_API=True,
        new_native_runs=0,accepted=False,parent_holds_no_numerical_slot=True)
    sp=ATTEMPT/'runtime.json';save(sp,state)
    spec=importlib.util.spec_from_file_location('_independent_R3_once_lifecycle',LIFE)
    life=importlib.util.module_from_spec(spec);spec.loader.exec_module(life)
    life.ATTEMPT=ATTEMPT;life.REPO=REPO
    try:
        end=time.monotonic()+43200
        while time.monotonic()<end:
            validate();upstream=read(FINAL/'runtime.json')
            state.update(checked_at=now(),upstream_status=upstream['status']);save(sp,state)
            completion=FINAL/'completion_record.json'
            if completion.exists() and not life.pid_alive(14344):
                assert upstream['status']=='paired_R3_bank_verified_pending_independent_review'
                break
            if upstream['status'] in ('failure_preserved_no_retry','terminal_failure_preserved_no_collection','operational_wait_ended_no_collection'):
                state.update(status='upstream_failure_preserved_no_review',finished_at=now());save(sp,state);return 1
            time.sleep(30)
        else:
            state.update(status='operational_wait_ended_without_review',finished_at=now());save(sp,state);return 2
        assert not DEST.exists(),'An independent attempt appeared; reconcile before running'
        validate();state.update(status='running_one_independent_review',completion_record=pin(completion));save(sp,state)
        boot=ATTEMPT/'no_network_bootstrap';boot.mkdir()
        (boot/'sitecustomize.py').write_text(life.network_bootstrap_source(),encoding='utf8',newline='\n')
        num=str(REPO.parent/'work/vision_runtime/Scripts/python.exe')
        life.run_child('independent_review',[num,'-B',str(SOURCE),'--output',str(DEST)],1800,time.monotonic()+1800,state,sp)
        result=read(DEST/'review.json')
        assert result['status']=='passed' and result['accepted'] is False and result['no_API'] is True
        assert result['completion_record']['sha256']==pin(completion)['sha256']
        state.update(status='independent_review_preserved_pending_scientific_next_step',review=pin(DEST/'review.json'),finished_at=now())
        save(sp,state);return 0
    except BaseException as error:
        state.update(status='failure_preserved_no_retry',error=repr(error),finished_at=now());save(sp,state);raise

if __name__=='__main__':raise SystemExit(main())
