"""Finite local continuation after the exact native bank is fully verified.

No remote API, submission, cancellation, held scoring or repeat of an existing
fit. The native controller must finish first; its sources remain untouched.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):
    from hashlib import sha256
    return sha256(Path(p).read_bytes()).hexdigest()

def run(state,science_python):
    state=Path(state).resolve();root=state.parent;native=read(root/'native_controller.json');bank=root/'verified_01/comparison.json'
    if native['status']!='native_bank_verified' or not bank.is_file() or read(bank)['status']!='verified':raise ValueError('Wait for existing native controller and complete independent bank verification')
    folder=ROOT.parent/'work/pooled_human_fit_20261103_v29';fits=folder/'Wang_BO_initial_observers_01';review=folder/'Wang_BO_initial_observers_TRAIN_review_01';proposal=folder/'Wang_BO_ownTRAIN_GP_proposals_01'
    record=root/'behavioral_stage_controller.json'
    if record.exists() or any(p.exists() for p in (fits,review,proposal)):raise FileExistsError('Inspect existing local stage/fit/review; never duplicate it')
    names=('tools/run_wang_bo_behavioral_stage.py','tools/fit_wang_bo_observers.py','tools/review_wang_bo_observers.py',
        'tools/propose_wang_bo_contexts.py','behavioral/research/wang_bo_observation.py','behavioral/research/wang_bo_search.py',
        'research/WANG_BO_OBSERVER_SCORE_20261103_v29.json','research/WANG_BO_OBSERVER_REVIEW_20261103_v29.json',
        'research/WANG_BO_CONTEXT_GP_20261103_v29.json')
    import os
    value=dict(schema='finite_native_Wang_BO_behavioral_stage_v29',pid=os.getpid(),status='running',phase='matched_ownTRAIN_point_calibration',
        started_at=datetime.now(timezone.utc).isoformat(),source_sha256={n:digest(ROOT/n) for n in names},
        bank=dict(path=str(bank),sha256=digest(bank)),steps=[],remote_submissions=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    logroot=root/'behavioral_stage_logs';logroot.mkdir();write_json(record,value)
    commands=[('fit_ownTRAIN','tools/fit_wang_bo_observers.py',['--bank',str(bank),'--reference-observers',str(folder/'Wang_BO_reference_observers_01/outer_ledger.json'),'--output',str(fits)]),
        ('independent_TRAIN_review','tools/review_wang_bo_observers.py',['--fits',str(fits),'--output',str(review)]),
        ('one_GP_proposal_per_ownTRAIN','tools/propose_wang_bo_contexts.py',['--fits',str(fits),'--TRAIN-review',str(review/'TRAIN_verification.json'),'--output',str(proposal)])]
    for phase,script,args in commands:
        for n,d in value['source_sha256'].items():
            if digest(ROOT/n)!=d:raise ValueError('Bound finite-stage source changed')
        value['phase']=phase;value['updated_at']=datetime.now(timezone.utc).isoformat();write_json(record,value)
        tick=time.monotonic();log=logroot/(phase+'.log')
        with log.open('x',encoding='utf-8') as f:
            p=subprocess.Popen([str(science_python),'-X','utf8','-u',str(ROOT/script),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            value['child_pid']=p.pid;write_json(record,value);code=p.wait()
        value['steps'].append(dict(phase=phase,returncode=code,wall_seconds=time.monotonic()-tick,log=str(log),log_sha256=digest(log)))
        print(json.dumps(dict(phase=phase,returncode=code)),flush=True)
        if code:
            value.update(status='requires_cause_review',child_pid=None);write_json(record,value);return value
    value.update(status='ownTRAIN_proposals_ready_native_measurement_required',phase='native_proposal_preflight_pending',child_pid=None,
        updated_at=datetime.now(timezone.utc).isoformat(),observer_ledger=dict(path=str(fits/'outer_ledger.json'),sha256=digest(fits/'outer_ledger.json')),
        TRAIN_review=dict(path=str(review/'TRAIN_verification.json'),sha256=digest(review/'TRAIN_verification.json')),
        proposals=dict(path=str(proposal/'proposals.json'),sha256=digest(proposal/'proposals.json')))
    write_json(record,value);return value

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--science-python',type=Path,required=True);a=p.parse_args()
    try:r=run(a.state,a.science_python.resolve())
    except Exception as exc:
        import os
        record=a.state.resolve().parent/'behavioral_stage_controller.json'
        if not isinstance(exc,FileExistsError) and record.is_file():
            saved=read(record)
            if saved.get('pid')==os.getpid():saved.update(status='requires_cause_review',error=type(exc).__name__+': '+str(exc));write_json(record,saved)
        raise
    print(json.dumps(dict(status=r['status'])));raise SystemExit(0 if r['status']=='ownTRAIN_proposals_ready_native_measurement_required' else 1)
