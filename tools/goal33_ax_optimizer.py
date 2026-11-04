"""Local Ax optimizer: init, tell preserved scores, ask pending native points.

Run with work/goal33_ax_runtime/Scripts/python.exe. It cannot upload or submit.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from behavioral.research import goal33_ax_search as engine
from tools.kaggle_parallel_vision import state_lock


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('t_'+uuid.uuid4().hex[:12]+'.tmp')
    with temporary.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
    os.replace(temporary,path)


def bound(spec):
    if engine.bind(spec['path'])!=spec:raise ValueError('An immutable optimizer input changed')
    return read(spec['path'])


def save(path,state):
    engine.validate(state);path=Path(path)
    if path.exists():
        old=read(path);snapshot=path.parent/'state_snapshots'/(engine.fingerprint(old)+'.json')
        if not snapshot.exists():write(snapshot,old)
    write(path,state)


def check_registration(state):
    reg=bound(state['provenance']['objective_registration'])
    if (reg['schema']!='goal33_ax_native_objective_registration_v1'
            or reg['objective_signature_sha256']!=state['objective_signature_sha256']
            or reg['held_outcomes_used'] is not False):
        raise ValueError('Compatible prospective objective registration required')
    for name,digest in reg['source_sha256'].items():
        if engine.sha(ROOT/name)!=digest:raise ValueError('Registered scorer/native/observer code changed: '+name)
    bound(state['provenance']['history_binding'])
    bound(state['provenance']['initial_jobs_binding'])
    for row in state['records']:
        if row['status']!='pending':bound(row['measurement'])
    return reg


def initialize(task,history,registration,initial_jobs,state_path):
    state_path=Path(state_path)
    if state_path.exists():raise FileExistsError('Do not replace an optimizer identity/history')
    old=read(history);reg=read(registration)
    identity={n:old['identity'][n] for n in engine.IDENTITY_FIELDS}
    identity.update(task=task,objective_sha256=engine.sha(registration))
    provenance=dict(history_binding=engine.bind(history),initial_jobs_binding=engine.bind(initial_jobs),
        native_objective_binding=reg['native_objective_registration'],objective_registration=engine.bind(registration))
    if old['identity']['task']!=task:raise ValueError('Another task support cannot initialize Ax')
    state=engine.new_state(identity,reg['objective_signature_sha256'],provenance)
    check_registration(state);save(state_path,state)
    return dict(status='initialized_no_native_submission',state=engine.bind(state_path),identity=identity,engine=state['engine'])


def tell_files(state_path,scores):
    state_path=Path(state_path)
    with state_lock(state_path):
        state=read(state_path);reg=check_registration(state)
        protocol=bound(reg['protocol'])
        fold=next(f for f in protocol['tasks'][state['identity']['task']]['folds']['source'] if f['fold']==0)
        for path in scores:
            score=read(path);receipt=engine.bind(path)
            controller=read(Path(path).parent/'controller.json')
            if controller['status']!='terminal_'+score['status'] or controller['result']!=receipt:
                raise ValueError('Only genuinely terminal scorer receipts may be told to Ax')
            if (score.get('original_TRAIN_signature')!=fold['train_signature']
                    or score.get('original_TRAIN_margins')!=fold['human_human_margins']):
                raise ValueError('OwnTRAIN support/margins changed')
            if score.get('source_sha256')!=reg['source_sha256']:
                raise ValueError('Preserved score has another registered implementation')
            native_bank=bound(score['native_bank'])
            if native_bank['status']!='verified':raise ValueError('Independent native bank verification required')
            state=engine.tell(state,score,receipt);save(state_path,state)
    return dict(status='actual_native_scores_imported',state=engine.bind(state_path),
        trials=[dict(trial_index=r['trial_index'],status=r['status'],objective=r.get('objective')) for r in state['records']],
        unknown_R1_SEM_is_not_zero=True,new_native_jobs=0)


def ask_files(states,output,count=3):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve existing candidate reservations')
    tasks={};updated=[];loaded=[]
    with ExitStack() as stack:
        for path in sorted(map(Path,states)):stack.enter_context(state_lock(path))
        for path in map(Path,states):
            state=read(path);check_registration(state)
            task=state['identity']['task']
            if task in {s['identity']['task'] for _,s in loaded}:
                raise ValueError('Only one independent state per task in this dispatch')
            loaded.append((path,state))
        first=loaded[0][1]
        for _,state in loaded:
            if any(state['provenance'][n]!=first['provenance'][n] for n in (
                    'initial_jobs_binding','native_objective_binding','objective_registration')):
                raise ValueError('Mixed native/objective stages cannot share a dispatch envelope')
        for path,state in loaded:
            task=state['identity']['task']
            next_state,proposal=engine.ask(state,count=count)
            updated.append((path,next_state,proposal));tasks[task]=proposal
        # Journal every generated task before the first mutable state update.
        # A partial disk failure can recover these exact trials without re-ask.
        transaction=output.parent/'transactions'/('ask_'+uuid.uuid4().hex[:12]+'.json')
        write(transaction,dict(schema='goal33_Ax_pending_transaction_v1',
            status='generated_pending_not_submitted',states=[dict(path=str(p.resolve()),state=s,proposal=v)
                for p,s,v in updated],old_state_bindings=[engine.bind(p) for p,_ in loaded],
            engine_implementation=engine.bind(ROOT/'behavioral/research/goal33_ax_search.py'),new_native_jobs=0))
        for path,state,proposal in updated:
            save(path,state)
    return export_pending(states,output,transaction=engine.bind(transaction))


def export_pending(states,output,transaction=None):
    """Freeze already reserved trials, including recovery after disk failures."""
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve existing dispatch receipt')
    tasks={};updated=[]
    with ExitStack() as stack:
        for path in sorted(map(Path,states)):stack.enter_context(state_lock(path))
        for path in map(Path,states):
            state=read(path);check_registration(state);task=state['identity']['task']
            candidates=[r for r in state['records'] if r['status']=='pending']
            if task in tasks or not 1<=len(candidates)<=3:
                raise ValueError('One to three existing pending trials per independent task required')
            proposal=dict(status='pending_actual_native_measurements',identity=state['identity'],
                identity_sha256=state['identity_sha256'],candidates=candidates,
                engine='Ax1.3.1_BoTorch0.18.1',model_ready=True,
                unknown_R1_SEM_inferred_not_zero=True,surrogate_values_are_not_results=True,
                new_native_jobs=0,human_fit_accepted=False,goal_complete=False)
            digest=engine.fingerprint(state)
            snapshot=output.parent/'dispatch_states'/task[0]/('s_'+digest[:20]+'.json')
            if not snapshot.exists():write(snapshot,state)
            elif read(snapshot)!=state:raise ValueError('Immutable Ax dispatch snapshot changed')
            history=dict(schema='goal33_Ax_native_history_v1',identity=state['identity'],
                identity_sha256=state['identity_sha256'],records=state['records'],
                objective_signature_sha256=state['objective_signature_sha256'],
                original_support_history_binding=state['provenance']['history_binding'],
                ax_state_snapshot_binding=engine.bind(snapshot))
            history_path=snapshot.with_name('h_'+digest[:20]+'.json')
            if not history_path.exists():write(history_path,history)
            elif read(history_path)!=history:raise ValueError('Immutable Ax history snapshot changed')
            proposal.update(ax_state_binding=engine.bind(snapshot),history_binding=engine.bind(history_path),
                original_support_history_binding=state['provenance']['history_binding'],context='source_0')
            tasks[task]=proposal;updated.append((path,state,proposal))
    first=updated[0][1]
    result=dict(schema='goal33_ax_native_candidates_v1',status='pending_actual_native_measurements',tasks=tasks,
        optimizer='Ax',initial_jobs=first['provenance']['initial_jobs_binding'],
        native_objective_registration=first['provenance']['native_objective_binding'],
        analysis_registration=first['provenance']['objective_registration'],
        initial_jobs_binding=first['provenance']['initial_jobs_binding'],
        native_objective_binding=first['provenance']['native_objective_binding'],
        objective_registration=first['provenance']['objective_registration'],
        engine_provenance=dict(engine=first['engine'],config=first['config'],
            implementation=engine.bind(ROOT/'behavioral/research/goal33_ax_search.py'),
            wrapper=engine.bind(__file__)),optimizer_transaction=transaction,
        new_native_jobs=0,human_fit_accepted=False,goal_complete=False)
    write(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('init');p.add_argument('--task',choices=('3class','4class'),required=True)
    for name in ('history','registration','initial-jobs','state'):p.add_argument('--'+name,type=Path,required=True)
    p=sub.add_parser('tell');p.add_argument('--state',type=Path,required=True);p.add_argument('--scores',nargs='+',type=Path,required=True)
    p=sub.add_parser('ask');p.add_argument('--states',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=3)
    p=sub.add_parser('export');p.add_argument('--states',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    sub.add_parser('environment')
    a=parser.parse_args();tick,cpu=time.monotonic(),time.process_time()
    if a.action=='init':result=initialize(a.task,a.history,a.registration,a.initial_jobs,a.state)
    elif a.action=='tell':result=tell_files(a.state,a.scores)
    elif a.action=='ask':result=ask_files(a.states,a.output,a.count)
    elif a.action=='export':result=export_pending(a.states,a.output)
    else:result=engine.environment()
    result.update(actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    print(json.dumps(result))
