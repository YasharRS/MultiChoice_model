"""Certify a cached identity baseline, initialize fresh Ax, reserve native jobs.

No remote action or new observer fit. Existing human ownTRAIN counts are
replayed for the identity certificate; held human outcomes are not parsed.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from copy import deepcopy
from contextlib import ExitStack
import argparse,json,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research import class_shared_coupling_ax as engine
from behavioral.research.class_shared_coupling_objective import registration_inputs,joint_from_raw
from tools.score_goal33_native_point import read,bind,bound,prepare as original_prepare
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.class_shared_coupling_source import verify as verify_native_source
from tools.class_shared_coupling_scoring_source import verify as verify_scorer_source


def certificate(task,registration,input_proof):
    reg=registration_inputs(registration,task);proof=read(input_proof);family=reg['families'][task]
    if proof['status']!='verified_offline_inputs_and_unchanged_executor_still_requires_actual_CUDA_gates':
        raise ValueError('Exact independent offline input/serializer proof required')
    verify_native_source(ROOT);verify_scorer_source(ROOT)
    for name,digest in proof['source_sha256'].items():
        if bind(ROOT/name)['sha256']!=digest:raise ValueError('Input proof source changed')
    plans=bound(proof['preparation']);inputs=bound(plans['input_review']);capsules=bound(inputs['preparation'])
    if (proof['tasks'][task]['actual_parent_fixture']!=family['parent_fixture']
            or proof['tasks'][task]['prepared_image_inputs']!=180*int(task[0])
            or capsules['tasks'][task]['manifest']!=family['template_manifest']
            or not inputs['tasks'][task]['physical_slot_seed_clock_schedule_byte_exact']):
        raise ValueError('Offline proof is not the actual identity family/parent')
    template=bound(family['template_manifest']);parent=bound(family['parent_measurement'])
    control=read(Path(family['parent_measurement']['path']).parent/'controller.json')
    if control['status']!='terminal_valid' or control['result']!=family['parent_measurement']:
        raise ValueError('Parent must be genuinely terminal and qualified')
    d=original_prepare(reg['prior_Ax_objective']['path'],parent['native_bank']['path'],
        parent['reference_bank']['path'],task,parent['parameter_key'])
    if (not d['gate']['eligible'] or d['entry']['candidate']['circuit']!=template['parent']['circuit']
            or d['fold']['train_signature']!=template['TRAIN_signature']
            or parent['registration']!=reg['prior_Ax_objective']
            or parent['original_TRAIN_signature']!=d['fold']['train_signature']
            or parent['original_TRAIN_margins']!=d['fold']['human_human_margins']):
        raise ValueError('Native parent/ownTRAIN/fair-observer identity changed')
    for name in d['models']:
        for metric,value in d['models'][name].items():
            np.testing.assert_allclose(value,parent['choice_metrics'][name][metric],atol=1e-12,rtol=0)
    j=joint_from_raw(parent['objective_details']['raw'],d['fold']['human_human_margins'])
    np.testing.assert_allclose(j['total'],parent['objective'],atol=1e-9,rtol=0)
    cal=parent['candidate_calibration'];bound(cal)
    replay_path=Path(cal['path']).parent/'independent_replay.json';replay=read(replay_path)
    if replay['status']!='independently_replayed_TRAIN_calibration' or replay['result']!=cal:
        raise ValueError('Original independently checked observation calibration required')
    np.testing.assert_allclose(replay['objective']['total'],j['total'],atol=1e-9,rtol=0)
    c=dict(status='independently_verified_equivalent_identity_baseline',task=task,
        template_sha256=engine.fingerprint(template),registration=bind(registration),
        input_and_serializer_proof=bind(input_proof),parent_measurement=family['parent_measurement'],
        original_TRAIN_signature=d['fold']['train_signature'],ownTRAIN_rows=len(d['train']),
        actual_native_TRAIN_paths=len(d['rows']),original_calibration=cal,independent_observer_replay=bind(replay_path),
        objective=j['total'],identity_parameters=engine.IDENTITY,
        numeric_neural_child_unchanged=True,full_input_schedule_seed_slot_byte_exact=True,
        new_observer_fits=0,new_native_paths=0,held_human_outcomes_read=False,
        interpretation='Reuse one actual old fixed-parent R1 measurement at the exact identity only; not a new run/repetition or permission to import its other history points.')
    return c,template,parent


def initialize(registration,input_proof,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Keep each Ax initialization')
    output.mkdir(parents=True);records={}
    for task in ('3class','4class'):
        folder=output/task;folder.mkdir();c,m,parent=certificate(task,registration,input_proof)
        write_json(folder/'baseline_certificate.json',c)
        s=engine.bootstrap(task,m,bind(registration),c,parent)
        write_json(folder/'initial_state_00.json',s);write_json(folder/'state.json',s)
        records[task]=dict(state=bind(folder/'state.json'),initial_state=bind(folder/'initial_state_00.json'),
            baseline_certificate=bind(folder/'baseline_certificate.json'),identity_sha256=s['identity_sha256'])
    r=dict(schema='goal33_shared_coupling_Ax_initialization_v33',status='initialized_one_actual_equivalent_baseline_per_task',
        registration=bind(registration),input_proof=bind(input_proof),tasks=records,
        old_other_points_imported=0,new_observer_fits=0,new_native_paths=0,new_remote_submissions=0,
        human_fit_accepted=False,goal_complete=False)
    write_json(output/'initialization.json',r);return r


def check(state):
    engine.validate(state);reg=registration_inputs(state['registration']['path'],state['task'])
    if bind(state['registration']['path'])!=state['registration']:
        raise ValueError('Ax objective binding changed')
    if state['template']!=bound(reg['families'][state['task']]['template_manifest']):
        raise ValueError('Ax template differs from registered family')
    for row in state['records']:
        if row['status']!='pending':bound(row['measurement'])
    return reg


def ask(states,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Keep pending request receipts; never re-ask on a write failure')
    changed=[];tasks={}
    intent=output.with_name(output.stem+'_ask_intent.json')
    if intent.exists():raise FileExistsError('An existing ask intent needs reconciliation, not another ask')
    write_json(intent,dict(status='generating_not_submitted',states=[bind(p) for p in states],generated=[]))
    generated=output.parent/(output.stem+'_generated_states');generated.mkdir(exist_ok=False)
    from behavioral.research.class_shared_ax_trace import capture
    with ExitStack() as locks:
        for p in sorted(map(Path,states)):locks.enter_context(state_lock(p))
        for p in map(Path,states):
            s=read(p);check(s)
            trace_root=output.parent/(output.stem+'_GP_traces')/s['task']
            new,requests=engine.ask(s,3,on_model=lambda client,row:capture(client,row,trace_root),
                on_progress=lambda saved,row:write_json(generated/(s['task']+'_trial_'+str(row['trial_index'])+'.json'),saved))
            write_json(generated/(s['task']+'.json'),new)
            write_json(intent,dict(status='generating_not_submitted',states=[bind(q) for q in states],
                generated=[bind(q) for q in sorted(generated.glob('*.json'))]))
            if s['task'] in tasks:raise ValueError('One state per independent task required')
            tasks[s['task']]=dict(identity_sha256=s['identity_sha256'],candidates=requests,
                baseline_certificate=s['baseline_certificate'],context='source_0')
            changed.append((p,new))
        if set(tasks)!={'3class','4class'} or len({s['registration']['sha256'] for _,s in changed})!=1:
            raise ValueError('One two-task registered finite request required')
        transaction=output.parent/('pending_transaction_'+uuid.uuid4().hex[:12]+'.json')
        write_json(transaction,dict(status='generated_not_submitted',states=[dict(path=str(p.resolve()),state=s) for p,s in changed],
            old_state_bindings=[bind(p) for p,_ in changed],new_native_paths=0))
        for p,s in changed:
            snapshot=output.parent/'pending_states'/s['task']/(engine.fingerprint(s)+'.json')
            if snapshot.exists():raise FileExistsError('Immutable pending state already exists')
            write_json(snapshot,s);tasks[s['task']]['state_snapshot']=bind(snapshot)
            write_json(p,s)
    result=dict(schema='goal33_class_shared_Ax_native_requests_v33',status='six_pending_actual_native_measurements',
        registration=changed[0][1]['registration'],tasks=tasks,transaction=bind(transaction),
        engine='Ax1.3.1_BoTorch0.18.1',objective_values_added=0,old_other_points_imported=0,
        new_native_paths=0,new_remote_submissions=0,human_fit_accepted=False,goal_complete=False)
    write_json(output,result)
    write_json(intent,dict(status='complete_pending_requests_preserved',requests=bind(output),
        generated=[bind(q) for q in sorted(generated.glob('*.json'))]))
    return result


def tell(state_path,scores):
    from behavioral.research.class_shared_coupling_contract import BANK_SCHEMA
    state_path=Path(state_path);receipts=[]
    with state_lock(state_path):
        state=read(state_path);reg=check(state);protocol=bound(reg['protocol'])
        fold=next(f for f in protocol['tasks'][state['task']]['folds']['source'] if f['fold']==0)
        for path in scores:
            score=read(path);receipt=bind(path);control=read(Path(path).parent/'controller.json')
            if control['status']!='terminal_'+score['status'] or control['result']!=receipt:
                raise ValueError('Only genuinely terminal ownTRAIN scores may be told')
            bank=bound(score['native_bank'])
            if bank['schema']!=BANK_SCHEMA or bank['status']!='verified':
                raise ValueError('Actual independently verified new native bank required')
            if score['status'] in ('valid','measured_infeasible','native_control_infeasible'):
                if (score['source_sha256']!=reg['source_sha256']
                        or score['original_TRAIN_signature']!=fold['train_signature']
                        or score['original_TRAIN_margins']!=fold['human_human_margins']
                        or score['reference_bank']!=reg['reference_bank']):
                    raise ValueError('Actual score uses another source/support/margin/reference')
            matching=[r for r in state['records'] if r['parameter_key']==score['parameter_key']]
            if len(matching)==1 and matching[0].get('measurement')==receipt:
                receipts.append(dict(measurement=receipt,status='already_imported_no_duplicate'));continue
            old=deepcopy(state);state=engine.tell(state,score,receipt)
            snapshot=state_path.parent/'state_snapshots'/(engine.fingerprint(old)+'.json')
            if not snapshot.exists():write_json(snapshot,old)
            write_json(state_path,state);receipts.append(dict(measurement=receipt,status='imported_actual_native'))
    return dict(status='actual_native_results_told',state=bind(state_path),receipts=receipts,
        new_native_paths=0,new_fits=0,human_fit_accepted=False,goal_complete=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('init')
    for n in ('registration','input-proof','output'):a.add_argument('--'+n,type=Path,required=True)
    a=sub.add_parser('ask');a.add_argument('--states',type=Path,nargs='+',required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('tell');a.add_argument('--state',type=Path,required=True);a.add_argument('--scores',type=Path,nargs='+',required=True)
    args=p.parse_args();cpu,tick=time.process_time(),time.monotonic()
    try:
        if args.action=='init':r=initialize(args.registration,args.input_proof,args.output)
        elif args.action=='ask':r=ask(args.states,args.output)
        else:r=tell(args.state,args.scores)
    except Exception as exc:
        if args.action=='ask':
            write_json(args.output.with_name(args.output.stem+'_failure_'+uuid.uuid4().hex[:12]+'.json'),
                dict(status='failed_preserve_intent_and_partial_proposals_no_reask',error=type(exc).__name__+': '+str(exc),
                     actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
                     new_remote_submissions=0,new_native_paths=0))
        raise
    r.update(actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    # Retain the actual process charge outside immutable task snapshots.
    if args.action=='init':destination=args.output/'initialization_costs.json'
    elif args.action=='ask':destination=args.output.with_name(args.output.stem+'_costs.json')
    else:destination=args.state.parent/('tell_costs_'+uuid.uuid4().hex[:12]+'.json')
    write_json(destination,r)
    print(json.dumps(dict(status=r['status'],new_native_paths=0,process_seconds=r['actual_process_seconds'])))
