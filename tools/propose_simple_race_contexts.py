"""OwnTRAIN first adaptive control points, initially restoring choice feasibility."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import make_target,score
from behavioral.research.wang_bo_observation import own_pilot_rows,revision29_objective
from behavioral.research.counter_context_gp import canonical,decode,propose,BOUNDS
from tools.propose_wang_bo_contexts import metrics,jackknife
from tools.simple_race_observer_inputs import bind,bound,checked_inputs
from tools.fit_wang_bo_observers import checked_inputs as Wang_inputs
from tools.kaggle_parallel_vision import write_json
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
REG=ROOT/'research/SIMPLE_RACE_CONTEXT_GP_20261103_v29.json'
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'

def register():
    if REG.exists():raise FileExistsError('Retain prospective control GP registration')
    names=('tools/propose_simple_race_contexts.py','behavioral/research/counter_context_gp.py','behavioral/research/wang_bo_search.py','behavioral/research/wang_bo_search_v2.py',
        'tools/propose_wang_bo_contexts.py','tools/simple_race_observer_inputs.py')
    r=dict(schema='prospective_same_input_counter_context_GP_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        source_sha256={n:sha(ROOT/n) for n in names},counter_observer_registration=bind(ROOT/'research/SIMPLE_TEMPORAL_RACE_OBSERVERS_20261103_v29.json'),
        counter_observer_ledger=bind(BASE/'simple_temporal_race_observers_01/outer_ledger.json'),counter_TRAIN_review=bind(BASE/'simple_temporal_race_observers_TRAIN_review_02/TRAIN_verification.json'),
        reference_observer_ledger=bind(BASE/'Wang_BO_reference_observers_01/outer_ledger.json'),reference_TRAIN_review=bind(BASE/'Wang_BO_reference_observers_TRAIN_review_01/TRAIN_verification.json'),
        demonstrated_no_feasible_counter=bind(BASE/'initial_behavioral_TRAIN_choice_guards_01.json'),
        scope='One proposal in each original ownTRAIN context/task;3counterparameters,8actualoutcomeindependentinitialcounterpoints. Actual Wang reference supplies only fixed fair choice thresholds, never a fake counter GP observation.',
        objective='Unchanged Goal29 choice/meanDT/meanRT/meanC with original200ownTRAINhuman-human margins; only converged complete reporter gets J.',
        constraints=['choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction'],constraint_direction='Counter raw ownTRAIN discrepancy/rate <= matching cached referenceR3; all equalities retain original1e-12 numeric guard.',
        acquisition='If no actually feasible measured counter: maximize product of marginal GP constraint probabilities x observer-support probability; no invented EI incumbent. Then same64point noisyEI when feasiblecounterexists.4096Sobol3Dseed0.',
        primary_source=dict(title='Bayesian Optimization with Unknown Constraints',authors='Gelbart, Snoek, Adams',year=2014,url='https://arxiv.org/pdf/1403.5607',section='3.2, Eq9',
            relation='Feasibility-first acquisition principle only. Our empirical-BayesMLE kernels, product approximation and conditionalR3variance are explicit; not a fullMCMC/entropy-search reproduction.'),
        history='Use only this ownTRAIN human target, samecontext counter maps and actual counter choices. No foreign adaptive proposals/labels or reference-model parameters in the counter GP.',
        observation_noise='Delete repeat0/1/2 with lockedR3reporter. Constraint differences use correspondingly indexed reference repeats with distinctRNGalgorithm; this is not bit-identicalCRN or fullmodeluncertainty.',
        failed_reporter='Actual counter choices still inform choice constraints; no jointobjective for failed/missing report support. No fitretry or surrogate score substitution.',
        parameter_order=['log2_gain_relative','contrast','log2_actual_integer_bound'],bounds=BOUNDS.tolist(),integer_bound='Canonicalize log2(round(2**z)) before kernel and duplicate exclusion.',
        maximum_new_logical_points=20,local_numerical_cap_seconds=None,maximum_single_thread_fitters=2,held_evaluation_performed=False,
        actual_new_counter_paths=0,new_Wang_paths=0,remote_submissions=0,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    if bound(r['demonstrated_no_feasible_counter'])['feasible_contexts']!=0:raise ValueError('Restoration rationale changed')
    write_json(REG,r);return r

def run(output):
    output=Path(output).resolve();r=read(REG);tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Preserve every new control suggestion attempt')
    for n,d in r['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective counter GP code changed')
    reg=bound(r['counter_observer_registration']);ledger=bound(r['counter_observer_ledger']);seal=bound(r['counter_TRAIN_review']);reference=bound(r['reference_observer_ledger']);refseal=bound(r['reference_TRAIN_review'])
    if seal['observer_ledger']!=r['counter_observer_ledger'] or refseal['observer_ledger']!=r['reference_observer_ledger'] or seal['held_evaluation_performed'] or refseal['held_evaluation_performed']:raise ValueError('Matched independent TRAIN seals required')
    output.mkdir(parents=True);histories=[];proposals=[]
    for attempt in ledger['attempts']:
        task=attempt['task'];k=int(task[0]);saved=bound(attempt['result']);protocol,ids,samples,arms=checked_inputs(reg,task);goal=bound(reg['goal'])['tasks'][task];basegain=goal['reference_candidate']['gain']
        _,_,_,Wang=Wang_inputs(bound(reg['observation_registration']),task);old=bound(next(a['result'] for a in reference['attempts'] if a['task']==task));human=[v for v in read_rows(protocol['dataset']['trials_path']) if v['task']==task];sources={samples[i]['source_id'] for i in ids}
        cap=FrozenCaseEvidenceCapsule(Path(goal['capsule_manifest']['path']).parent,goal['capsule_manifest']['sha256'],task,goal['identity']['checkpoint_sha256']);e=np.asarray(cap.arrays['causal-kernel']['test_noisy']);m=e.mean(2,keepdims=True);flat=(e-m).ravel();mean=np.broadcast_to(m,e.shape).ravel();cache={}
        def domain(pool):
            if 'pool' in cache and np.array_equal(cache['pool'],pool):return cache['mask'].copy()
            decoded=decode(pool,basegain);mask=[]
            for start in range(0,len(pool),32):
                p=decoded[start:start+32];maximum=(mean[None,:]+p[:,1,None]*flat[None,:]).max(1);mask.extend(maximum*40*p[:,0]/goal['visual_connector']['positive_scale95']*.0001<=1.)
            result=np.asarray(mask,bool);cache.update(pool=pool.copy(),mask=result.copy());return result
        for context in saved['contexts']:
            fold=next(f for f in protocol['tasks'][task]['folds'][context['grouping']] if f['fold']==context['fold']);train,proof=own_pilot_rows(human,fold,context['grouping'],sources);refctx=next(c for c in old['contexts'] if c['name']==context['name'])
            if proof!=context['TRAIN_proof'] or proof!=refctx['TRAIN_proof']:raise ValueError('Counter/reference ownTRAIN support differs')
            ref=bound(refctx['models']['reference']['TRAIN_result']);h=ref['calibrations']['parametric']['training']['human_response_matrix'];use=set(proof['source_ids']);refrows=[v for v in Wang['reference']['rows'] if v['source_id'] in use];baseline=metrics(refrows,k,h);leavebase={j:metrics([v for v in refrows if v['repeat']!=j],k,h) for j in (0,1,2)};target=make_target(train,k,norms=fold['norms']);records=[]
            for name,info in arms.items():
                model=context['models'][name];rows=[v for v in info['rows'] if v['source_id'] in use];values=metrics(rows,k,h);setting=info['setting'];z=np.array([np.log2(setting['gain']/basegain),setting['contrast'],np.log2(setting['bound'])]);unit=(z-BOUNDS[:,0])/np.diff(BOUNDS,axis=1).ravel()
                dif={n:values[n]-baseline[n] for n in r['constraints']};leave={j:metrics([v for v in rows if v['repeat']!=j],k,h) for j in (0,1,2)}
                variance={n:jackknife([leave[j][n]-leavebase[j][n] for j in (0,1,2)]) for n in r['constraints']}
                row=dict(task=task,context=context['name'],id=name,model_family='independent_Bernoulli_race_control',full_native_Wang=False,proposal_origin='common_outcome_independent_initial',unit_point=unit.tolist(),setting=setting,eligible=False,joint=None,variance=None,constraints=dif,constraint_variance=variance,
                    TRAIN_proof=proof,endpoint=info['endpoint'],source_TRAIN_result=model.get('TRAIN_result'),held_outcomes_used=False)
                if model['status']=='TRAIN_calibration_locked':
                    if not any(c['task']==task and c['context']==context['name'] and c['arm']==name and c['TRAIN_result']==model['TRAIN_result'] for c in seal['checked']):raise ValueError('Counter joint objective lacks TRAIN seal')
                    fit=bound(model['TRAIN_result']);c=fit['calibrations']['parametric'];v=[revision29_objective(score(target,make_native([v for v in rows if v['repeat']!=j],k),c),fold)['total'] for j in (0,1,2)]
                    row.update(eligible=True,joint=fit['v29_objective']['total'],variance=jackknife(v) if all(x is not None for x in v) else 1.,locked_reporter_leave_one_values=v)
                records.append(row)
            histories.extend(records);suggestion=propose(records,task,context['name'],gain0=basegain,seed=0,domain=domain)
            for point in suggestion.get('new_proposals',[]):point.update(logical_candidate_id='race-v29-'+task+'-'+context['name']+'-f1',original_ownTRAIN_signature=proof['original_ownTRAIN_signature'],pilot_TRAIN_signature=proof['pilot_TRAIN_signature'])
            proposals.append(suggestion);write_json(output/'progress.json',dict(task=task,context=context['name'],contexts_done=len(proposals),phase='counter_feasibility_restoration_suggestions'))
    result=dict(schema='ownTRAIN_counter_GP_proposals_v29',status='proposals_require_actual_counter_measurement',registration=bind(REG),histories=histories,proposals=proposals,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_local_ledgers=[r['counter_observer_ledger'],r['counter_TRAIN_review'],r['reference_observer_ledger']],new_Wang_paths=0,new_counter_paths=0,held_evaluation_performed=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output/'proposals.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.register:r=register()
    else:
        from tools.cpu_fit_slots import reserve
        with reserve(BASE.parent/'cpu_fit_slots',timeout=60):r=run(a.output)
    print(json.dumps(dict(status=r.get('status'))))
