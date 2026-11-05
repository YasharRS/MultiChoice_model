"""Read-only SDK snapshot, baseline-data and pending native request audit."""
from pathlib import Path
from copy import deepcopy
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research import class_shared_coupling_ax as engine
from behavioral.research.class_shared_coupling_plan import STAGE
from behavioral.pilot.common import fingerprint
from tools.score_goal33_native_point import read,bind,bound
from tools.kaggle_parallel_vision import write_json


def observed_metrics(state,baseline,registration,task,score_reviews):
    """Bind every measured row to independent native replay, never a prediction."""
    proof={}
    for spec in score_reviews:
        report=bound(spec)
        if (report.get('schema')!='independently_replayed_shared_coupling_native_wave_v33'
                or report['status']!='verified' or report['registration']!=state['registration']
                or report['held_human_outcomes_read'] or report['new_fits']!=0):
            raise ValueError('An independent actual native TRAIN score review is required')
        for item in report['records']:
            if item['task']==task:
                identity=(item['trial_index'],item['parameter_key'])
                if identity in proof:raise ValueError('Duplicate independent score history')
                proof[identity]=item
    expected={}
    measured=[r for r in state['records'] if r['status'] in ('valid','measured_infeasible')]
    for row in measured:
        score=bound(row['measurement'])
        if row is baseline:
            if row['measurement']!=registration['families'][task]['parent_measurement']:
                raise ValueError('Another old point was imported as the baseline')
        else:
            item=proof.get((row['trial_index'],row['parameter_key']))
            if (item is None or item['result']!=row['measurement'] or item['parameters']!=row['parameters']
                    or item['status']!=row['status'] or item['J']!=row['objective']
                    or item['choice_deltas']!=row['constraints'] or not item['native_controls_eligible']
                    or score['registration']!=state['registration'] or score['held_human_outcomes_read']
                    or not score['actual_native_objective'] or score['score_is_surrogate_prediction']):
                raise ValueError('Every new observation needs exact independent actual native proof')
        values=dict(J=score['objective'],**score['choice_guard_deltas'])
        if (values!=dict(J=row['objective'],**row['constraints'])
                or any(v is not None for v in row['data_SEM'].values())):
            raise ValueError('Actual J/constraint ledger or unknown R1 SEM changed')
        expected.update({(row['trial_index'],n):float(v) for n,v in values.items()})
    if set(proof)!={(r['trial_index'],r['parameter_key']) for r in measured if r is not baseline}:
        raise ValueError('Independent review history and actual Ax history differ')
    return expected


def review(requests,output,score_reviews=()):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve independent request reviews')
    cpu,tick=time.process_time(),time.monotonic();req=read(requests);reg=bound(req['registration']);engine.environment();tasks={}
    proofs=[bind(p) for p in score_reviews];adaptive_tasks=[]
    if req['schema']!='goal33_class_shared_Ax_native_requests_v33' or set(req['tasks'])!={'3class','4class'}:
        raise ValueError('One fresh registered request per task required')
    for task,data in req['tasks'].items():
        state=bound(data['state_snapshot']);engine.validate(state)
        if state['task']!=task or state['identity_sha256']!=data['identity_sha256'] or state['registration']!=req['registration']:
            raise ValueError('Task/family/Ax request identity differs')
        template=bound(reg['families'][task]['template_manifest'])
        if state['template']!=template:raise ValueError('Original registered fixed family changed')
        client=engine._restore(state);df=client.experiment.lookup_data().df
        rows=state['records'];baseline=[r for r in rows if r.get('kind')=='equivalent_cached_native_identity_not_a_new_simulation']
        pending=[r for r in rows if r['status']=='pending']
        measured=[r for r in rows if r['status'] in ('valid','measured_infeasible')]
        if (len(baseline)!=1 or len(pending)!=3 or pending!=data['candidates']
                or len(rows)!=len(measured)+len(pending)):
            raise ValueError('Only independently measured history plus three unresolved proposals allowed')
        adaptive=len(measured)>1;adaptive_tasks.append(adaptive)
        if adaptive and (len(measured)<4 or engine.rank(measured)!=3):
            raise ValueError('Adaptive GP needs four actual independent measurements')
        expected=observed_metrics(state,baseline[0],reg,task,proofs)
        old=bound(baseline[0]['measurement'])
        actual={(int(r['trial_index']),str(r['metric_name'])):float(r['mean']) for _,r in df.iterrows()}
        if len(df)!=len(expected) or actual!=expected:
            raise ValueError('Pending/fantasy observations entered actual Ax data')
        for _,r in df.iterrows():
            if not np.isnan(r['sem']):
                raise ValueError('Actual baseline J/constraints or unknown R1 SEM changed')
        units=[];keys=set();traces=[]
        for r in rows:
            trial=client.experiment.trials[r['trial_index']]
            if trial.arm.parameters!=r['parameters']:raise ValueError('SDK parameters differ from scheduled native parameters')
            expected_status='RUNNING' if r['status']=='pending' else 'COMPLETED'
            if trial.status.name!=expected_status:raise ValueError('SDK pending/observed state differs')
            p=np.array([r['parameters'][n] for n in ('mix','gain','temporal_tilt')])
            u=(p-engine.BOUNDS[:,0])/(engine.BOUNDS[:,1]-engine.BOUNDS[:,0]);units.append(u)
            if np.any(u<0) or np.any(u>1):raise ValueError('Candidate outside registered input domain')
            m=deepcopy(template);m['parameters']=r['parameters']
            payload={n:m[n] for n in sorted(set(m)-{'mapping_sha256'})}
            mapping=fingerprint(payload)
            key=fingerprint(dict(schema=STAGE,task=task,context='source_0',effective_mapping_sha256=mapping,
                parent=m['parent'],TRAIN_signature=m['TRAIN_signature'],parameters=m['parameters']))
            if key!=r['parameter_key'] or mapping!=r['effective_mapping_sha256'] or key in keys:
                raise ValueError('Duplicate/unbound effective native connection')
            keys.add(key)
            if r['status']=='pending' and r['objective'] is not None:raise ValueError('Pending proposal has a fabricated result')
            if r['status']=='pending' and adaptive:
                from behavioral.research.class_shared_ax_trace import review as review_trace
                if r['method']!='Ax_BoTorch_qLogNEI_actual_native_constraints':
                    raise ValueError('Adaptive proposals must come from actual constrained GP acquisition')
                trace=bound(r['GP_trace']['trace'])
                if trace['trial_index']!=r['trial_index'] or trace['parameters']!=r['parameters']:
                    raise ValueError('GP checkpoint belongs to another proposal')
                traces.append(review_trace(r['GP_trace'],state))
        u=np.array(units);identity=np.array([0.,2/3,.5])
        rank=int(np.linalg.matrix_rank(u-identity,tol=1e-8))
        minimum=min(float(np.linalg.norm(a-b)) for i,a in enumerate(u) for b in u[i+1:])
        if rank!=3 or minimum<.05:raise ValueError('Initial requests are redundant or do not span the three settings')
        tasks[task]=dict(state_snapshot=data['state_snapshot'],actual_cached_J=old['objective'],
            actual_baseline_metric_rows=len(df),pending_actual_native_points=3,independent_rank=rank,
            minimum_unit_distance=minimum,unknown_SEM_is_NaN_in_actual_SDK=True,
            actual_observed_points=len(measured),adaptive_GP=adaptive,GP_traces=traces,
            old_nonidentity_history_points_imported=0,pending_objectives_added=0)
    if len(set(adaptive_tasks))!=1:raise ValueError('Both tasks must use the same reviewed acquisition stage')
    r=dict(schema='independent_shared_coupling_Ax_requests_review_v33',
        status=('verified_six_pending_adaptive_native_requests_no_fantasy_results' if adaptive_tasks[0]
                else 'verified_six_pending_initial_native_requests_no_fantasy_results'),requests=bind(requests),
        independently_verified_score_history=proofs,
        source=bind(__file__),tasks=tasks,new_fits=0,new_native_paths=0,new_remote_submissions=0,
        held_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,r);return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--requests',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--score-reviews',type=Path,nargs='*',default=[])
    a=p.parse_args();r=review(a.requests,a.output,a.score_reviews);print(json.dumps(dict(status=r['status'],new_native_paths=0)))
