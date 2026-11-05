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


def review(requests,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve independent request reviews')
    cpu,tick=time.process_time(),time.monotonic();req=read(requests);reg=bound(req['registration']);engine.environment();tasks={}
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
        if len(rows)!=4 or len(baseline)!=1 or len(pending)!=3 or pending!=data['candidates']:
            raise ValueError('Only one real cached identity plus three pending initial points allowed')
        if baseline[0]['measurement']!=reg['families'][task]['parent_measurement']:
            raise ValueError('Another old point was imported as the baseline')
        old=bound(baseline[0]['measurement']);expected=dict(J=old['objective'],**old['choice_guard_deltas'])
        if set(df['trial_index'])!={baseline[0]['trial_index']} or len(df)!=len(expected) or set(df['metric_name'])!=set(expected):
            raise ValueError('Pending/fantasy observations entered actual Ax data')
        for _,r in df.iterrows():
            if float(r['mean'])!=expected[r['metric_name']] or not np.isnan(r['sem']):
                raise ValueError('Actual baseline J/constraints or unknown R1 SEM changed')
        units=[];keys=set()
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
        u=np.array(units);identity=np.array([0.,2/3,.5])
        rank=int(np.linalg.matrix_rank(u-identity,tol=1e-8))
        minimum=min(float(np.linalg.norm(a-b)) for i,a in enumerate(u) for b in u[i+1:])
        if rank!=3 or minimum<.05:raise ValueError('Initial requests are redundant or do not span the three settings')
        tasks[task]=dict(state_snapshot=data['state_snapshot'],actual_cached_J=old['objective'],
            actual_baseline_metric_rows=len(df),pending_actual_native_points=3,independent_rank=rank,
            minimum_unit_distance=minimum,unknown_SEM_is_NaN_in_actual_SDK=True,
            old_nonidentity_history_points_imported=0,pending_objectives_added=0)
    r=dict(schema='independent_shared_coupling_Ax_initial_requests_review_v33',
        status='verified_six_pending_initial_native_requests_no_fantasy_results',requests=bind(requests),
        source=bind(__file__),tasks=tasks,new_fits=0,new_native_paths=0,new_remote_submissions=0,
        held_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,r);return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--requests',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.requests,a.output);print(json.dumps(dict(status=r['status'],new_native_paths=0)))
