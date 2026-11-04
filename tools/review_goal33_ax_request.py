"""Read-only Ax observation/pending-request audit; never ask, fit or submit."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research import goal33_ax_search as engine
from tools.build_goal33_ax_native_jobs import initial_stage,validate_requests
from tools.kaggle_parallel_vision import write_json


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def bound(spec):
    if engine.bind(spec['path'])!=spec:raise ValueError('Immutable Ax request/measurement changed')
    return read(spec['path'])


def review(request_path,score_review_path,output):
    request_path,score_review_path,output=map(lambda p:Path(p).resolve(),(request_path,score_review_path,output))
    if output.exists():raise FileExistsError('Preserve every independent Ax request audit')
    request=read(request_path);scores=read(score_review_path)
    if scores['status']!='verified':raise ValueError('Import only independently sealed actual scores')
    initial=request['initial_jobs'];manifest=bound(initial)
    bank_path=Path(scores['native_bank']['path'])
    stage=initial_stage(initial['path'],bank_path);validate_requests(request,stage)
    for name in ('implementation','wrapper'):
        spec=request['engine_provenance'][name]
        if engine.bind(spec['path'])!=spec:raise ValueError('Ax implementation changed after candidate receipt')
    checks={};max_quantization=0.;cpu,tick=time.process_time(),time.monotonic()
    for task,item in request['tasks'].items():
        state=bound(item['ax_state_binding']);history=bound(item['history_binding'])
        engine.validate(state)
        if (state['identity']!=item['identity'] or history['identity']!=item['identity']
                or history['records']!=state['records']):raise ValueError('Current history/state/request identity differs')
        pending=[r for r in state['records'] if r['status']=='pending'];measured=[r for r in state['records'] if r['status']!='pending']
        if pending!=item['candidates'] or len(pending)!=3 or len(measured)!=3:
            raise ValueError('Three actual observations and three pending requests/task required')
        expected_methods=['Ax_BoTorch_qLogNEI_constraints_pending']*2+['Ax_Sobol_informative_noncollinear_initialization']
        if [r['method'] for r in pending]!=expected_methods:raise ValueError('Expected two actual BO requests plus one exploration')
        previous={r['parameter_key'] for r in measured}
        if any(r['parameter_key'] in previous or r['objective'] is not None for r in pending):
            raise ValueError('Duplicate prior point or invented pending objective')
        distances=[float(np.linalg.norm(np.array(a['unit_point'])-b['unit_point']))
            for i,a in enumerate(state['records']) for b in state['records'][i+1:]
            if a['status']=='pending' or b['status']=='pending']
        if min(distances)<.05-1e-12:raise ValueError('Prospective pending-point diversity changed')
        client=engine._restore(state);data=client.experiment.lookup_data().df
        if len(data)!=18 or not data['sem'].isna().all():raise ValueError('Actual18metric observations with unknownSEM required')
        for row in measured:
            receipt=bound(row['measurement'])
            if not any(x['result']==row['measurement'] for x in scores['records']):raise ValueError('No independent score seal for this observation')
            at=data[data.trial_index==row['trial_index']]
            for metric in ('J',*engine.CONSTRAINTS):
                actual=float(at[at.metric_name==metric]['mean'].iloc[0])
                expected=receipt['objective'] if metric=='J' else receipt['choice_guard_deltas'][metric]
                difference=abs(actual-expected);max_quantization=max(max_quantization,difference)
                # Ax1.3.1 serializes its dataframe with ten fractional digits.
                # This checks storage precision, never loosens scientific guards.
                if difference>5.01e-11:raise ValueError('Ax data differ beyond its demonstrated JSON serialization precision')
                if metric!='J' and (actual<=0)!=(expected<=0):raise ValueError('Ax serialization changed scientific constraint feasibility')
            if client.experiment.trials[row['trial_index']].status.name!='COMPLETED':raise ValueError('Observed Ax trial not complete')
        for row in pending:
            if not data[data.trial_index==row['trial_index']].empty:raise ValueError('Fantasy data attached to pending trial')
            if client.experiment.trials[row['trial_index']].status.name!='RUNNING':raise ValueError('Ax lost pending awareness')
        checks[task]=dict(identity_sha256=item['identity_sha256'],actual_imported_points=3,
            pending_actual_native_requests=3,actual_metric_observations=len(data),unknown_SEM_not_zero=True,
            minimum_pending_distance=min(distances),Ax_outcome_constraints=[str(c) for c in client.experiment.optimization_config.outcome_constraints],
            methods=expected_methods,pending_trial_indices=[r['trial_index'] for r in pending],
            state=item['ax_state_binding'],history=item['history_binding'])
    result=dict(schema='independent_goal33_Ax_import_request_contract_review_v1',status='verified',
        reviewed_at=datetime.now(timezone.utc).isoformat(),request=engine.bind(request_path),
        initial_native_score_review=engine.bind(score_review_path),checks=checks,
        builder_validation='initial_stage_and_validate_requests_passed_readonly',actual_optimizer='Ax1.3.1_BoTorch0.18.1',
        Ax_JSON_mean_max_absolute_quantization=max_quantization,all36constraint_objective_values_bound_to_actual_receipts=True,
        scientific_constraint_signs_unchanged=True,full_precision_receipts_and_records_retained=True,
        repaired_interface_and_source_contracts_verified=True,new_ask_calls=0,new_fits=0,new_remote_jobs=0,
        held_human_outcomes_read=False,review_source=engine.bind(__file__),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        best_promoted=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('requests','score-review','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();r=review(args.requests,args.score_review,args.output)
    print(json.dumps(dict(status=r['status'],tasks=list(r['checks']),maximum_Ax_storage_quantization=r['Ax_JSON_mean_max_absolute_quantization'])))
