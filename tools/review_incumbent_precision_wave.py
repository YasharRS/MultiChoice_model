"""Independently replay actual native precision TRAIN scores without refitting.

Reference feasibility is unchanged. Parent non-deterioration is reported as a
separate diagnostic, never substituted retrospectively for the original gate.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timezone
import argparse,json,math,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.score_incumbent_precision import prepare,read,bind,bound,RESULT_SCHEMA,BANK_SCHEMA
from tools.score_goal33_native_point import reuse_reference
from tools.review_goal33_native_scores import independent_J,GUARDS
from tools.review_nmda_charge_observers import verify_one
from tools.review_wang_bo_observers import check_calibration
from tools.kaggle_parallel_vision import write_json


def require(value,message):
    if not value:raise ValueError(message)


def assert_close(a,b,tolerance=1e-10):np.testing.assert_allclose(a,b,rtol=0,atol=tolerance)


def response_matrix(rows,k,human):
    """Recount outcomes by condition, equal subject, source and repetition."""
    grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for row in rows:
        g=float(row['noise_level']),int(row['true_label_vision'] if human else row['label'])
        person=row['subject_id'] if human else 'native'
        c=int(row['choice_vision'] if human else row['choice'])
        if c<0:
            require(c==-1 and bool(row.get('tie',False))!=bool(row.get('timeout',False)),
                'An actual omission must be tie or timeout, never an invented choice')
            c=k if row.get('tie',False) else k+1
        require(0<=c<k+2,'Response category outside original task')
        grouped[g][person][row['source_id']][c]+=1
    groups=sorted(grouped);require(len(groups)==5*k,'All class/noise conditions required')
    result=[]
    for g in groups:
        people=[]
        for sources in grouped[g].values():
            per_source=[]
            for counts in sources.values():
                n=sum(counts.values());per_source.append([counts[i]/n for i in range(k+2)])
            people.append(np.mean(per_source,axis=0))
        result.append(np.mean(people,axis=0))
    matrix=np.asarray(result);assert_close(matrix.sum(1),np.ones(len(groups)),1e-12)
    return groups,matrix


def independent_choices(human,native,k):
    groups,h=response_matrix(human,k,True);ng,m=response_matrix(native,k,False)
    require(groups==ng,'Human/native condition ordering differs')
    middle=(h+m)/2
    def kl(p,q):
        keep=p>0
        return float(np.sum(p[keep]*np.log2(p[keep]/q[keep])))
    jsd=float(np.mean([.5*(kl(a,c)+kl(b,c)) for a,b,c in zip(h,m,middle)]))
    correct=np.asarray([g[1] for g in groups]);indices=np.arange(len(groups))
    values=dict(choice_jsd=jsd,accuracy_mae=float(np.mean(abs(m[indices,correct]-h[indices,correct]))),
        max_response_bias=float(max(abs((m[:,:k]-h[:,:k]).mean(0)))),
        tie_fraction=float(m[:,k].mean()),timeout_fraction=float(m[:,k+1].mean()))
    counts=dict(paths=len(native),unique=sum(r['choice']>=0 for r in native),ties=sum(bool(r['tie']) for r in native),
        timeouts=sum(bool(r['timeout']) for r in native))
    groups_report=[dict(noise=g[0],label=g[1],human_response=h[i].tolist(),native_response=m[i].tolist(),
        human_accuracy=float(h[i,g[1]]),native_accuracy=float(m[i,g[1]])) for i,g in enumerate(groups)]
    return values,counts,groups_report


def parent_data(score,task):
    parent=bound(score['parent_measurement'])
    if task=='3class':from tools.score_goal33_native_point import prepare as legacy_prepare
    else:from tools.score_class_shared_coupling import prepare as legacy_prepare
    d=legacy_prepare(parent['registration']['path'],parent['native_bank']['path'],parent['reference_bank']['path'],task,parent['parameter_key'])
    return parent,d


def review(handoff_path,output):
    output=Path(output)
    require(not output.exists(),'Preserve each independent actual-score review')
    cpu,tick=time.process_time(),time.monotonic();handoff=read(handoff_path)
    require(handoff.get('schema')=='goal34_precision_actual_ownTRAIN_handoff_v1'
        and handoff['status']=='ready_for_independent_review' and not handoff['held_outcomes_used']
        and not handoff['Ax_ask_performed'] and len(handoff['measurements'])==4,'Exact four-measurement terminal handoff required')
    reg=bound(handoff['objective_registration']);native=bound(handoff['native_bank']);costs=bound(handoff['native_costs'])
    require(native['schema']==BANK_SCHEMA and native['status']=='verified' and native['jobs_manifest']==handoff['jobs_manifest']
        and costs['verified_bank']==handoff['native_bank'] and costs['jobs_manifest']==handoff['jobs_manifest']
        and costs['terminal_state']==native['terminal_state'] and costs['status']=='native_bank_verified'
        and costs['all_prior_charges_retained'] and costs['new_charge_is_this_block_only'],'Preserved actual source/version/cost ownership differs')
    for prior in costs['prior_costs']:bound(prior)
    for worker in costs['worker_reports']:
        raw=bound(worker['raw_worker_report'])
        require(raw['status']=='complete' and raw['job']['job']==worker['job']
            and raw['job']['account']==worker['account'] and raw['job']['kernel_slug']==worker['ref']
            and worker['version_number']==1,'Actual worker charge attribution differs')
        assert_close(raw['wall_seconds'],worker['wall_seconds'],1e-8)
    rows=[];calibrations={};parents={};seen=set();source_rows={}
    def replay(spec,train,paths,fold,task):
        if spec['sha256'] not in calibrations:
            saved=bound(spec);folder=Path(spec['path']).parent;certificate=read(folder/'independent_replay.json')
            require(certificate['result']==spec and certificate['status']=='independently_replayed_TRAIN_calibration'
                and saved['status']=='TRAIN_calibration_locked','Locked observer and independent certificate required')
            if task=='3class':raw=verify_one(folder,spec,train,paths,fold,3)['families']['M1']['raw']
            else:raw=check_calibration(train,paths,4,fold,saved['calibrations']['parametric'])['replay']['raw']
            value=independent_J(raw,fold['human_human_margins'])
            for n,x in value.items():assert_close(x,certificate['objective'][n],1e-9)
            calibrations[spec['sha256']]=dict(result=spec,certificate=bind(folder/'independent_replay.json'),raw=raw,objective=value)
        return calibrations[spec['sha256']]
    for item in handoff['measurements']:
        score=bound(item['result']);task=score['task'];a=score['parameters']['sensory_event_scale'];key=task,a
        require(key not in seen and task in ('3class','4class') and a in (1.5,2.5),'Foreign/duplicate measured point')
        seen.add(key)
        require(score['schema']==RESULT_SCHEMA and score['registration']==handoff['objective_registration']
            and score['native_bank']==handoff['native_bank'] and score['reference_bank']==handoff['reference_bank']
            and score['native_costs']==handoff['native_costs'] and score['source_sha256']==reg['source_sha256']
            and score['actual_native_objective'] and not score['score_is_surrogate_prediction']
            and not score['held_human_outcomes_read'] and score['noise_variance'] is None
            and score['constraint_noise_variances'] is None,'Only registered actual ownTRAIN/R1 scores may be reviewed')
        d=prepare(handoff['objective_registration']['path'],handoff['native_bank']['path'],handoff['reference_bank']['path'],task,score['parameter_key'])
        require(score['original_TRAIN_signature']==d['fold']['train_signature'] and score['original_TRAIN_margins']==d['fold']['human_human_margins']
            and score['human_TRAIN_rows']==len(d['train']) and score['ownTRAIN_native_paths']==len(d['rows'])
            and score['actual_output_head_sha256']==d['entry']['candidate']['mapping_sha256']
            and score['parameters']==d['entry']['parameters'] and score['native_controls_eligible']==d['gate']['controls_eligible']
            and score['native_controls_eligible'],'Actual input/head/controls/fold support differs')
        metrics={};counts={};groups={}
        for arm,paths in (('candidate',d['rows']),('reference',d['reference'])):
            metrics[arm],counts[arm],groups[arm]=independent_choices(d['train'],paths,int(task[0]))
            for n in GUARDS:assert_close(metrics[arm][n],score['choice_metrics'][arm][n],1e-12)
        deltas={n:metrics['candidate'][n]-metrics['reference'][n]-1e-12 for n in GUARDS}
        feasible=all(v<=0 for v in deltas.values())
        require(score['choice_feasible']==feasible and score['status']==('valid' if feasible else 'measured_infeasible'),'Calibration cannot rescue failed actual choices')
        for n,x in deltas.items():assert_close(x,score['choice_guard_deltas'][n],1e-14)
        reused,cachebind=reuse_reference(Path(score['reference_observer_cache']['path']).parent,d['reference_cache_identity'])
        require(reused['result']==score['reference_calibration'] and cachebind==score['reference_observer_cache'],'Original byte-exact R1 observer reference changed')
        values={}
        for arm,paths in (('candidate',d['rows']),('reference',d['reference'])):
            values[arm]=replay(score[arm+'_calibration'],d['train'],paths,d['fold'],task)
            expected=score['objective_details'] if arm=='candidate' else score['matched_reference_objective']
            for n,x in values[arm]['objective'].items():assert_close(x,expected[n],1e-9)
            for n in GUARDS[:2]:assert_close(values[arm]['raw'][n],metrics[arm][n],1e-12)
        if task not in parents:
            parent,pd=parent_data(score,task)
            require(pd['fold']==d['fold'] and parent['status']=='valid' and parent['held_human_outcomes_read'] is False,'Qualified current parent support changed')
            pm,pc,pg=independent_choices(d['train'],pd['rows'],int(task[0]))
            pv=replay(parent['candidate_calibration'],d['train'],pd['rows'],d['fold'],task)
            for n,x in pv['objective'].items():assert_close(x,parent['objective_details'][n],1e-9)
            parents[task]=dict(measurement=score['parent_measurement'],J=pv['objective']['total'],raw=pv['raw'],choice_metrics=pm,counts=pc,groups=pg)
        parent=parents[task];require(score['parent_measurement']==parent['measurement'],'Current parent changed between amplitudes')
        parent_deltas={n:metrics['candidate'][n]-parent['choice_metrics'][n]-1e-12 for n in GUARDS}
        for n,x in parent_deltas.items():assert_close(x,score['candidate_minus_parent_choice_deltas'][n],1e-14)
        c=values['candidate'];pJ=parent['J'];rJ=values['reference']['objective']['total'];J=c['objective']['total']
        assert_close(J,score['objective'],1e-9);assert_close(J-pJ,score['candidate_minus_parent_J'],1e-9)
        assert_close((pJ-J)/pJ,score['relative_J_improvement_vs_parent'],1e-12)
        endpoint_deltas={n:c['raw'][n]-parent['raw'][n] for n in c['raw']}
        for n,x in endpoint_deltas.items():assert_close(x,score['candidate_minus_parent_endpoint_errors'][n],1e-9)
        rows.append(dict(task=task,amplitude=a,result=item['result'],status=score['status'],parameters=score['parameters'],
            J=J,reference_J=rJ,parent_J=pJ,relative_J_gain_vs_parent=(pJ-J)/pJ,
            choice_feasible=feasible,choice_metrics=metrics,actual_counts=counts,
            reference_guard_deltas=deltas,failed_reference_guards=[n for n,x in deltas.items() if x>0],
            parent_guard_deltas=parent_deltas,parent_all_choice_metrics_nonworse=all(x<=0 for x in parent_deltas.values()),
            raw=c['raw'],parent_raw=parent['raw'],reference_raw=values['reference']['raw'],endpoint_error_deltas_vs_parent=endpoint_deltas,
            original_TRAIN_margins=d['fold']['human_human_margins'],all_five_normalized_errors={
                n:c['raw'][n]/d['fold']['human_human_margins'][m] for n,m in (
                    ('choice_jsd','choice_jsd'),('accuracy_mae','accuracy'),('DT_mean_mae_s','DT'),('RT_mean_mae_s','RT'),('C_mean_mae','C'))},
            groups=groups,human_TRAIN_rows=len(d['train']),ownTRAIN_native_paths=len(d['rows']),
            source_parameter_provenance_verified=True,R1_uncertainty_unresolved=True))
    require(seen=={(t,a) for t in ('3class','4class') for a in (1.5,2.5)},'Complete four-point wave required')
    result=dict(schema='independent_incumbent_precision_actual_TRAIN_review_v34',status='verified',reviewed_at=datetime.now(timezone.utc).isoformat(),
        handoff=bind(handoff_path),native_bank=handoff['native_bank'],native_costs=handoff['native_costs'],records=rows,parents=parents,
        calibrations=list(calibrations.values()),registered_reference_feasibility_unchanged=True,
        parent_nonworse_diagnostics_do_not_replace_original_acceptance=True,
        held_human_outcomes_read=False,new_fits=0,new_native_paths=0,new_remote_submissions=0,
        best_promoted=False,human_fit_accepted=False,goal_complete=False,review_source=bind(__file__),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--handoff',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.handoff,a.output);print(json.dumps(dict(status=r['status'],records=len(r['records']),new_fits=0)))
