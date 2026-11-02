"""Held comparison of independently locked current confidence maps.

All native choices and old empirical time predictions stay exact. No fit or
model selection occurs here. Conditional confidence diagnostics are secondary.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from copy import deepcopy
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native,quadrature,weighted_quantile,balanced_weights
from behavioral.research.human_native_comparison import training_rows,native_rows
from behavioral.research.pooled_observation import make_target,score,predict_means,_mae,endpoint_valid
from behavioral.research.mean_confidence_transfer import means,point_predictions
from tools.confidence_transfer_common import require,load_task,signature
from tools.fit_human_bridge_native import binding
from tools.summarize_pooled_human_fit import METRICS,summarize_records,ratios
from tools.summarize_staged_pooled_fit import paired_comparison
from tools.kaggle_parallel_vision import write_json


def require_TRAIN_review(proof,plan,ledger):
    if (proof.get('status')!='verified' or not proof.get('all40context_arm_views_verified')
            or proof.get('held_evaluation_performed') is not False or proof.get('plan')!=plan or proof.get('ledger')!=ledger):
        raise ValueError('Exact independent TRAIN verification required before held observations')
    pairs={(r['task'],r['context'],r['arm']) for r in proof['selection']}
    expected={(t,f'{g}_{i}',a) for t in ('3class','4class') for g in ('source','subject') for i in range(5) for a in ('reference','pipeline')}
    if pairs!=expected or len(proof['selection'])!=40:raise ValueError('Complete frozen routing required')


def route(fits,task,name,arm,family,locked):
    if family not in ('old_gap','geometry','selected','old_histogram'):raise ValueError('Unregistered confidence route')
    path=fits/task/name/arm/'TRAIN_result.json';r=read(path)
    if r.get('status')=='reused_reference_exactly':require(r['reference_result']);r=read(r['reference_result']['path'])
    if r['selected']!=locked:raise ValueError('Held data cannot choose confidence family')
    chosen='M0' if family=='geometry' and 'M0' in r['full_models'] else locked if family=='selected' else 'old_gap'
    if chosen=='old_gap':return None
    spec=r['full_models'][chosen];require(spec);model=read(spec['path'])
    if model['status']!='converged' or model['family']!=chosen:raise ValueError('Invalid confidence calibration has no held score')
    return model


def correlation(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float);mask=np.isfinite(a)&np.isfinite(b)
    if mask.sum()<3 or np.ptp(a[mask])==0 or np.ptp(b[mask])==0:return None
    return float(spearmanr(a[mask],b[mask]).statistic)


def secondary(human,native,calibration,model):
    n=make_native(native,int(native[0]['task'][0]));z=quadrature(0);t=np.array(calibration['theta']);valid=n.valid_indices
    if model is None:
        confidence=100*expit(t[4]+t[5]*n.log_gap[:,None]+t[6]*z[None,:,2]);points=confidence.mean(1)
    else:
        x=(np.column_stack((n.log_gap,n.log_latency))-model['scales']['mean'])/model['scales']['rms'];v=np.array(model['theta'])
        linear=v[0]+v[1]*x[:,0]+(v[2]*x[:,1] if model['family']=='M1' else 0.)
        confidence=100*expit(linear[:,None]+v[-1]*z[None,:,2]);points=confidence.mean(1)
    dt=np.exp(n.log_latency+t[0])*np.exp(t[1]*z[:,0]).mean();rt=dt+np.exp(t[2]+t[3]*z[:,1]).mean()
    rows=[]
    for noise in sorted({float(r['noise_level']) for r in human}):
        for correct in (False,True):
            h=[r for r in human if float(r['noise_level'])==noise and endpoint_valid(r,'C') and endpoint_valid(r,'choice')
                and (int(r['choice_vision'])==int(r['true_label_vision']))==correct]
            ids=[j for j,i in enumerate(valid) if float(native[i]['noise_level'])==noise and (native[i]['choice']==native[i]['label'])==correct]
            hm=float(np.average([r['confidence_0_100'] for r in h],weights=balanced_weights(h,True))) if h else None
            nm=float(np.average(points[ids],weights=n.weights[valid[ids]])) if ids else None
            hq=weighted_quantile([r['confidence_0_100'] for r in h],balanced_weights(h,True)).tolist() if h else None
            mq=weighted_quantile(confidence[ids].ravel(),np.repeat(n.weights[valid[ids]]/64,64)).tolist() if ids else None
            rows.append(dict(noise_level=noise,correct=correct,human_mean_C=hm,model_mean_C=nm,human_quantiles_C=hq,model_quantiles_C=mq,
                human_rows=len(h),native_paths=len(ids),missing_model_group=bool(h and not ids)))
    image={};hvalues=[];mvalues=[];htime=[];mtime=[]
    for r in human:
        if endpoint_valid(r,'C'):image.setdefault((r['source_id'],float(r['noise_level'])),[]).append(r)
    for key,values in image.items():
        ids=[j for j,i in enumerate(valid) if (native[i]['source_id'],float(native[i]['noise_level']))==key]
        if ids:
            hvalues.append(float(np.average([r['confidence_0_100'] for r in values],weights=balanced_weights(values,True))))
            mvalues.append(float(np.average(points[ids],weights=n.weights[valid[ids]])))
            times=[r for r in values if endpoint_valid(r,'DT')]
            htime.append(float(np.average([r['decision_time_s'] for r in times],weights=balanced_weights(times,True))) if times else np.nan)
            mtime.append(float(np.average(dt[ids],weights=n.weights[valid[ids]])))
    return dict(noise_by_correctness=rows,image_noise_groups=len(image),image_noise_groups_with_native_confidence=len(hvalues),
        image_mean_C_spearman=correlation(hvalues,mvalues),human_image_C_DT_spearman=correlation(hvalues,htime),
        model_image_C_DT_spearman=correlation(mvalues,mtime),report_quadrature_points=64,actual_native_repeats_per_image=1,
        quadrature_not_extra_neural_trials=True)


def compare(registration,output):
    tick=time.monotonic();cpu=time.process_time();registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every held comparison')
    reg=read(registration)
    for key in ('fit_plan','fit_ledger','TRAIN_review'):require(reg[key])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered held interpretation changed')
    proof=read(reg['TRAIN_review']['path']);require_TRAIN_review(proof,reg['fit_plan'],reg['fit_ledger'])
    if proof['source_sha256']!=sha(ROOT/'tools/review_mean_confidence_transfer.py'):raise ValueError('TRAIN reviewer changed after sealing')
    fits=Path(reg['fit_plan']['path']).parent;plan=read(reg['fit_plan']['path']);require(plan['registration']);fitreg=read(plan['registration']['path'])
    for r in proof['selection']:
        require(r['result'])
        if r['result']!=binding(fits/r['task']/r['context']/r['arm']/'TRAIN_result.json'):
            raise ValueError('Verified confidence record belongs to another context')
    locked={(r['task'],r['context'],r['arm']):r['selected'] for r in proof['selection']};results={};checks=[];secondary_results=[]
    output.mkdir()
    for task in fitreg['tasks']:
        protocol,human,views=load_task(fitreg,task);k=int(task[0]);require(reg['baseline_comparisons'][task]);baseline=read(reg['baseline_comparisons'][task]['path']);results[task]={}
        for grouping in ('source','subject'):
            records={a:{f:[] for f in ('old_gap','geometry','selected','old_histogram')} for a in ('reference','pipeline')}
            field='source_id' if grouping=='source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                name=f"{grouping}_{fold['fold']}";held=[r for r in human if r[field] in fold['validation_ids']];target=make_target(held,k,norms=fold['norms'])
                for arm in ('reference','pipeline'):
                    v=views[name,arm];nv=[r for r in v['native'] if r['source_id'] in fold['validation_ids']] if grouping=='source' else v['native'];n=make_native(nv,k)
                    old=score(target,n,v['old_calibration']);require(v['old_TRAIN_result']);oldfit=read(v['old_TRAIN_result']['path'])
                    for family in records[arm]:
                        model=route(fits,task,name,arm,family,locked[task,name,arm]);value=deepcopy(old)
                        if family=='old_histogram':
                            hist=next(c for c in oldfit['calibrations'] if c['kind']=='histogram')
                            if hist['status']!='converged':raise ValueError('Invalid old histogram control')
                            value=score(target,n,hist['calibration'])
                        elif model is not None:
                            c=means(n,model);error=_mae(target.means['C'],c,fold['norms']['C']);value['endpoint_errors']['C']=error
                            value['C_mean_mae']=error['raw'];value['confidence_standardized']=error['standardized']
                            value['total']=(value['choice_standardized']+value['time_standardized']+error['standardized'])/3
                            for row,p in zip(value['curves'],c):row['model']['C']=float(p) if np.isfinite(p) else None
                        for metric in ('choice_jsd','accuracy_mae','DT_mean_mae_s','RT_mean_mae_s'):
                            np.testing.assert_allclose(value[metric],old[metric],rtol=0,atol=1e-12)
                        if family!='old_histogram':
                            # Independent raw-count predictor also replays the held C means.
                            from tools.review_mean_confidence_transfer import recount
                            if model is not None:
                                raw=recount(held,nv,model);np.testing.assert_allclose(raw['mean_absolute_error_points'],value['C_mean_mae'],rtol=0,atol=1e-9)
                            checks.append(dict(task=task,context=name,arm=arm,family=family,choices_and_times_unchanged=True))
                        records[arm][family].append(dict(status='converged',fold=fold['fold'],validation_rows=len(held),metrics={m:value[m] for m in METRICS},
                            ratios=ratios(value,fold),curves=value['curves'],condition_groups=value['condition_groups'],native_response_matrix=value['native_response_matrix'],
                            human_response_matrix=value['human_response_matrix'],human_valid_counts=value['human_valid_counts'],missing_model_groups=max(e['missing_model_groups'] for e in value['endpoint_errors'].values())))
                        if family in ('old_gap','selected'):secondary_results.append(dict(task=task,context=name,grouping=grouping,arm=arm,family=family,
                            **secondary(held,nv,v['old_calibration'],model)))
            q={a:{f:summarize_records(values,k) for f,values in families.items()} for a,families in records.items()}
            q['noimage']=baseline['results'][grouping]['noimage']
            q['paired']={f:paired_comparison(q['pipeline'][f],q['reference'][f],q['noimage']) for f in ('old_gap','geometry','selected')}
            for arm,oldarm in [('reference','reference'),('pipeline','selected' if task=='3class' else 'pipeline')]:
                for family,oldfamily in [('old_gap','parametric'),('old_histogram','histogram')]:
                    a=q[arm][family]['metrics']['weighted'];b=baseline['results'][grouping][oldarm][oldfamily]['metrics']['weighted']
                    for metric in METRICS:np.testing.assert_allclose(a[metric],b[metric],rtol=0,atol=1e-9)
            results[task][grouping]=q
            write_json(output/'progress.json',dict(task=task,grouping=grouping,held_replays=len(checks),new_fits=0))
    result=dict(schema='current_mean_confidence_transfer_held_comparison_v1',status='complete',registration=binding(registration),TRAIN_review=reg['TRAIN_review'],
        results=results,independent_held_replays=checks,secondary_confidence=secondary_results,all_original_human_observations=25200,subjects_per_task=20,
        selected_family_locked_before_held=True,choices_and_old_DT_RT_unchanged=True,new_fits=0,new_native_paths=0,context_specific_pipeline_not_final_identity=True,
        native_repeats_per_image_per_head=1,final_R10_confirmation=False,independent_new_population_test=False,
        human_fit_accepted=False,goal_complete=False,source_sha256=sha(__file__),prior_ledger=reg['TRAIN_review'],all_prior_costs_retained=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=compare(a.registration,a.output);print(json.dumps(dict(status=r['status'],held_replays=len(r['independent_held_replays']))))
