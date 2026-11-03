"""Same-support ownTRAIN calibration and explicit revision29 mean objective.

Keep the existing seven-parameter empirical reporting model. Source signatures
of the full original outerTRAIN and of the pilot subset remain separate. A
missing predicted behavioral group cannot become a valid GP objective merely
because its raw error was omitted from an available-case mean.
"""
from pathlib import Path
from copy import deepcopy
import time
import numpy as np
from scipy.optimize import minimize
from behavioral.research.human_native_comparison import training_rows
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target,fit_staged,score,initial_theta,_mae
from behavioral.research.pooled_confidence_support import ConfidenceSupport
from behavioral.pilot.observation import make_native,BOUNDS,parameter_report
from tools.kaggle_parallel_vision import write_json


def own_pilot_rows(all_task_rows,fold,grouping,source_ids):
    full=training_rows(all_task_rows,fold,grouping)
    sources=set(source_ids);pilot=[r for r in full if r['source_id'] in sources]
    if not pilot:raise ValueError('Empty ownTRAIN pilot; no held fallback')
    return pilot,dict(original_ownTRAIN_signature=fold['train_signature'],original_ownTRAIN_rows=len(full),
        pilot_TRAIN_signature=training_signature(pilot),pilot_TRAIN_rows=len(pilot),
        source_ids=sorted({r['source_id'] for r in pilot}),held_rows_used_for_fitting=False)


def revision29_objective(details,fold):
    margins=fold['human_human_margins']
    if any(not np.isfinite(margins[k]) or margins[k]<=0 for k in ('choice_jsd','accuracy','DT','RT','C')):
        raise ValueError('Positive original human-human TRAIN margins required')
    raw=dict(choice_jsd=details['choice_jsd'],accuracy_mae=details['accuracy_mae'],
             DT_mean_mae_s=details['DT_mean_mae_s'],RT_mean_mae_s=details['RT_mean_mae_s'],C_mean_mae=details['C_mean_mae'])
    missing={k:int(details['endpoint_errors'][k]['missing_model_groups']) for k in ('DT','RT','C')}
    observed={k:int(details['endpoint_errors'][k]['observed_groups']) for k in ('DT','RT','C')}
    valid=all(v is not None and np.isfinite(v) and v>=0 for v in raw.values()) and not any(missing.values()) and all(v>0 for v in observed.values())
    result=dict(status='valid_complete_means' if valid else 'incomplete_behavioral_support',raw=raw,
        original_TRAIN_margins=dict(margins),missing_model_groups=missing,observed_groups=observed,
        total=None,choice_component=None,time_component=None,confidence_component=None,
        legacy_total_not_reused=True,held_metrics_used=False)
    if valid:
        choice=.5*(raw['choice_jsd']/margins['choice_jsd']+raw['accuracy_mae']/margins['accuracy'])
        timing=.5*(raw['DT_mean_mae_s']/margins['DT']+raw['RT_mean_mae_s']/margins['RT'])
        confidence=raw['C_mean_mae']/margins['C']
        result.update(total=float((choice+timing+confidence)/3),choice_component=float(choice),
            time_component=float(timing),confidence_component=float(confidence))
    return result


def fit_confidence_starts(target,native,time_fit,*,attempt_seconds,max_nfev,progress=None):
    """Three deterministic starts, same family/bounds, exact gap support."""
    if time_fit.get('status')!='converged' or time_fit.get('confidence',{}).get('kind')!='histogram':
        raise ValueError('Converged same-TRAIN mean-time fit required')
    if score(target,native,time_fit)!=time_fit['training']:raise ValueError('Time fit is not this TRAIN/native set')
    support=ConfidenceSupport(native);initial=initial_theta(target,native)
    if not support.native_points:raise ValueError('No actual unique decisions; no synthetic confidence')
    # Alternate starts retain the TRAIN-derived center at the weighted mean
    # log-gap; they do not use held confidence or pick a different model family.
    starts=[initial[4:].copy()];weights=native.weights[native.valid_indices]
    mean_gap=float(np.average(native.log_gap,weights=weights));center=initial[4]+initial[5]*mean_gap
    for slope in (.25,3.):starts.append(np.clip([center-slope*mean_gap,slope,initial[6]],BOUNDS[4:,0],BOUNDS[4:,1]))
    attempts=[];accepted=[]
    for index,start in enumerate(starts):
        tick=time.monotonic();calls=0;last=tick;start_loss=_mae(target.means['C'],support.predict(start),target.norms['C'])['standardized']
        def objective(values):
            nonlocal calls,last
            if time.monotonic()-tick>=attempt_seconds:raise TimeoutError('Per-attempt confidence watchdog')
            calls+=1
            if progress and time.monotonic()-last>5:progress(dict(phase='confidence',start=index,evaluations=calls));last=time.monotonic()
            return _mae(target.means['C'],support.predict(values),target.norms['C'])['standardized']
        rec=dict(start=index,initial=start.tolist(),initial_objective=float(start_loss),status='started')
        try:
            fitted=minimize(objective,start,method='Powell',bounds=BOUNDS[4:],options=dict(maxfev=int(max_nfev),maxiter=100,xtol=1e-4,ftol=1e-5))
            value=float(_mae(target.means['C'],support.predict(fitted.x),target.norms['C'])['standardized'])
            valid=bool(fitted.success and np.isfinite(value) and value<=start_loss+1e-8
                and np.all(fitted.x>=BOUNDS[4:,0]-1e-12) and np.all(fitted.x<=BOUNDS[4:,1]+1e-12))
            rec.update(status='converged' if valid else 'nonconverged_or_worse',solver_success=bool(fitted.success),theta=fitted.x.tolist(),objective=value,message=str(fitted.message))
            if valid:accepted.append((value,index,fitted.x.copy()))
        except Exception as exc:rec.update(status='failed',error=type(exc).__name__+': '+str(exc))
        rec.update(evaluations=calls,wall_seconds=time.monotonic()-tick);attempts.append(rec)
    if not accepted:return dict(status='confidence_fit_failed',attempts=attempts)
    value,index,values=min(accepted,key=lambda r:(r[0],r[1]));theta=np.asarray(time_fit['theta'],float).copy();theta[4:]=values
    result=deepcopy(time_fit);result.update(status='converged',confidence=dict(kind='parametric'),theta=theta.tolist(),
        parameters=parameter_report(theta),attempts=attempts,selected_start=index,confidence_training_objective=value,
        training=score(target,native,dict(theta=theta,confidence=dict(kind='parametric'))),
        optimization='bounded_Powell_three_TRAIN_only_starts_exact_gap_support',fitted_free_parameters=5,
        fixed_moment_dispersion_parameters=['sigmaD','sigmaM'],neural_repetitions_added=0)
    initial_score=score(target,native,dict(theta=initial,confidence=dict(kind='parametric')))
    if result['training']['total']>initial_score['total']+1e-8:raise ValueError('Reporting fit worse than moment start')
    return result


def calibrate(train,native_rows,k,fold,output,*,limits,max_nfev,progress=None):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);tick,cpu=time.monotonic(),time.process_time()
    target=make_target(train,k,norms=fold['norms']);native=make_native(native_rows,k)
    if {r['source_id'] for r in train}!={r['source_id'] for r in native_rows}:raise ValueError('Human/native image support differs')
    result=dict(status='started',pilot_TRAIN_signature=training_signature(train),human_rows=len(train),native_paths=len(native_rows),
        same_observer_family_for_candidate_reference=True,native_choices_fitted=False,held_evaluation_performed=False,
        confidence_is_empirical_report_mapping=True,neural_time_not_human_time=True,calibrations={})
    histogram=None
    try:
        histogram=fit_staged(target,native,'histogram',deadline=time.monotonic()+limits['histogram'],max_nfev=max_nfev,progress=progress)
        result['calibrations']['histogram']=histogram;write_json(out/'histogram.json',histogram)
        if histogram.get('status')!='converged':raise ValueError('Mean-time/histogram fit not converged')
        parametric=fit_confidence_starts(target,native,histogram,attempt_seconds=limits['parametric'],max_nfev=max_nfev,progress=progress)
        result['calibrations']['parametric']=parametric;write_json(out/'parametric.json',parametric)
        if parametric.get('status')!='converged':raise ValueError('No converged confidence start')
        objective=revision29_objective(parametric['training'],fold)
        result.update(status='TRAIN_calibration_locked' if objective['status']=='valid_complete_means' else 'invalid_missing_behavioral_support',v29_objective=objective,
            primary_confidence='parametric',histogram_is_secondary_control=True)
    except Exception as exc:result.update(status='invalid_calibration_preserved',error=type(exc).__name__+': '+str(exc),v29_objective=None)
    result.update(actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,goal_complete=False)
    write_json(out/'TRAIN_result.json',result);return result
