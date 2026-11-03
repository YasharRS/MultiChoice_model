"""Matched pilot-R3 mean-time and preselected M1 reporting, not native fitting."""
from copy import deepcopy
import time
import numpy as np
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target,fit_staged,score,_mae
from behavioral.research.mean_confidence_transfer import fit as fit_C,means
from behavioral.research.wang_bo_observation import revision29_objective
from tools.kaggle_parallel_vision import write_json


def combined_details(target,native,time_fit,confidence):
    if time_fit.get('status')!='converged' or confidence.get('status')!='converged':
        raise ValueError('Invalid fits have no valid combined score')
    details=deepcopy(score(target,native,time_fit))
    prediction=means(native,confidence)
    error=_mae(target.means['C'],prediction,target.norms['C'])
    details.update(C_mean_mae=error['raw'],confidence_standardized=error['standardized'])
    details['endpoint_errors']['C']=error
    for curve,value in zip(details['curves'],prediction):
        curve['model']['C']=float(value) if np.isfinite(value) else None
    # The legacy JSD-only total is not the registered revision29 objective.
    details.pop('total')
    details['legacy_total_removed_use_v29_objective']=True
    return details


def calibrate(train,rows,fold,output,limits,progress=None):
    start,cpu=time.monotonic(),time.process_time()
    output.mkdir(parents=True,exist_ok=False)
    target=make_target(train,3,norms=fold['norms']);native=make_native(rows,3)
    result=dict(status='running',primary_confidence='M1',native_paths=len(rows),human_TRAIN_rows=len(train),
                confidence_fit_scale=100.,native_choices_fitted=False,held_evaluation_performed=False,
                calibrations={},v29_objective=None,human_fit_accepted=False,goal_complete=False)
    try:
        time_fit=fit_staged(target,native,'histogram',deadline=time.monotonic()+limits['histogram'],
                            max_nfev=2000,progress=progress)
        write_json(output/'time_histogram.json',time_fit)
        if time_fit['status']!='converged':
            raise ValueError('A converged matched-R3 time fit is required')
        result['calibrations']['histogram']=revision29_objective(time_fit['training'],fold)
        confidence_target=make_target(train,3,norms=dict(fold['norms'],C=100.))
        models={}
        for family in ('M0','M1'):
            model=fit_C(confidence_target,native,family,attempt_seconds=limits['confidence'],max_nfev=2000,
                        m0=models.get('M0'),progress=progress)
            models[family]=model;write_json(output/(family+'.json'),model)
            if model['status']=='converged':
                details=combined_details(target,native,time_fit,model)
                result['calibrations'][family]=dict(training=details,v29_objective=revision29_objective(details,fold))
        if models['M1']['status']!='converged':
            raise ValueError('No converged preselected M1 observer; no family fallback chosen on this pilot')
        primary=result['calibrations']['M1']['v29_objective']
        if primary['status']!='valid_complete_means':
            raise ValueError('Missing mean endpoint groups cannot receive a valid objective')
        result.update(status='TRAIN_calibration_locked',v29_objective=primary,
                      matched_free_time_coefficients=2,matched_free_M1_coefficients=4,
                      TRAIN_moment_time_dispersion_coefficients=2,M0_and_histogram_are_secondary=True)
    except Exception as exc:
        result.update(status='invalid_calibration_preserved',error=type(exc).__name__+': '+str(exc))
    result.update(actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start)
    write_json(output/'TRAIN_result.json',result)
    return result
