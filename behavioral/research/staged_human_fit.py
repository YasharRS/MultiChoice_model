"""Nested choice-first Wang selection and unchanged pooled observation fitting."""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
from .pooled_protocol import training_signature
from .pooled_observation import make_target,fit_staged,score
from .staged_choice_selection import choice_metrics,choose_point
from behavioral.pilot.observation import make_native
from tools.kaggle_parallel_vision import write_json
from tools.summarize_pooled_human_fit import learn_noimage,predict_noimage,metrics_for_prediction,ratios,score_curves


def split_context(rows,context,grouping):
    field='source_id' if grouping=='source' else 'subject_id'
    train_ids=set(context['train_ids']);validation_ids=set(context['validation_ids'])
    if train_ids&validation_ids or train_ids|validation_ids!={r[field] for r in rows}:
        raise ValueError('Original disjoint context identities must cover every supplied row')
    train=[r for r in rows if r[field] in train_ids];validation=[r for r in rows if r[field] in validation_ids]
    if (len(train)!=context['train_rows'] or len(validation)!=context['validation_rows']
            or training_signature(train)!=context['train_signature']):
        raise ValueError('Human TRAIN rows differ from the registered original-fold context')
    return train,validation


def native_context(rows,context,grouping,*,training):
    if grouping=='subject':return rows
    allowed=set(context['train_ids'] if training else context['validation_ids'])
    return [r for r in rows if r['source_id'] in allowed]


def select_outer_train(outer_train,inner_contexts,grouping,points,ordered_points,k,*,progress=None):
    """Outer-held-out observations are not accepted by this function."""
    metrics={name:[] for name in points};details=[]
    for inner in inner_contexts:
        _,held=split_context(outer_train,inner,grouping)
        target=make_target(held,k,norms=inner['norms']);scores={}
        for name,rows in points.items():
            result=choice_metrics(target,native_context(rows,inner,grouping,training=False),k)
            metrics[name].append(result);scores[name]=result
        details.append(dict(validation_fold=inner['validation_fold'],training_signature=inner['train_signature'],
                            norms=inner['norms'],metrics=scores))
        if progress:progress(dict(stage='inner_choice_selection',inner_fold=inner['validation_fold']))
    aggregate={name:{field:float(np.mean([r[field] for r in values]))
                     for field in ('choice_standardized','choice_jsd','accuracy_mae')} for name,values in metrics.items()}
    result=choose_point(aggregate,ordered_points)
    result['inner_folds']=details;result['outer_train_signature']=training_signature(outer_train)
    return result


def evaluate_outer(rows,context,grouping,points,ordered_points,k,output,*,deadline,limits,progress=None):
    """Select using inner TRAIN, then calibrate selected/reference on outer TRAIN."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    train,held_rows=split_context(rows,context,grouping)
    selection=select_outer_train(train,context['inner'],grouping,points,ordered_points,k,progress=progress)
    write_json(output/'selection.json',selection)
    target=make_target(train,k,norms=context['norms']);held=make_target(held_rows,k,norms=context['norms'])
    noimage=learn_noimage(train,k);prediction=predict_noimage(noimage,[g[0] for g in held.groups])
    baseline=dict(metrics=metrics_for_prediction(held,prediction),calibration=noimage,
        curves=score_curves(held,prediction),condition_groups=[list(g) for g in held.groups],
        native_response_matrix=prediction['matrix'].tolist(),human_response_matrix=held.matrix.tolist(),
        human_valid_counts=held.counts)
    baseline['ratios']=ratios(baseline['metrics'],context)
    result=dict(status='running',grouping=grouping,fold=context['validation_fold'],selection=selection,
        validation_rows=len(held_rows),train_signature=context['train_signature'],context=context,
        noimage=baseline,calibrations=[],goal_complete=False,independent_final_test=False)
    write_json(output/'result.json',result)
    for name in dict.fromkeys(['staged-reference',selection['selected']]):
        point_train=native_context(points[name],context,grouping,training=True)
        point_held=native_context(points[name],context,grouping,training=False)
        native_train=make_native(point_train,k);native_held=make_native(point_held,k)
        roles=['reference'] if name=='staged-reference' else []
        if name==selection['selected']:roles.append('selected')
        for confidence in ('histogram','parametric'):
            if time.monotonic()>=deadline:raise TimeoutError('Retained local fitting budget exhausted; no retry')
            if progress:progress(dict(stage='observation_calibration',candidate=name,confidence=confidence))
            entry=dict(point=name,roles=roles,confidence=confidence,status='running',validation_rows=len(held_rows),
                native_setting=point_train[0]['setting'],native_readout={n:point_train[0].get(n) for n in
                ('readout_rule','threshold_hz','readout_gate_fraction','readout_dwell_ms','readout_margin_hz')},
                physical_native_paths=[r['physical_native_path'] for r in point_held])
            folder=output/name/confidence;folder.mkdir(parents=True)
            try:
                fit=fit_staged(target,native_train,confidence,deadline=min(deadline,time.monotonic()+limits[confidence]),
                               max_nfev=1000,progress=progress)
                entry.update(status=fit['status'],calibration=fit)
                if fit['status']=='converged':
                    entry['validation']=score(held,native_held,fit)
                    entry['ratios']=ratios(entry['validation'],context)
            except Exception as exc:entry.update(status='failed',error=repr(exc))
            write_json(folder/'result.json',entry);result['calibrations'].append(entry)
            write_json(output/'result.json',result)
    result['status']='complete' if all(r['status']=='converged' for r in result['calibrations']) else 'failed_calibrations'
    write_json(output/'result.json',result)
    return result
