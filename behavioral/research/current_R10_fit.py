"""Fixed-native R10 observation fitting on the original full human folds."""
from __future__ import annotations
from pathlib import Path
import time
from behavioral.pilot.observation import make_native
from .pooled_protocol import training_signature
from .pooled_observation import make_target,fit_staged,score
from .pooled_confidence_support import fit_parametric
from tools.kaggle_parallel_vision import write_json
from tools.summarize_pooled_human_fit import learn_noimage,predict_noimage,metrics_for_prediction,score_curves,ratios


def split(rows,native,fold,grouping):
    field='source_id' if grouping=='source' else 'subject_id'
    ti=set(fold['train_ids']);vi=set(fold['validation_ids'])
    if ti&vi or ti|vi!={r[field] for r in rows}:raise ValueError('Original full disjoint folds required')
    train=[r for r in rows if r[field] in ti];held=[r for r in rows if r[field] in vi]
    if training_signature(train)!=fold['train_signature']:raise ValueError('Registered TRAIN observations changed')
    nf=[r for r in native if r['source_id'] in ti] if grouping=='source' else native
    nv=[r for r in native if r['source_id'] in vi] if grouping=='source' else native
    if {r['source_id'] for r in nf}!={r['source_id'] for r in train} or {r['source_id'] for r in nv}!={r['source_id'] for r in held}:
        raise ValueError('Human/native source identities differ')
    return train,held,nf,nv


def evaluate_fold(rows,native,fold,grouping,k,output,*,deadline,limits,progress=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    train,held,nf,nv=split(rows,native,fold,grouping)
    target=make_target(train,k,norms=fold['norms']);validation=make_target(held,k,norms=fold['norms'])
    nt=make_native(nf,k);nh=make_native(nv,k)
    mapping=learn_noimage(train,k);prediction=predict_noimage(mapping,[g[0] for g in validation.groups])
    control=dict(metrics=metrics_for_prediction(validation,prediction),curves=score_curves(validation,prediction),
        native_response_matrix=prediction['matrix'].tolist(),human_response_matrix=validation.matrix.tolist(),
        mapping=mapping,condition_groups=[list(g) for g in validation.groups],human_valid_counts=validation.counts)
    control['ratios']=ratios(control['metrics'],fold)
    result=dict(schema='current_reference_R10_outer_fold_v1',status='running',grouping=grouping,fold=int(fold['fold']),
        train_signature=fold['train_signature'],training_rows=len(train),validation_rows=len(held),
        noimage=control,calibrations=[],native_choices_fitted=False,model_selection_performed=False,
        goal_complete=False,independent_final_test=False)
    write_json(output/'result.json',result);hist=None
    for kind in ('histogram','parametric'):
        if time.monotonic()>=deadline:raise TimeoutError('Retained local task budget exhausted')
        if progress:progress(dict(stage='fixed_R10_observation_calibration',confidence=kind))
        case=dict(confidence=kind,point=nf[0]['candidate'],validation_rows=len(held),status='running')
        try:
            end=min(deadline,time.monotonic()+limits[kind])
            fit=fit_staged(target,nt,'histogram',deadline=end,max_nfev=2000,progress=progress) if kind=='histogram' else fit_parametric(target,nt,hist,deadline=end,max_nfev=2000,progress=progress)
            case.update(status=fit['status'],calibration=fit)
            if kind=='histogram':hist=fit
            if fit['status']=='converged':
                case['validation']=score(validation,nh,fit);case['ratios']=ratios(case['validation'],fold)
        except Exception as exc:case.update(status='failed',error=repr(exc))
        write_json(output/(kind+'.json'),case);result['calibrations'].append(case);write_json(output/'result.json',result)
    result['status']='complete' if all(c['status']=='converged' for c in result['calibrations']) else 'failed_calibrations'
    write_json(output/'result.json',result);return result
