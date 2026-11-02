"""TRAIN-only observation calibration for the registered human-head pipeline.

The human-supervised connector and native responses are fixed before entry.
This module neither selects heads nor reads held human outcomes. A separate
reviewer must seal the TRAIN artifact before any held response is scored.
"""
from pathlib import Path
import time
from .pooled_protocol import training_signature
from .pooled_observation import make_target,fit_staged,score
from .pooled_confidence_support import fit_parametric
from behavioral.pilot.observation import make_native
from tools.summarize_pooled_human_fit import learn_noimage
from tools.kaggle_parallel_vision import write_json

CONTEXTS=('source_0','source_2','source_3','subject_4')


def training_rows(all_rows,fold,grouping):
    if grouping not in ('source','subject'):raise ValueError('Original grouped folds required')
    field='source_id' if grouping=='source' else 'subject_id'
    ids=set(fold['train_ids'])
    if ids&set(fold['validation_ids']):raise ValueError('TRAIN/held identifiers overlap')
    rows=[r for r in all_rows if r[field] in ids]
    if training_signature(rows)!=fold['train_signature']:raise ValueError('Original ownTRAIN observations changed')
    return rows


def native_rows(all_native,fold,grouping):
    return [r for r in all_native if r['source_id'] in set(fold['train_ids'])] if grouping=='source' else list(all_native)


def context_native(reference,heads,name):
    """A fixed prospective policy, not a comparison of held response scores."""
    if name not in {g+'_'+str(i) for g in ('source','subject') for i in range(5)}:
        raise ValueError('One original context required')
    if set(heads)!=set(CONTEXTS):raise ValueError('Exact independently qualified head bank required')
    return heads[name] if name in CONTEXTS else reference


def calibrate_train(train,native,k,fold,output,*,limits,progress=None):
    """One common observer across classes/noises; no choice or time fabrication."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if training_signature(train)!=fold['train_signature']:raise ValueError('Cross-context observation calibration forbidden')
    target=make_target(train,k,norms=fold['norms']);neural=make_native(native,k)
    if {r['source_id'] for r in train}!={r['source_id'] for r in native}:raise ValueError('TRAIN human/native source coverage differs')
    result=dict(status='running',training_signature=fold['train_signature'],training_rows=len(train),
        native_paths=len(native),calibrations=[],noimage_TRAIN_mapping=learn_noimage(train,k),
        held_evaluation_performed=False,native_choices_fitted=False,head_selection_performed=False,
        primary_confidence='parametric',histogram_is_secondary_control=True,goal_complete=False)
    histogram=None
    for kind in ('histogram','parametric'):
        if progress:progress(dict(phase='ownTRAIN_observation',confidence=kind))
        tick=time.monotonic();case=dict(kind=kind,status='started')
        try:
            deadline=tick+limits[kind]
            fitted=fit_staged(target,neural,'histogram',deadline=deadline,max_nfev=2000,progress=progress) if kind=='histogram' else fit_parametric(target,neural,histogram,deadline=deadline,max_nfev=2000,progress=progress)
            case.update(status=fitted['status'],calibration=fitted)
            if kind=='histogram':histogram=fitted
            if fitted['status']=='converged':
                if score(target,neural,fitted)!=fitted['training']:raise ValueError('OwnTRAIN score replay differs')
        except Exception as exc:case.update(status='failed',error=type(exc).__name__+': '+str(exc))
        case['wall_seconds']=time.monotonic()-tick;result['calibrations'].append(case)
        write_json(output/(kind+'.json'),case);write_json(output/'TRAIN_result.json',result)
    result['status']='TRAIN_calibrations_locked' if all(c['status']=='converged' for c in result['calibrations']) else 'invalid_calibrations_preserved'
    write_json(output/'TRAIN_result.json',result);return result
