"""Pooled observation refit and image/class diagnostics after circuit selection."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import make_target,make_native,predict
from .calibration import fit,score


def rank_relation(x,y):
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    if len(x)<3 or np.ptp(x)<=1e-12 or np.ptp(y)<=1e-12:return dict(status='not_estimable',n=len(x),rho=None)
    return dict(status='estimated',n=len(x),rho=float(spearmanr(x,y).statistic))


def prediction_arrays(native,calibration):
    values=predict(calibration['theta'],native)
    values['DT']=np.exp(values['DT']);values['RT']=np.exp(values['RT'])
    if calibration['confidence']['kind']=='histogram':
        mapping=calibration['confidence'];c=np.interp(np.expm1(native.log_gap),mapping['x'],mapping['y'])
        values['C']=np.broadcast_to(c[:,None],values['C'].shape).copy()
    if (not all(np.isfinite(a).all() for a in values.values()) or np.any(values['DT']<=0)
        or np.any(values['RT']<values['DT']) or np.any((values['C']<0)|(values['C']>100))):raise ValueError('Invalid predicted behavioral units/order/range')
    return values


def descriptive(human,native,calibration):
    """Report missing neural responses without inventing a choice, time or C."""
    values=prediction_arrays(native,calibration);predicted={int(index):j for j,index in enumerate(native.valid_indices)}
    human_images=defaultdict(list);native_images=defaultdict(list)
    for row in human:human_images[row['source_id'],row['noise_level']].append(row)
    for index,row in enumerate(native.rows):native_images[row['source_id'],row['noise_level']].append(index)
    images=[]
    for key,rows in sorted(human_images.items()):
        indices=native_images.get(key,[]);valid=[predicted[i] for i in indices if i in predicted];label=rows[0]['true_label_vision']
        h=dict(accuracy=float(np.mean([r['correct'] for r in rows])),DT=float(np.mean([r['decision_time_s'] for r in rows])),
            RT=float(np.mean([r['reaction_time_s'] for r in rows])),C=float(np.mean([r['confidence_0_100'] for r in rows])),n=len(rows))
        m=dict(accuracy=None if not indices else float(np.mean([native.rows[i]['choice']==label for i in indices])),
            unique_fraction=None if not indices else len(valid)/len(indices),n=len(indices),unique=len(valid),
            **{name:float(array[valid].mean()) if valid else None for name,array in values.items()})
        images.append(dict(source_id=key[0],noise_level=key[1],label=label,human=h,model=m))
    conditions=[]
    for noise,label in sorted({(r['noise_level'],r['label']) for r in images}):
        group=[r for r in images if r['noise_level']==noise and r['label']==label]
        record=dict(noise_level=noise,label=label,images=len(group),human={},model={})
        for name in ('accuracy','DT','RT','C'):
            record['human'][name]=float(np.mean([r['human'][name] for r in group]))
            if name=='accuracy':valid=[r['model'][name] for r in group if r['model'][name] is not None]
            else:valid=[r['model'][name] for r in group if r['model']['unique']]
            if name=='accuracy':record['model'][name]=float(np.mean(valid)) if valid else None
            else:
                weights=[r['model']['unique_fraction'] for r in group if r['model']['unique']]
                record['model'][name]=float(np.average(valid,weights=weights)) if valid else None
        record['model']['unique_fraction']=float(np.mean([r['model']['unique_fraction'] for r in group if r['model']['n']]))
        conditions.append(record)
    paired=[r for r in images if r['model']['unique']]
    relationships={name:rank_relation([r['human'][name] for r in paired],[r['model'][name] for r in paired]) for name in ('accuracy','DT','RT','C')}
    # Remove class/noise means before examining image-specific confidence.
    residuals={'human':[],'model':[]}
    for group in sorted({(r['noise_level'],r['label']) for r in paired}):
        selected=[r for r in paired if (r['noise_level'],r['label'])==group]
        for side in residuals:
            c=np.array([r[side]['C'] for r in selected]);residuals[side].extend((c-c.mean()).tolist())
    relationships['C_within_class_noise']=rank_relation(residuals['human'],residuals['model'])
    relationships['confidence_time']={side:{time:rank_relation([r[side]['C'] for r in paired],[r[side][time] for r in paired]) for time in ('DT','RT')} for side in ('human','model')}
    return dict(conditions=conditions,images=images,relationships=relationships,
        interpretation='Descriptive pooled refit on covered sources; CV losses remain separate. Model times/confidence condition on unique neural responses.',
        native_paths=len(native.rows),unique_native_paths=len(native.valid_indices),sobol_points_are_not_neural_repeats=True),values


def refit_selected(human_root,bank_proof,cv_result,output,deadline=None,progress=None):
    human_root,bank_proof,output=map(Path,(human_root,bank_proof,output));output.mkdir(parents=True,exist_ok=True)
    proof=read(bank_proof);task=cv_result['task'];selected=cv_result['selected'];entry=next(j for j in proof['jobs'] if j['task']==task)
    if proof['status']!='verified' or proof['cohort_sha256']!=sha(human_root/'cohort.json') or sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Selected refit inputs changed')
    if cv_result.get('bank_sha256')!=sha(bank_proof):raise ValueError('CV selection belongs to a different native bank')
    binding=dict(cohort_sha256=sha(human_root/'cohort.json'),native_endpoint_sha256=entry['endpoint_sha256'],
        calibration_code_sha256=sha(Path(__file__).with_name('calibration.py')),report_code_sha256=sha(__file__),selected=selected)
    path=output/'pooled_refit.json'
    if path.is_file():
        previous=read(path)
        if previous.get('binding')!=binding:raise ValueError('Never overwrite a pooled refit with changed inputs/code')
        if previous['status']=='converged':return previous
    neural=[r for r in read_endpoints(entry['endpoint_path']) if r['candidate']==selected['setting']['id'] and r['threshold_hz']==selected['threshold_hz'] and r['noise_level']>0]
    all_human=load_rows(human_root,task);sources={r['source_id'] for r in neural};human=[r for r in all_human if r['source_id'] in sources];k=int(task[0])
    if len(human)!=20*len({(r['source_id'],r['noise_level']) for r in neural}):raise ValueError('Human/native stimulus coverage is not aligned for all twenty subjects')
    target=make_target(human,k);native=make_native(neural,k)
    calibration=fit(target,native,selected['confidence'],refine=True,deadline=deadline,progress=progress)
    result=dict(schema='selected_intrinsic_pooled_refit_v1',task=task,status=calibration['status'],selected=selected,
        human_trials=len(human),full_human_trials=len(all_human),subjects=len({r['subject_id'] for r in human}),native_paths=len(neural),
        cohort_sha256=sha(human_root/'cohort.json'),native_endpoint_sha256=entry['endpoint_sha256'],calibration=calibration,
        independent_final_test=False,not_cross_validated_fit=True,binding=binding)
    if calibration['status']=='converged':
        details,values=descriptive(human,native,calibration);result.update(diagnostics=details,pooled_training_score=score(target,native,calibration))
        path=output/'observation_predictions.npz'
        np.savez_compressed(path,**values,valid_native_indices=native.valid_indices)
        result['predictions']=dict(path=str(path.resolve()),sha256=sha(path),units=dict(DT='seconds',RT='seconds',C='0_to_100'))
    write(output/'pooled_refit.json',result);return result
