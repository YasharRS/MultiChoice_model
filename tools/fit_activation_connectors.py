"""TRAIN-only temporal connector confirmation with sample-count-invariant Ridge.

Keep the selected frozen activation thresholds fixed. Select lambda/drive from
five source folds; full TRAIN refits use alpha=lambda*N, not a fixed sum-loss
penalty that silently weakens when the training set grows.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from bridge.augmented_data import load_augmented
from bridge.temporal_evidence import fit_temporal,image_design,TemporalEvidenceModel,MEAN_LOSS_LAMBDAS
from bridge.augmented_evidence import MODES
from bridge.augmented_evidence import fit_augmented,RobustEvidenceModel
from tools.fit_augmented_connectors import source_folds,metrics
from tools.cpu_fit_slots import reserve


def run(proof,task,output,seconds=1200,family='linear_temporal'):
    proof,output=Path(proof),Path(output);output.mkdir(parents=True,exist_ok=True);started=time.monotonic();deadline=started+seconds
    entry=read(proof)['tasks'][task]
    if entry['status']!='verified' or entry.get('profile')!='gray_background' or not entry.get('selected_reference_exact'):raise ValueError('Verified fixed-activation full TRAIN proof required')
    values=list(entry['designs'])
    if len(values)!=1:raise ValueError('Activation threshold must already be locked by the separate TRAIN screen')
    threshold=float(values[0]);data=load_augmented(proof,task,threshold);rows=data['rows'];k=len(data['classes']);fold,assignment=source_folds(rows,k)
    if family not in ('linear_temporal','linear_shared'):raise ValueError('Unknown temporal/shared spike connector family')
    shared=family=='linear_shared';model_class=RobustEvidenceModel if shared else TemporalEvidenceModel
    design=None if shared else image_design(data['matrices']['times'],len(rows));binding=dict(proof_sha256=sha(proof),runner_sha256=sha(__file__),
        model_code_sha256=sha(ROOT/('bridge/augmented_evidence.py' if shared else 'bridge/temporal_evidence.py')),metrics_code_sha256=sha(ROOT/'tools/fit_augmented_connectors.py'),
        regularization='mean squared error plus lambda L2',lambdas=MEAN_LOSS_LAMBDAS,modes=MODES,seed=0)
    if shared:binding['weight_sharing']='same linear weights at all30bins; fitted from image-total TRAIN spikes'
    report=dict(schema='activation_shared_connector_cv_v1' if shared else 'activation_temporal_connector_cv_v1',status='running',task=task,binding=binding,candidates=[],
        activation_settings=entry['activation_settings'],threshold=threshold,source_count=len(assignment),rows=len(rows),
        snn_training=False,test_data_used_for_selection=False,human_data_used=False,training_scope='clean_and_noisy_visual_TRAIN_only')
    def progress(**detail):
        if time.monotonic()>=deadline-20:raise TimeoutError('Local activation connector budget; intermediate models/folds retained')
        write(output/'progress.json',dict(status='running',phase='activation_train_temporal_cv',task=task,remaining_seconds=max(0,deadline-time.monotonic()),**detail))
    try:
        def fit_model(indices,value):
            return fit_augmented(data,indices,family='linear',mode='instant',mean_loss_lambda=value) if shared else fit_temporal(data,design,indices,None,mean_loss_lambda=value)
        write(output/'source_folds.json',dict(source_assignment=assignment,seed=0,all_noise_derivatives_grouped=True))
        scores={mode:[] for mode in MODES}
        for value in MEAN_LOSS_LAMBDAS:
            records=[]
            for number in range(5):
                progress(lambda_value=value,fold=number);train=np.flatnonzero(fold!=number);valid=np.flatnonzero(fold==number);clean=train[[rows[i]['noise_level']==0 for i in train]]
                identity=fingerprint(dict(binding=binding,fold=number,lambda_value=value,assignment=assignment));p=output/'folds'/f'lambda-{value:g}-f{number}.json'
                if p.exists():
                    record=read(p)
                    if record['input_sha256']!=identity:raise ValueError('Immutable activation CV fold changed')
                else:
                    record=dict(input_sha256=identity,fold=number,lambda_value=value,training_rows=len(train),effective_sum_loss_alpha=value*len(train))
                    try:
                        if p.with_suffix('.npz').exists():
                            model=model_class.load(p.with_suffix('.npz'))
                            if model.fit_manifest.get('cv_input_sha256')!=identity:raise ValueError('Saved activation fold model has different inputs')
                        else:
                            model=fit_model(train,value);model.fit_manifest['cv_input_sha256']=identity;model.save(p.with_suffix('.npz'))
                        mode_scores={}
                        for mode in MODES:model.set_mode(mode,data,clean);mode_scores[mode]=metrics(model,data,valid)
                        record.update(status='converged',metrics=mode_scores,linear_fits=model.fit_manifest['linear_fits'],model_sha256=sha(p.with_suffix('.npz')))
                    except (ValueError,RuntimeError) as exc:record.update(status='invalid_no_scores',error=str(exc))
                    write(p,record)
                records.append(record)
            if all(r['status']=='converged' for r in records):
                for mode in MODES:scores[mode].append(dict(lambda_value=value,folds=records,
                    noisy_balanced_accuracy=float(np.mean([r['metrics'][mode]['noisy_balanced_accuracy'] for r in records])),
                    noisy_recall=np.mean([r['metrics'][mode]['noisy_recall'] for r in records],axis=0).tolist(),
                    clean_balanced_accuracy=float(np.mean([r['metrics'][mode]['clean_balanced_accuracy'] for r in records]))))
            write(output/'cv_grid.json',dict(binding=binding,completed_lambda=value,scores=scores))
        full={}
        for mode,candidates in scores.items():
            if not candidates:report['candidates'].append(dict(mode=mode,status='no_valid_cv'));continue
            best=min(candidates,key=lambda c:(-c['noisy_balanced_accuracy'],-c['lambda_value']));value=best['lambda_value'];progress(mode=mode,lambda_value=value,phase_detail='full_visual_train_refit')
            path=output/'models'/(mode+'.npz')
            if path.exists():model=model_class.load(path)
            else:
                if value not in full:full[value]=fit_model(np.arange(len(rows)),value)
                model=full[value];model.set_mode(mode,data,np.flatnonzero(np.array([r['noise_level'] for r in rows])==0));model.save(path)
            if model.alpha!=value*len(rows) or model.fit_manifest['provenance']!=data['provenance'] or model.fit_manifest['drive_mode']!=mode:raise ValueError('Full TRAIN refit has different regularization or inputs')
            eligible=best['noisy_balanced_accuracy']>1/k and all(v>0 for v in best['noisy_recall'])
            report['candidates'].append(dict(status='converged',mode=mode,family=model.family,representation=model.representation,parameters=model.parameters,
                threshold=threshold,lambda_value=value,effective_sum_loss_alpha=model.alpha,noisy_balanced_accuracy=best['noisy_balanced_accuracy'],
                noisy_recall=best['noisy_recall'],clean_balanced_accuracy=best['clean_balanced_accuracy'],eligible_visual_train_gate=eligible,
                model_path=str(path.resolve()),model_sha256=sha(path),metadata_sha256=sha(path.with_suffix('.json')),cv_lambdas=candidates))
            write(output/'comparison.json',report)
        eligible=[c for c in report['candidates'] if c.get('eligible_visual_train_gate')]
        best=None if not eligible else min(eligible,key=lambda c:(-c['noisy_balanced_accuracy'],c['mode']!='instant',-c['lambda_value']))
        report.update(status='complete',selected=None if best is None else {key:value for key,value in best.items() if key!='cv_lambdas'})
    except TimeoutError as exc:report.update(status='partial_budget',error=str(exc))
    except Exception as exc:report.update(status='needs_review',error=type(exc).__name__+': '+str(exc));raise
    finally:
        report['wall_seconds']=time.monotonic()-started;write(output/'comparison.json',report);write(output/'progress.json',dict(status=report['status'],phase='activation_train_temporal_cv',task=task,candidates_done=len(report['candidates'])))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=int,default=1200)
    p.add_argument('--family',choices=('linear_temporal','linear_shared'),default='linear_temporal');a=p.parse_args()
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=2700):r=run(a.proof,a.task,a.output,a.seconds,a.family)
    print(json.dumps(dict(status=r['status'],task=a.task,candidates=len(r['candidates']))))
