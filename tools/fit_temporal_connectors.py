"""Bounded spatial/temporal noisy-TRAIN Ridge CV; reuse each fit across drive modes."""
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
from bridge.temporal_evidence import image_design,fit_temporal,TemporalEvidenceModel
from bridge.augmented_evidence import MODES
from bridge.evidence import ALPHAS
from tools.fit_augmented_connectors import source_folds,metrics


def run(proof,task,output,seconds=1200):
    proof,output=Path(proof),Path(output);output.mkdir(parents=True,exist_ok=True);started=time.monotonic();deadline=started+seconds
    binding=dict(proof_sha256=sha(proof),runner_sha256=sha(__file__),model_code_sha256=sha(ROOT/'bridge/temporal_evidence.py'),
        metrics_code_sha256=sha(ROOT/'tools/fit_augmented_connectors.py'),seed=0,alphas=ALPHAS,modes=MODES)
    report=dict(schema='temporal_noisy_train_connector_cv_v1',status='running',task=task,binding=binding,candidates=[],
        human_data_used=False,test_data_used_for_selection=False,snn_training=False,training_scope='clean_and_noisy_visual_TRAIN_only')
    def check(**details):
        if time.monotonic()>=deadline-20:raise TimeoutError('Temporal TRAIN CV budget reached; completed fits/folds preserved')
        write(output/'progress.json',dict(status='running',task=task,phase='temporal_noisy_train_cv',remaining_seconds=max(0,deadline-time.monotonic()),**details))
    try:
        for threshold in (.5,2.):
            data=load_augmented(proof,task,threshold);rows=data['rows'];k=len(data['classes']);fold,assignment=source_folds(rows,k)
            design=image_design(data['matrices']['times'],len(rows));all_alphas={mode:[] for mode in MODES}
            split=dict(seed=0,source_assignment=assignment,rule='all noise derivatives remain with source',classes=data['classes']);p=output/'source_folds.json'
            if p.exists() and read(p)!=split:raise ValueError('Temporal source folds changed')
            if not p.exists():write(p,split)
            for alpha in ALPHAS:
                records=[]
                for number in range(5):
                    check(threshold=threshold,alpha=alpha,fold=number)
                    train=np.flatnonzero(fold!=number);valid=np.flatnonzero(fold==number);clean=train[[rows[i]['noise_level']==0 for i in train]]
                    identity=fingerprint(dict(binding=binding,threshold=threshold,alpha=alpha,fold=number,assignment=assignment))
                    p=output/'folds'/f't{threshold:g}-a{alpha:g}-f{number}.json'
                    model_path=p.with_suffix('.npz')
                    if p.exists():
                        record=read(p)
                        if record['input_sha256']!=identity:raise ValueError('Temporal CV inputs changed')
                    else:
                        record=dict(input_sha256=identity,fold=number);before=time.monotonic()
                        try:
                            if model_path.exists():
                                model=TemporalEvidenceModel.load(model_path)
                                if model.fit_manifest.get('cv_input_sha256')!=identity:raise ValueError('Saved temporal fold model input identity differs')
                            else:
                                model=fit_temporal(data,design,train,alpha);model.fit_manifest['cv_input_sha256']=identity
                                model.save(model_path)
                            scores={}
                            for mode in MODES:
                                model.set_mode(mode,data,clean);scores[mode]=metrics(model,data,valid)
                            record.update(status='converged',metrics=scores,linear_fits=model.fit_manifest['linear_fits'],model_sha256=sha(model_path))
                        except (ValueError,RuntimeError) as exc:record.update(status='invalid',error=type(exc).__name__+': '+str(exc))
                        record['wall_seconds']=time.monotonic()-before;write(p,record)
                    records.append(record)
                if all(r['status']=='converged' for r in records):
                    for mode in MODES:
                        all_alphas[mode].append(dict(alpha=alpha,noisy_balanced_accuracy=float(np.mean([r['metrics'][mode]['noisy_balanced_accuracy'] for r in records])),
                            noisy_recall=np.mean([r['metrics'][mode]['noisy_recall'] for r in records],axis=0).tolist(),
                            clean_balanced_accuracy=float(np.mean([r['metrics'][mode]['clean_balanced_accuracy'] for r in records])),folds=records))
            full_models={}
            for mode,candidates in all_alphas.items():
                if not candidates:report['candidates'].append(dict(threshold=threshold,mode=mode,status='no_valid_cv'));continue
                best=min(candidates,key=lambda c:(-c['noisy_balanced_accuracy'],-c['alpha']));check(threshold=threshold,mode=mode,phase_detail='full_visual_train_refit')
                path=output/'models'/f't{threshold:g}-{mode}.npz';alpha=best['alpha']
                if path.exists():model=TemporalEvidenceModel.load(path)
                else:
                    if alpha not in full_models:full_models[alpha]=fit_temporal(data,design,np.arange(len(rows)),alpha)
                    model=full_models[alpha];clean=np.flatnonzero(np.array([r['noise_level'] for r in rows])==0);model.set_mode(mode,data,clean);model.save(path)
                if model.alpha!=alpha or model.fit_manifest['provenance']!=data['provenance'] or model.fit_manifest['source_ids']!=sorted(assignment) or model.fit_manifest['drive_mode']!=mode:
                    raise ValueError('Final temporal mapping has different training inputs')
                report['candidates'].append(dict(threshold=threshold,mode=mode,family=model.family,representation=model.representation,status='converged',
                    alpha=alpha,parameters=model.parameters,noisy_balanced_accuracy=best['noisy_balanced_accuracy'],noisy_recall=best['noisy_recall'],
                    clean_balanced_accuracy=best['clean_balanced_accuracy'],eligible_visual_train_gate=best['noisy_balanced_accuracy']>1/k and all(r>0 for r in best['noisy_recall']),
                    model_path=str(path.resolve()),model_sha256=sha(path),metadata_sha256=sha(path.with_suffix('.json')),cv_alphas=candidates))
                write(output/'comparison.json',report)
        eligible=[c for c in report['candidates'] if c.get('eligible_visual_train_gate')]
        best=None if not eligible else min(eligible,key=lambda c:(-c['noisy_balanced_accuracy'],c['parameters'],c['threshold']!=2.,c['mode']!='instant',-c['alpha']))
        report.update(status='complete',selected=None if best is None else {k:v for k,v in best.items() if k!='cv_alphas'})
    except TimeoutError as exc:report.update(status='partial_budget',error=str(exc))
    except Exception as exc:report.update(status='needs_review',error=type(exc).__name__+': '+str(exc));raise
    finally:
        report['wall_seconds']=time.monotonic()-started;write(output/'comparison.json',report)
        write(output/'progress.json',dict(status=report['status'],task=task,phase='temporal_noisy_train_cv',candidates_done=len(report['candidates'])))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=int,default=1200)
    a=p.parse_args();r=run(a.proof,a.task,a.output,a.seconds);print(json.dumps(dict(status=r['status'],task=a.task,candidates=len(r['candidates']))))
